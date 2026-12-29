"""Video-to-3D Interactive Object Selection, Tracking, Segmentation & Reconstruction APIs."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from core.config import (
    BASE_DIR,
    BUDGET,
    CAS_PY,
    JOBS_DIR,
    get_subprocess_env,
    resolve_python,
)
from core.gpu_scheduler import GPU_SCHEDULER
from core.job_manager import JOB_MANAGER
from core.storage import UploadTooLargeError, save_upload_bounded
from pipelines.video.extract_frames import update_manual_selection
from pipelines.video.ingest import SUPPORTED_VIDEO_EXTS, extract_working_frames

router = APIRouter(prefix="/api/video", tags=["video"])
CLI_SCRIPT = BASE_DIR / "pipelines" / "video" / "video_session_cli.py"
VID3D_SCRIPT = BASE_DIR / "pipelines" / "video" / "video_to_3d.py"


_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def _session_dir(session_id: str) -> Path:
    if not session_id or not _SAFE_ID.match(session_id):
        return JOBS_DIR / "__invalid_session__"
    p = (JOBS_DIR / session_id).resolve()
    return p if p.is_relative_to(JOBS_DIR.resolve()) else (JOBS_DIR / "__invalid_session__")


def _load_session_summary(session_id: str) -> dict[str, Any]:
    sdir = _session_dir(session_id)
    if not sdir.exists():
        return {"error": "Session not found"}
    out: dict[str, Any] = {"session_id": session_id, "base_url": f"/jobs/{session_id}"}
    for key, fname in [
        ("ingest", "ingest_meta.json"),
        ("latest_detect", "latest_detect.json"),
        ("selection", "selection.json"),
        ("tracking", "tracking.json"),
        ("segmentation", "segmentation.json"),
        ("camera_motion", "camera_motion.json"),
        ("selected_frames", "selected_frames.json"),
    ]:
        p = sdir / fname
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    if "ingest" in out:
        vname = out["ingest"]["video"]["filename"]
        out["video_url"] = f"/jobs/{session_id}/{vname}"
        out["frame_urls"] = [f"/jobs/{session_id}/working_frames/{f['filename']}" for f in out["ingest"]["frames"]]
    if "latest_detect" in out and out["latest_detect"].get("overlay_file"):
        sub = out["latest_detect"].get("detect_subdir", "detect_f0000")
        out["detect_overlay_url"] = f"/jobs/{session_id}/{sub}/{out['latest_detect']['overlay_file']}"
    if (sdir / "tracking_preview.jpg").exists():
        out["tracking_preview_url"] = f"/jobs/{session_id}/tracking_preview.jpg"
    if (sdir / "segmentation_preview.jpg").exists():
        out["segmentation_preview_url"] = f"/jobs/{session_id}/segmentation_preview.jpg"
    return out


async def _run_cas_cli(args: list[str], job_id: str, task_name: str) -> tuple[int, str, str]:
    cas_py = resolve_python(CAS_PY)
    env = get_subprocess_env()
    async with GPU_SCHEDULER.acquire(job_id, task_name):
        proc = await asyncio.create_subprocess_exec(
            cas_py, *args,
            cwd=str(BASE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_b, err_b = await proc.communicate()
    return proc.returncode or 0, (out_b or b"").decode("utf-8", "replace"), (err_b or b"").decode("utf-8", "replace")


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    start_sec: float = Form(0.0),
    end_sec: float = Form(0.0),
    sample_fps: float = Form(3.0),
):
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in SUPPORTED_VIDEO_EXTS:
        return JSONResponse({"error": f"Định dạng không hỗ trợ ({ext}). Hỗ trợ: {sorted(SUPPORTED_VIDEO_EXTS)}"}, status_code=400)

    session_id = f"vid_{uuid.uuid4().hex[:8]}"
    sdir = _session_dir(session_id)
    sdir.mkdir(parents=True, exist_ok=True)
    vpath = sdir / f"source{ext}"

    max_bytes = BUDGET.max_upload_video_mb * 1024 * 1024
    try:
        written = await save_upload_bounded(file, vpath, max_bytes=max_bytes)
    except UploadTooLargeError as exc:
        shutil.rmtree(sdir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=413)
    if written == 0:
        shutil.rmtree(sdir, ignore_errors=True)
        return JSONResponse({"error": f"Dung lượng video phải từ 1 byte đến {BUDGET.max_upload_video_mb} MB"}, status_code=400)

    try:
        extract_working_frames(
            vpath,
            out_dir=sdir,
            start_sec=start_sec,
            end_sec=(end_sec if end_sec > start_sec else None),
            sample_fps=max(0.5, min(sample_fps, 8.0)),
            max_frames=75,
        )
    except Exception as exc:
        shutil.rmtree(sdir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=400)

    return _load_session_summary(session_id)


@router.post("/{session_id}/trim")
async def trim_video(
    session_id: str,
    start_sec: float = Form(0.0),
    end_sec: float = Form(0.0),
    sample_fps: float = Form(3.0),
):
    sdir = _session_dir(session_id)
    if not sdir.exists():
        return JSONResponse({"error": "Không tìm thấy video session"}, status_code=404)
    vfiles = [p for p in sdir.glob("source.*") if p.suffix.lower() in SUPPORTED_VIDEO_EXTS]
    if not vfiles:
        return JSONResponse({"error": "Không tìm thấy tệp video gốc"}, status_code=404)
    try:
        extract_working_frames(
            vfiles[0], out_dir=sdir,
            start_sec=start_sec,
            end_sec=(end_sec if end_sec > start_sec else None),
            sample_fps=max(0.5, min(sample_fps, 8.0)),
            max_frames=75,
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return _load_session_summary(session_id)


@router.get("/{session_id}")
def get_video_session(session_id: str):
    if not _session_dir(session_id).exists():
        return JSONResponse({"error": "Session not found"}, status_code=404)
    return _load_session_summary(session_id)


@router.post("/{session_id}/detect")
async def detect_frame(
    session_id: str,
    frame_idx: int = Form(0),
    conf: float = Form(0.22),
):
    sdir = _session_dir(session_id)
    if not (sdir / "ingest_meta.json").exists():
        return JSONResponse({"error": "Chưa ingest video"}, status_code=404)

    rc, out, err = await _run_cas_cli(
        [str(CLI_SCRIPT), "detect", "--session-dir", str(sdir), "--frame-idx", str(frame_idx), "--conf", str(conf)],
        job_id=session_id,
        task_name=f"Video Detect F{frame_idx}",
    )
    if rc != 0:
        return JSONResponse({"error": f"Detect lỗi: {err[-400:] or out[-400:]}"}, status_code=500)
    return _load_session_summary(session_id)


@router.post("/{session_id}/track")
async def select_and_track(
    session_id: str,
    frame_idx: int = Form(0),
    det_id: int | None = Form(None),
    click_x: float | None = Form(None),
    click_y: float | None = Form(None),
    text_query: str = Form(""),
    target_frames: int = Form(12),
):
    sdir = _session_dir(session_id)
    if not (sdir / "ingest_meta.json").exists():
        return JSONResponse({"error": "Chưa ingest video"}, status_code=404)

    args = [
        str(CLI_SCRIPT), "track",
        "--session-dir", str(sdir),
        "--frame-idx", str(frame_idx),
        "--target-frames", str(max(2, min(target_frames, 36))),
    ]
    if det_id is not None:
        args.extend(["--det-id", str(det_id)])
    if click_x is not None and click_y is not None:
        args.extend(["--click-x", str(click_x), "--click-y", str(click_y)])
    if text_query.strip():
        args.extend(["--text-query", text_query.strip()])

    rc, out, err = await _run_cas_cli(args, job_id=session_id, task_name=f"Video Track & Segment {session_id}")
    if rc != 0:
        return JSONResponse({"error": f"Tracking/Segmentation lỗi: {err[-400:] or out[-400:]}"}, status_code=500)
    return _load_session_summary(session_id)


@router.post("/{session_id}/frames")
async def update_video_frames(
    session_id: str,
    mode: str = Form("manual"),          # manual | reselect
    selected_indices: str = Form(""),    # comma-separated frame indices for manual mode
    target_frames: int = Form(12),       # for reselect mode
):
    sdir = _session_dir(session_id)
    if not (sdir / "selected_frames.json").exists():
        return JSONResponse({"error": "Cần chọn và track vật thể trước"}, status_code=400)

    if mode == "reselect":
        rc, out, err = await _run_cas_cli(
            [str(CLI_SCRIPT), "reselect", "--session-dir", str(sdir), "--target-frames", str(max(2, min(target_frames, 36)))],
            job_id=session_id,
            task_name=f"Video Reselect Frames {session_id}",
        )
        if rc != 0:
            return JSONResponse({"error": f"Reselect lỗi: {err[-300:]}"}, status_code=500)
    else:
        idxs = [int(t.strip()) for t in selected_indices.split(",") if t.strip().isdigit()]
        try:
            update_manual_selection(sdir, idxs)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
    return _load_session_summary(session_id)


async def _run_video_3d_bg(session_dir: Path, job_id: str, job_dir: Path, model: str, completion: str) -> None:
    t0 = time.time()
    cas_py = resolve_python(CAS_PY)
    env = get_subprocess_env()
    try:
        async with GPU_SCHEDULER.acquire(job_id, f"Video-to-3D ({model})"):
            JOB_MANAGER.update_status(
                job_id,
                stage="reconstructing",
                progress=35,
                message=f"Đang chạy COLMAP Pose + {model} + Isolated Object Fusion ({completion}) từ video...",
            )
            proc = await asyncio.create_subprocess_exec(
                cas_py,
                str(VID3D_SCRIPT),
                "--session-dir", str(session_dir),
                "--job-dir", str(job_dir),
                "--model", model,
                "--completion", completion,
                cwd=str(BASE_DIR),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out_b, err_b = await proc.communicate()
            (job_dir / "stdout.log").write_bytes(out_b or b"")
            (job_dir / "stderr.log").write_bytes(err_b or b"")

        out_txt = (out_b or b"").decode("utf-8", "replace")
        err_txt = (err_b or b"").decode("utf-8", "replace")
        if proc.returncode == 0 and (job_dir / "result.glb").exists():
            meta = json.loads((job_dir / "result_meta.json").read_text(encoding="utf-8")) if (job_dir / "result_meta.json").exists() else {}
            motion = json.loads((session_dir / "camera_motion.json").read_text(encoding="utf-8")) if (session_dir / "camera_motion.json").exists() else {}
            is_fb = "done_fallback" in out_txt
            JOB_MANAGER.update_status(
                job_id,
                stage="done_fallback" if is_fb else "done",
                progress=100,
                fallback=is_fb,
                glb_url=f"/jobs/{job_id}/result.glb",
                provenance_glb_url=f"/jobs/{job_id}/result_provenance.glb" if (job_dir / "result_provenance.glb").exists() else None,
                pcd_glb_url=f"/jobs/{job_id}/result_pcd.glb" if (job_dir / "result_pcd.glb").exists() else None,
                obj_url=f"/jobs/{job_id}/result.obj" if (job_dir / "result.obj").exists() else None,
                ply_url=f"/jobs/{job_id}/result.ply" if (job_dir / "result.ply").exists() else None,
                vis_base=f"/jobs/{job_id}/vis" if (job_dir / "vis" / "step1_ref.jpg").exists() else None,
                triptych_url=f"/jobs/{job_id}/vis/pipeline_triptych.png" if (job_dir / "vis" / "pipeline_triptych.png").exists() else None,
                provenance=meta.get("provenance"),
                warnings=motion.get("warnings", []),
                metrics=meta,
                message=(
                    f"Video-to-3D fallback ({round(time.time() - t0, 1)}s)"
                    if is_fb
                    else f"Hoàn tất tái tạo vật thể 3D từ video [{model}] trong {round(time.time() - t0, 1)}s"
                ),
            )
        else:
            JOB_MANAGER.update_status(
                job_id,
                stage="error",
                progress=100,
                fallback=True,
                message=f"Video-to-3D lỗi: {(err_txt or out_txt)[-300:]}",
            )
    except Exception as exc:
        JOB_MANAGER.update_status(
            job_id,
            stage="error",
            progress=100,
            fallback=True,
            message=f"Video-to-3D exception: {str(exc)[:300]}",
        )


@router.post("/{session_id}/reconstruct")
async def reconstruct_video_object(
    session_id: str,
    model: str = Form("casmvsnet_refined"),
    completion: str = Form("clean_strict"),
):
    sdir = _session_dir(session_id)
    if not (sdir / "selected_frames.json").exists():
        return JSONResponse({"error": "Vui lòng chọn vật thể & chạy Tracking/Smart Frames trước"}, status_code=400)
    model = model if model in ("casmvsnet_refined", "casmvsnet_ft", "casmvsnet", "patchmatch", "mvsnet") else "casmvsnet_refined"
    completion = completion if completion in ("clean_strict", "strict", "balanced", "watertight") else "clean_strict"

    sel = json.loads((sdir / "selection.json").read_text(encoding="utf-8")) if (sdir / "selection.json").exists() else {}
    job_id, job_dir = JOB_MANAGER.create_job(
        job_type="video",
        title=f"Video 3D: {sel.get('class_name', 'object')} ({model})",
        params={"session_id": session_id, "model": model, "completion": completion},
    )
    asyncio.create_task(_run_video_3d_bg(sdir, job_id, job_dir, model, completion))
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}
