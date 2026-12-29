"""
CV-11 Unified FastAPI Application (Image MVS + Video-to-3D + Animal Shape Completion + Studio).
100% backwards-compatible with all original CV-11 DTU endpoints while exposing modular routers.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import random
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core.config import (
    BASE_DIR,
    BUDGET,
    CASMVS_CKPT,
    DATASETS_DIR,
    DTU_TEST_DIR,
    DTU_TRAIN_DIR,
    EXPERIMENTS_DIR,
    FALLBACK_DIR,
    FRONTEND_DIR,
    JOBS_DIR,
    LOGS_DIR,
    MVSNET_CKPT,
    OUTPUTS_DIR,
    ensure_directories,
    get_subprocess_env,
)
from core.gpu_scheduler import GPU_SCHEDULER
from core.job_manager import JOB_MANAGER
from core.storage import UploadTooLargeError, save_upload_bounded
from pipelines.dtu_mvs.dtu_official_loader import (
    list_all_119_dtu_scenes,
    materialize_official_scan_dir,
)
from pipelines.dtu_mvs.image_quality import inspect_image_set
from backend.routers.animal_router import router as animal_router
from backend.routers.system_router import router as system_router
from backend.routers.video_router import router as video_router

ensure_directories()

LOG_CSV = LOGS_DIR / "jobs_history.csv"
RUN_SCRIPT = BASE_DIR / "backend" / "run_cv11_job.sh"
RUN_DTU_SCRIPT = BASE_DIR / "backend" / "run_dtu_scan.sh"

if not LOG_CSV.exists():
    with LOG_CSV.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["timestamp", "job_id", "model", "views", "stage", "fallback", "elapsed_sec"]
        )

app = FastAPI(title="CV-11 Multi-Modal 3D Reconstruction & AI Shape Completion Platform")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular routers
app.include_router(system_router)
app.include_router(video_router)
app.include_router(animal_router)

# Static mounts (preserving all original paths + adding charts & animal previews)
app.mount("/jobs", StaticFiles(directory=JOBS_DIR), name="jobs")
app.mount("/fallback", StaticFiles(directory=FALLBACK_DIR), name="fallback")
if DTU_TEST_DIR.exists():
    app.mount("/dtu_data", StaticFiles(directory=DTU_TEST_DIR), name="dtu_data")
if (DTU_TRAIN_DIR / "Rectified").exists():
    app.mount("/dtu_train_rect", StaticFiles(directory=DTU_TRAIN_DIR / "Rectified"), name="dtu_train_rect")
if EXPERIMENTS_DIR.exists():
    app.mount("/experiments", StaticFiles(directory=EXPERIMENTS_DIR), name="experiments")
ANIMAL_PROC_DIR = DATASETS_DIR / "animals" / "processed"
ANIMAL_PROC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/animal_data", StaticFiles(directory=ANIMAL_PROC_DIR), name="animal_data")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")

VALID_MVS_MODELS = ("casmvsnet", "casmvsnet_refined", "casmvsnet_ft", "sparsesurf", "patchmatch", "mvsnet")
VALID_COMPLETIONS = ("clean_smooth", "clean_strict", "strict", "balanced", "watertight")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_DTU_RESULT_CACHE: dict[str, str] = {}


def _safe_child(base: Path, name: str) -> Path | None:
    if not name or not _SAFE_TOKEN_RE.match(name):
        return None
    p = (base / name).resolve()
    return p if p.is_relative_to(base.resolve()) else None


def _resolve_any_dtu_scan_dir(scan_name: str, light_idx: int = 3) -> Path | None:
    if not scan_name or not _SAFE_TOKEN_RE.match(scan_name) or not scan_name.startswith("scan"):
        return None
    return materialize_official_scan_dir(scan_name, light_idx=light_idx)


def _scan_image_url(scan_name: str, vid: int, light_idx: int = 3) -> str:
    if light_idx == 3 and (DTU_TEST_DIR / scan_name / "images" / f"{vid:08d}.jpg").exists():
        return f"/dtu_data/{scan_name}/images/{vid:08d}.jpg"
    return f"/dtu_train_rect/{scan_name}_train/rect_{vid + 1:03d}_{max(0, min(int(light_idx), 6))}_r5000.png"


def _pick_fallback_file(model: str, views: int) -> Path | None:
    nearest_v = 2 if views <= 2 else (3 if views <= 4 else 5)
    candidates = [
        FALLBACK_DIR / f"{model}_{nearest_v}v.glb",
        FALLBACK_DIR / f"casmvsnet_{nearest_v}v.glb",
        FALLBACK_DIR / "casmvsnet_3v.glb",
        FALLBACK_DIR / "mvsnet_3v.glb",
    ]
    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            return path
    any_glb = sorted(FALLBACK_DIR.glob("*.glb"))
    return any_glb[0] if any_glb else None


def _append_history(
    job_id: str, model: str, views: int, stage: str, fallback: bool, elapsed: float
) -> None:
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                time.strftime("%Y-%m-%d %H:%M:%S"),
                job_id,
                model,
                views,
                stage,
                fallback,
                round(elapsed, 2),
            ]
        )


_SCAN_IDS_CACHE: dict[str, list[int]] = {}
_SCAN_GEOM_CACHE: dict[str, tuple[dict, dict, dict]] = {}


def _valid_scan_cam_ids(scan_dir: Path) -> list[int]:
    key = str(scan_dir)
    if key in _SCAN_IDS_CACHE:
        return _SCAN_IDS_CACHE[key]
    img_dir = scan_dir / "images"
    cam_dir = scan_dir / "cams"
    if not img_dir.exists():
        return []
    img_files = os.listdir(img_dir)
    cam_set = set(os.listdir(cam_dir)) if cam_dir.exists() else None
    ids = []
    for name in img_files:
        stem, ext = os.path.splitext(name)
        if ext.lower() in (".jpg", ".jpeg", ".png") and stem.isdigit():
            cid = int(stem)
            if cam_set is None or f"{cid:08d}_cam.txt" in cam_set:
                ids.append(cid)
    ids.sort()
    _SCAN_IDS_CACHE[key] = ids
    return ids


def _select_dtu_preview_ids(scan_dir: Path, views: int, mode: str = "optimal", seed: int = 42) -> list[int]:
    all_ids = _valid_scan_cam_ids(scan_dir)
    if not all_ids:
        return []
    views = max(2, min(int(views), len(all_ids)))
    if views >= len(all_ids):
        return list(all_ids)

    cam_dir = scan_dir / "cams"
    if not cam_dir.exists():
        idxs = np.linspace(0, len(all_ids) - 1, views).round().astype(int).tolist()
        return [all_ids[i] for i in idxs]

    key = str(scan_dir)
    if key in _SCAN_GEOM_CACHE:
        centers, fwds, ups = _SCAN_GEOM_CACHE[key]
    else:
        centers, fwds, ups = {}, {}, {}
        for cid in all_ids:
            lines = [ln.strip() for ln in (cam_dir / f"{cid:08d}_cam.txt").read_text(encoding="utf-8").splitlines()]
            ext = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape(4, 4)
            R, t = ext[:3, :3], ext[:3, 3]
            centers[cid] = -R.T @ t
            fwds[cid] = R[2, :]
            ups[cid] = -R[1, :]
        _SCAN_GEOM_CACHE[key] = (centers, fwds, ups)

    sc = np.mean([centers[c] + 650.0 * fwds[c] for c in all_ids], axis=0)
    dirs = {c: (centers[c] - sc) / max(float(np.linalg.norm(centers[c] - sc)), 1e-8) for c in all_ids}
    mean_dir = np.mean([dirs[c] for c in all_ids], axis=0)
    mean_dir /= max(float(np.linalg.norm(mean_dir)), 1e-8)

    def ang(a: int, b: int) -> float:
        return float(np.degrees(np.arccos(np.clip(float(dirs[a] @ dirs[b]), -1.0, 1.0))))

    center_cam = min(all_ids, key=lambda c: float(np.degrees(np.arccos(np.clip(float(dirs[c] @ mean_dir), -1.0, 1.0)))))

    if mode == "random":
        rng = random.Random(seed)
        pool = [c for c in all_ids if c != center_cam]
        if views <= 6 and len(pool) > 22:
            pool = sorted(pool, key=lambda c: ang(center_cam, c))[:22]
        return [center_cam] + rng.sample(pool, k=min(views - 1, len(pool)))

    if mode == "uniform":
        idxs = np.linspace(0, len(all_ids) - 1, views).round().astype(int).tolist()
        seen = []
        for idx in idxs:
            if all_ids[idx] not in seen:
                seen.append(all_ids[idx])
        for c in all_ids:
            if len(seen) >= views:
                break
            if c not in seen:
                seen.append(c)
        return seen

    z_ax = mean_dir
    mean_up = np.mean([ups[c] for c in all_ids], axis=0)
    mean_up /= max(float(np.linalg.norm(mean_up)), 1e-8)
    y_ax = mean_up - float(np.dot(mean_up, z_ax)) * z_ax
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-8)
    x_ax = np.cross(y_ax, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-8)
    R_dome = np.vstack([x_ax, y_ax, z_ax])

    az_el = {}
    for cid in all_ids:
        v = R_dome @ dirs[cid]
        az_el[cid] = (
            float(np.degrees(np.arctan2(v[0], v[2]))),
            float(np.degrees(np.arcsin(np.clip(v[1], -1.0, 1.0)))),
        )

    if views == 2:
        targets = [(-10.0, 2.0), (13.0, -2.0)]
    elif views == 3:
        targets = [(-19.0, -2.0), (1.0, 18.0), (22.0, -1.0)]
    elif views == 4:
        targets = [(1.0, 4.0), (-22.0, -2.0), (23.0, -1.0), (1.0, 28.0)]
    else:
        targets = [(2.0, 4.0), (-24.0, -2.0), (25.0, 0.0), (12.0, 31.0), (1.0, -17.0)]

    chosen: list[int] = []
    for t_az, t_el in targets:
        best = min(
            (c for c in all_ids if c not in chosen),
            key=lambda c: (az_el[c][0] - t_az) ** 2 + (az_el[c][1] - t_el) ** 2,
            default=None,
        )
        if best is not None:
            chosen.append(best)

    while len(chosen) < views:
        best_cam = max(
            (c for c in all_ids if c not in chosen),
            key=lambda c: min(ang(c, s) for s in chosen),
        )
        chosen.append(best_cam)

    return chosen


async def _run_job_guarded(
    job_dir: Path,
    model: str,
    views: int,
    completion: str = "clean_strict",
    target_prompt: str = "",
    isolate_target: bool = True,
) -> None:
    job_id = job_dir.name
    t0 = time.time()
    env = get_subprocess_env()

    async with GPU_SCHEDULER.acquire(job_id, f"Multi-Image 3D ({model})"):
        JOB_MANAGER.update_status(
            job_id,
            stage="running",
            progress=15,
            message=f"Đã vào GPU, đang chạy Target Isolation + COLMAP + {model} ({views} ảnh, {completion})...",
        )
        proc = await asyncio.create_subprocess_exec(
            "bash",
            str(RUN_SCRIPT),
            str(job_dir),
            model,
            str(views),
            completion,
            target_prompt,
            "1" if isolate_target else "0",
            cwd=str(BASE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        (job_dir / "stdout.log").write_bytes(out or b"")
        (job_dir / "stderr.log").write_bytes(err or b"")

    st = JOB_MANAGER.get_status(job_id)
    _append_history(
        job_id, model, views, str(st.get("stage", "error")), bool(st.get("fallback", True)), time.time() - t0
    )


async def _run_dtu_scan_guarded(
    job_dir: Path,
    scan: str,
    model: str,
    views: int,
    sampling: str,
    completion: str,
    image_ids: str,
    isolate_target: bool = True,
    scan_dir_override: Path | None = None,
) -> None:
    job_id = job_dir.name
    t0 = time.time()
    env = get_subprocess_env()

    async with GPU_SCHEDULER.acquire(job_id, f"DTU {scan} ({model}, {views}v)"):
        JOB_MANAGER.update_status(
            job_id,
            stage="mvs_infer",
            progress=20,
            message=f"Bước 1–2/4: Đang chạy {model} trên {scan} ({views} ảnh, {sampling}, {completion})...",
        )
        proc = await asyncio.create_subprocess_exec(
            "bash",
            str(RUN_DTU_SCRIPT),
            str(job_dir),
            scan,
            model,
            str(views),
            sampling,
            completion,
            image_ids,
            "1" if isolate_target else "0",
            str(scan_dir_override) if scan_dir_override is not None else "",
            cwd=str(BASE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        (job_dir / "stdout.log").write_bytes(out or b"")
        (job_dir / "stderr.log").write_bytes(err or b"")

    st = JOB_MANAGER.get_status(job_id)
    _append_history(
        job_id,
        f"{model}:{scan}:{sampling}:{completion}",
        views,
        str(st.get("stage", "error")),
        bool(st.get("fallback", True)),
        time.time() - t0,
    )


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "frontend/index.html not found"}, status_code=404)
    return FileResponse(index_path)


@app.get("/studio.js")
def serve_studio_js():
    js_path = FRONTEND_DIR / "studio.js"
    if not js_path.exists():
        return JSONResponse({"error": "frontend/studio.js not found"}, status_code=404)
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/api/health")
def health():
    glbs = sorted(p.name for p in FALLBACK_DIR.glob("*.glb"))
    return {
        "ok": True,
        "colmap_installed": shutil.which("colmap") is not None,
        "casmvs_ckpt_ready": CASMVS_CKPT.exists(),
        "mvsnet_ckpt_ready": MVSNET_CKPT.exists(),
        "fallback_files": glbs,
        "gpu_busy": GPU_SCHEDULER.is_busy,
    }


@app.get("/api/metrics")
def get_metrics():
    metrics_path = FALLBACK_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"models": {}, "note": "metrics.json chưa được tạo"}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.get("/api/scans")
def list_scans(split: str = "all"):
    all_scenes = list_all_119_dtu_scenes()
    if split in ("test", "val", "train"):
        all_scenes = [s for s in all_scenes if s["split"] == split]
    names = [s["name"] for s in all_scenes]
    counts = {
        "total": len(all_scenes),
        "test": sum(1 for s in all_scenes if s["split"] == "test"),
        "val": sum(1 for s in all_scenes if s["split"] == "val"),
        "train": sum(1 for s in all_scenes if s["split"] == "train"),
    }
    return {"scans": names, "scan_info": all_scenes, "counts": counts}


@app.get("/api/scans/{scan_name}/images")
def scan_images(scan_name: str, views: int = 3, mode: str = "optimal", light: int = 3):
    scan_dir = _resolve_any_dtu_scan_dir(scan_name, light_idx=light)
    valid_ids = _valid_scan_cam_ids(scan_dir) if scan_dir else []
    if not valid_ids:
        return {"scan": scan_name, "total_images": 0, "all_names": [], "all_urls": [], "selected_names": [], "selected_ids": []}
    all_names = [f"{cid:08d}.jpg" for cid in valid_ids]
    all_urls = [_scan_image_url(scan_name, cid, light_idx=light) for cid in valid_ids]
    clamped = max(2, min(int(views), len(valid_ids)))
    picked_ids = _select_dtu_preview_ids(scan_dir, views=clamped, mode=mode)
    picked_names = [f"{cid:08d}.jpg" for cid in picked_ids]
    return {
        "scan": scan_name,
        "mode": mode,
        "light": light,
        "total_images": len(valid_ids),
        "all_names": all_names,
        "all_urls": all_urls,
        "url_map": {f"{cid:08d}.jpg": _scan_image_url(scan_name, cid, light_idx=light) for cid in valid_ids},
        "selected_names": picked_names,
        "selected_ids": picked_ids,
        "images": [_scan_image_url(scan_name, cid, light_idx=light) for cid in picked_ids],
    }


@app.post("/api/image/inspect")
async def inspect_uploaded_images(files: list[UploadFile] = File(...)):
    """Pre-flight quality, blur, duplicate & view diversity inspection for uploaded photos."""
    tmp_id = f"_iq_{uuid.uuid4().hex[:6]}"
    tmp_dir = JOBS_DIR / tmp_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    max_img_bytes = 15 * 1024 * 1024
    try:
        for i, f in enumerate(files[: BUDGET.max_upload_images]):
            ext = Path(f.filename or f"{i:04d}.jpg").suffix.lower() or ".jpg"
            stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(f.filename or "img").stem)[:20] or "img"
            p = tmp_dir / f"{i:04d}_{stem}{ext}"
            written = await save_upload_bounded(f, p, max_bytes=max_img_bytes)
            if written > 0:
                paths.append(p)
        report = inspect_image_set(paths)
    except UploadTooLargeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=413)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return report


@app.post("/api/reconstruct_scan")
async def reconstruct_scan(
    scan: str = Form(...),
    model: str = Form("casmvsnet"),
    views: int = Form(5),
    sampling: str = Form("optimal"),
    completion: str = Form("clean_smooth"),
    image_names: str = Form(""),
    isolate_target: bool = Form(False),
    force_rerun: bool = Form(False),
    light: int = Form(3),
):
    scan_dir = _resolve_any_dtu_scan_dir(scan, light_idx=light)
    valid_ids = _valid_scan_cam_ids(scan_dir) if scan_dir else []
    if not valid_ids:
        return JSONResponse({"error": f"Không tìm thấy {scan}"}, status_code=404)

    views = max(2, min(int(views), len(valid_ids)))
    model = model if model in VALID_MVS_MODELS else "casmvsnet"
    sampling = sampling if sampling in ("optimal", "uniform", "random", "custom") else "optimal"
    completion = completion if completion in VALID_COMPLETIONS else "clean_smooth"

    parsed_ids = []
    if image_names.strip():
        valid_set = set(valid_ids)
        for tok in image_names.split(","):
            stem = Path(tok.strip()).stem
            if stem.isdigit() and int(stem) in valid_set:
                parsed_ids.append(stem)
    image_ids_str = ",".join(parsed_ids) if (sampling == "custom" and len(parsed_ids) >= 2) else ""
    if image_ids_str:
        views = len(parsed_ids)

    cache_key = f"{scan}|L{light}|{model}|{views}|{sampling}|{completion}|{image_ids_str}|{int(isolate_target)}"
    if not force_rerun and cache_key in _DTU_RESULT_CACHE:
        cached_id = _DTU_RESULT_CACHE[cache_key]
        if (JOBS_DIR / cached_id / "result.glb").exists() and (JOBS_DIR / cached_id / "status.json").exists():
            return {"job_id": cached_id, "status_url": f"/api/jobs/{cached_id}", "views_clamped": views, "cached": True}

    job_id, job_dir = JOB_MANAGER.create_job(
        job_type="image",
        title=f"{scan} [{model}] ({views}v · {completion})",
        params={"scan": scan, "light": light, "model": model, "views": views, "sampling": sampling, "completion": completion, "isolate_target": isolate_target},
    )

    async def _run_and_cache() -> None:
        await _run_dtu_scan_guarded(job_dir, scan, model, views, sampling, completion, image_ids_str, isolate_target, scan_dir_override=scan_dir)
        st = JOB_MANAGER.get_status(job_id)
        if st.get("stage") == "done" and not st.get("fallback"):
            _DTU_RESULT_CACHE[cache_key] = job_id

    asyncio.create_task(_run_and_cache())
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}", "views_clamped": views, "cached": False}


@app.post("/api/reconstruct_compare")
async def reconstruct_compare(
    scan: str = Form(...),
    model_a: str = Form("casmvsnet"),
    model_b: str = Form("patchmatch"),
    views: int = Form(5),
    sampling: str = Form("optimal"),
    completion: str = Form("clean_smooth"),
    light: int = Form(3),
):
    """Launch two MVS algorithms sequentially (GPU-locked) on the exact same scan & views for synced 3D comparison."""
    scan_dir = _resolve_any_dtu_scan_dir(scan, light_idx=light)
    valid_ids = _valid_scan_cam_ids(scan_dir) if scan_dir else []
    if not valid_ids:
        return JSONResponse({"error": f"Không tìm thấy {scan}"}, status_code=404)
    views = max(2, min(int(views), len(valid_ids)))
    completion = completion if completion in VALID_COMPLETIONS else "clean_smooth"

    jobs = {}
    for slot, mod in (("a", model_a), ("b", model_b)):
        m = mod if mod in VALID_MVS_MODELS else "casmvsnet"
        jid, jdir = JOB_MANAGER.create_job(
            job_type="image",
            title=f"Compare {scan} [{m}] ({views}v)",
            params={"scan": scan, "light": light, "model": m, "views": views, "sampling": sampling, "completion": completion},
        )
        asyncio.create_task(_run_dtu_scan_guarded(jdir, scan, m, views, sampling, completion, "", False, scan_dir_override=scan_dir))
        jobs[slot] = {"job_id": jid, "model": m, "status_url": f"/api/jobs/{jid}"}
    return {"scan": scan, "views": views, "jobs": jobs}


@app.post("/api/reconstruct")
async def reconstruct(
    model: str = Form("casmvsnet"),
    views: int = Form(5),
    completion: str = Form("clean_smooth"),
    target_prompt: str = Form(""),
    isolate_target: bool = Form(True),
    files: list[UploadFile] = File(...),
):
    views = max(2, min(int(views), 49))
    model = model if model in VALID_MVS_MODELS else "casmvsnet"
    completion = completion if completion in VALID_COMPLETIONS else "clean_smooth"

    job_id, job_dir = JOB_MANAGER.create_job(
        job_type="image",
        title=f"Upload 3D [{model}] ({target_prompt or 'auto target'}, {len(files)} ảnh)",
        params={"model": model, "views": views, "completion": completion, "target_prompt": target_prompt, "isolate_target": isolate_target},
    )
    img_dir = job_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    max_img_bytes = 15 * 1024 * 1024
    try:
        for f in files[:49]:
            dst = img_dir / f"{len(saved_paths):04d}.jpg"
            written = await save_upload_bounded(f, dst, max_bytes=max_img_bytes)
            if written > 0:
                saved_paths.append(dst)
    except UploadTooLargeError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=413)

    quality = inspect_image_set(saved_paths) if saved_paths else {"valid_images": 0, "warnings": ["Không có ảnh hợp lệ"]}

    if len(saved_paths) < 2:
        fb = _pick_fallback_file(model, views)
        if fb is not None:
            (job_dir / "result.glb").write_bytes(fb.read_bytes())
        JOB_MANAGER.update_status(
            job_id,
            stage="done_fallback",
            progress=100,
            fallback=True,
            fallback_file=fb.name if fb else None,
            image_quality=quality,
            warnings=quality.get("warnings", []),
            message="Không đủ 2 ảnh hợp lệ -> tự động chuyển cảnh DTU dự phòng.",
        )
        _append_history(job_id, model, views, "done_fallback", True, 0.0)
        return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}", "image_quality": quality}

    JOB_MANAGER.update_status(
        job_id,
        image_quality=quality,
        warnings=quality.get("warnings", []),
        message=f"Đã nhận {len(saved_paths)} ảnh (Diversity {quality.get('view_diversity_score', 0)}/100 · Target: {target_prompt or 'Auto Isolate'}), đang xếp hàng GPU...",
    )
    asyncio.create_task(_run_job_guarded(job_dir, model, min(views, len(saved_paths)), completion, target_prompt, isolate_target))
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}", "image_quality": quality}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if not _safe_child(JOBS_DIR, job_id):
        return JSONResponse({"stage": "not_found", "error": "Invalid job_id"}, status_code=400)
    return JOB_MANAGER.get_status(job_id)


@app.get("/api/jobs/{job_id}/download/{fmt}")
def download_job_asset(job_id: str, fmt: str):
    jdir = _safe_child(JOBS_DIR, job_id)
    if jdir is None:
        return JSONResponse({"error": "Invalid job_id"}, status_code=400)
    fmt_map = {
        "glb": ("result.glb", "model/gltf-binary"),
        "provenance": ("result_provenance.glb", "model/gltf-binary"),
        "error_heatmap": ("result_error_heatmap.glb", "model/gltf-binary"),
        "pcd": ("result_pcd.glb", "model/gltf-binary"),
        "before": ("before_partial.glb", "model/gltf-binary"),
        "cameras": ("cameras_3d.json", "application/json"),
        "obj": ("result.obj", "text/plain"),
        "ply": ("result.ply", "application/octet-stream"),
        "fused_ply": ("fused.ply", "application/octet-stream"),
    }
    if fmt not in fmt_map:
        return JSONResponse({"error": f"Unsupported format {fmt}"}, status_code=400)
    fname, mime = fmt_map[fmt]
    fp = jdir / fname
    if not fp.exists():
        return JSONResponse({"error": f"File {fname} chưa tồn tại cho job {job_id}"}, status_code=404)
    return FileResponse(fp, media_type=mime, filename=f"cv11_{job_id}_{fname}")
