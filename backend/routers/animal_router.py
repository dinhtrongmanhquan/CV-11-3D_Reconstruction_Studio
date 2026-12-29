"""Animal Shape Completion & Strict 3-Zone Provenance API Router (CV-11)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from core.config import (
    ANIMAL_CKPT,
    BASE_DIR,
    CAS_PY,
    DATASETS_DIR,
    EXPERIMENTS_DIR,
    WEB_PY,
    get_subprocess_env,
    resolve_python,
)
from core.gpu_scheduler import GPU_SCHEDULER
from core.job_manager import JOB_MANAGER
from core.storage import UploadTooLargeError, save_upload_bounded

router = APIRouter(prefix="/api/animal", tags=["animal"])
COMP_SCRIPT = BASE_DIR / "pipelines" / "animal" / "completion.py"
ANIMAL_PROC_DIR = DATASETS_DIR / "animals" / "processed"
ANIMAL_SPLIT_FILE = DATASETS_DIR / "animals" / "splits" / "split_manifest.json"


@router.get("/samples")
def list_animal_samples():
    if not ANIMAL_SPLIT_FILE.exists():
        return {"ready": False, "species": [], "test_samples": [], "note": "Dataset chưa được tạo"}
    manifest = json.loads(ANIMAL_SPLIT_FILE.read_text(encoding="utf-8"))
    test_ids = set(manifest["splits"]["test"])
    samples = []
    for rec in manifest["individuals"]:
        iid = rec["individual_id"]
        if iid not in test_ids:
            continue
        samples.append({
            "individual_id": iid,
            "species": rec["species"],
            "split": "test (held-out)",
            "gt_voxels": rec["gt_voxels"],
            "partials": rec["partials"],
            "partial_preview_url": f"/animal_data/{iid}/partial_preview.png",
            "gt_preview_url": f"/animal_data/{iid}/gt_preview.png",
        })
    return {
        "ready": True,
        "dataset_name": manifest["dataset_name"],
        "license": manifest["license"],
        "model_ready": ANIMAL_CKPT.exists(),
        "species": manifest["species"],
        "split_counts": {k: len(v) for k, v in manifest["splits"].items()},
        "test_samples": samples,
        "benchmark_chart_url": "/experiments/charts/animal_completion_benchmark.png" if (EXPERIMENTS_DIR / "charts" / "animal_completion_benchmark.png").exists() else None,
        "visual_grid_url": "/experiments/charts/animal_before_after_provenance.png" if (EXPERIMENTS_DIR / "charts" / "animal_before_after_provenance.png").exists() else None,
    }


async def _run_animal_completion_bg(
    job_id: str,
    job_dir: Path,
    partial_npz: Path,
    gt_npz: Path | None,
    species_label: str,
) -> None:
    t0 = time.time()
    cas_py = resolve_python(CAS_PY)
    web_py = resolve_python(WEB_PY)
    env = get_subprocess_env()
    pred_npz = job_dir / "pred.npz"

    try:
        async with GPU_SCHEDULER.acquire(job_id, f"Animal AI Completion ({species_label})"):
            JOB_MANAGER.update_status(
                job_id,
                stage="animal_infer",
                progress=35,
                message=f"Bước 1/2: Đang chạy AnimalResUNet3D suy luận vùng hình học thiếu ({species_label})...",
            )
            p1 = await asyncio.create_subprocess_exec(
                cas_py, str(COMP_SCRIPT), "infer-npz",
                "--input-npz", str(partial_npz),
                "--out-npz", str(pred_npz),
                "--ckpt", str(ANIMAL_CKPT),
                cwd=str(BASE_DIR),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            o1, e1 = await p1.communicate()
            (job_dir / "infer.log").write_bytes((o1 or b"") + b"\n" + (e1 or b""))
            if p1.returncode != 0 or not pred_npz.exists():
                JOB_MANAGER.update_status(job_id, stage="error", progress=100, fallback=True,
                                          message=f"AnimalResUNet3D lỗi: {(e1 or o1 or b'').decode('utf-8','replace')[-300:]}")
                return

        JOB_MANAGER.update_status(
            job_id,
            stage="animal_mesh",
            progress=70,
            message="Bước 2/2: Đang dựng Before/After Mesh & gắn nhãn 3 vùng Observed / Inferred / Uncertain...",
        )
        p2 = await asyncio.create_subprocess_exec(
            web_py, str(COMP_SCRIPT), "export-mesh",
            "--partial-npz", str(partial_npz),
            "--pred-npz", str(pred_npz),
            "--out-dir", str(job_dir),
            cwd=str(BASE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        o2, e2 = await p2.communicate()
        (job_dir / "mesh.log").write_bytes((o2 or b"") + b"\n" + (e2 or b""))
        if p2.returncode != 0 or not (job_dir / "result.glb").exists():
            JOB_MANAGER.update_status(job_id, stage="error", progress=100, fallback=True,
                                      message=f"Xuất mesh động vật lỗi: {(e2 or o2 or b'').decode('utf-8','replace')[-300:]}")
            return

        out_line = (o2 or b"").decode("utf-8", "replace")
        export_meta: dict[str, Any] = {}
        for line in out_line.splitlines():
            if line.startswith("ANIMAL_EXPORT_OK:"):
                try:
                    export_meta = json.loads(line.split("ANIMAL_EXPORT_OK:", 1)[1].strip())
                except Exception:
                    pass

        # If GT voxel exists (held-out test sample), compute live 6 quantitative metrics!
        live_metrics = None
        if gt_npz is not None and gt_npz.exists():
            from pipelines.animal.evaluation import compute_6_animal_metrics
            with np.load(gt_npz) as d_gt, np.load(partial_npz) as d_p, np.load(pred_npz) as d_pr:
                live_metrics = compute_6_animal_metrics(
                    d_pr["prob"].astype(np.float32),
                    d_gt["occ"].astype(np.float32),
                    d_p["occ"].astype(np.float32),
                )

        elapsed = round(time.time() - t0, 2)
        prov = export_meta.get("provenance", {})
        JOB_MANAGER.update_status(
            job_id,
            stage="done",
            progress=100,
            fallback=False,
            glb_url=f"/jobs/{job_id}/result.glb",
            before_glb_url=f"/jobs/{job_id}/before_partial.glb",
            provenance_glb_url=f"/jobs/{job_id}/result_provenance.glb",
            pcd_glb_url=f"/jobs/{job_id}/result_pcd.glb",
            obj_url=f"/jobs/{job_id}/result.obj",
            ply_url=f"/jobs/{job_id}/result.ply",
            provenance=prov,
            metrics={
                "species": species_label,
                "runtime_sec": elapsed,
                "vertices": export_meta.get("vertices"),
                "faces": export_meta.get("faces"),
                "watertight": export_meta.get("watertight"),
                "animal_6_metrics": live_metrics,
            },
            message=(
                f"Hoàn tất Animal Shape Completion ({species_label}) trong {elapsed}s · "
                f"Observed {prov.get('observed_pct', 0)}% · Inferred {prov.get('inferred_pct', 0)}% · Uncertain {prov.get('uncertain_pct', 0)}%"
            ),
        )
    except Exception as exc:
        JOB_MANAGER.update_status(
            job_id,
            stage="error",
            progress=100,
            fallback=True,
            message=f"Animal Shape Completion exception: {str(exc)[:300]}",
        )


@router.post("/complete_sample")
async def complete_test_animal(
    individual_id: str = Form(...),
    partial_idx: int = Form(0),
):
    if not re.match(r"^[A-Za-z0-9_\-]+$", individual_id):
        return JSONResponse({"error": "individual_id không hợp lệ"}, status_code=400)
    ind_dir = (ANIMAL_PROC_DIR / individual_id).resolve()
    if not ind_dir.is_relative_to(ANIMAL_PROC_DIR.resolve()):
        return JSONResponse({"error": "individual_id không hợp lệ"}, status_code=400)
    p_npz = ind_dir / f"partial_{partial_idx}.npz"
    gt_npz = ind_dir / "gt_voxel.npz"
    if not p_npz.exists():
        return JSONResponse({"error": f"Không tìm thấy mẫu {individual_id} (partial_{partial_idx})"}, status_code=404)
    if not ANIMAL_CKPT.exists():
        return JSONResponse({"error": "Checkpoint AnimalResUNet3D chưa sẵn sàng"}, status_code=503)

    job_id, job_dir = JOB_MANAGER.create_job(
        job_type="animal",
        title=f"Animal AI: {individual_id} (partial #{partial_idx})",
        params={"individual_id": individual_id, "partial_idx": partial_idx},
    )
    asyncio.create_task(_run_animal_completion_bg(job_id, job_dir, p_npz, gt_npz, individual_id))
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}


@router.post("/complete_upload")
async def complete_uploaded_animal(
    species: str = Form("auto"),
    file: UploadFile = File(...),
):
    """Accept an incomplete 3D animal .ply/.obj point cloud or mesh and run AI Shape Completion."""
    if not ANIMAL_CKPT.exists():
        return JSONResponse({"error": "Checkpoint AnimalResUNet3D chưa sẵn sàng"}, status_code=503)

    safe_fname = Path(file.filename or "partial.ply").name[:64]
    ext = Path(safe_fname).suffix.lower()
    if ext not in (".ply", ".obj", ".stl", ".glb"):
        return JSONResponse({"error": "Vui lòng tải lên Point Cloud/Mesh (.ply, .obj, .stl, .glb) chưa hoàn chỉnh hoặc chọn mẫu Test Animal bên dưới."}, status_code=400)

    job_id, job_dir = JOB_MANAGER.create_job(
        job_type="animal",
        title=f"Animal Upload: {safe_fname} ({species[:32]})",
        params={"filename": safe_fname, "species": species[:32]},
    )
    in_path = job_dir / f"input_partial{ext}"
    try:
        written = await save_upload_bounded(file, in_path, max_bytes=60 * 1024 * 1024)
    except UploadTooLargeError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse({"error": str(exc)}, status_code=413)
    if written == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse({"error": "Tệp 3D tải lên rỗng (0 byte)."}, status_code=400)

    try:
        from pipelines.animal.completion import voxelize_point_cloud_to_64
        occ, rgb = voxelize_point_cloud_to_64(in_path)
        p_npz = job_dir / "input_partial_64.npz"
        np.savez_compressed(p_npz, occ=(occ > 0.5).astype(np.uint8), rgb=np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    except Exception as exc:
        JOB_MANAGER.update_status(job_id, stage="error", progress=100, fallback=True, message=f"Lỗi voxel hóa đầu vào: {exc}")
        return JSONResponse({"error": str(exc)}, status_code=400)

    asyncio.create_task(_run_animal_completion_bg(job_id, job_dir, p_npz, None, species))
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}
