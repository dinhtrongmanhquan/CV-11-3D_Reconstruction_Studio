"""System Dashboard, GPU Telemetry, Live ML Charts Data, Registries & Defense Report Export APIs."""

from __future__ import annotations

import asyncio
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Form, Query
from fastapi.responses import FileResponse, JSONResponse

from core.config import (
    ANIMAL_CKPT,
    BASE_DIR,
    BUDGET,
    CAS_PY,
    CASMVS_CKPT,
    CHECKPOINTS_DIR,
    DTU_TRAIN_DIR,
    EXPERIMENTS_DIR,
    MVSNET_CKPT,
    OUTPUTS_DIR,
    YOLO_SEG_WEIGHTS,
    get_subprocess_env,
    resolve_python,
)
from core.experiment_manager import load_experiments
from core.gpu_scheduler import GPU_SCHEDULER
from core.job_manager import JOB_MANAGER
from core.registry import load_registry
from core.storage import cleanup_old_jobs, get_storage_stats

router = APIRouter(tags=["system"])
CASMVS_FT_CKPT = CHECKPOINTS_DIR / "casmvsnet_iterative_best.ckpt"
REFINER_CKPT = CHECKPOINTS_DIR / "depth_refiner_best.ckpt"


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parsed: dict[str, Any] = {}
            for k, v in r.items():
                try:
                    if v is not None and v != "":
                        val = float(v) if "." in v else int(v)
                        parsed[k] = val if (not isinstance(val, float) or val == val) else None
                    else:
                        parsed[k] = v
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


@router.get("/api/system/status")
def system_status():
    sched = GPU_SCHEDULER.snapshot()
    return {
        "ok": True,
        "scheduler": sched,
        "storage": get_storage_stats(),
        "recent_jobs": JOB_MANAGER.list_recent_jobs(limit=18),
        "components": {
            "colmap_3_12": shutil.which("colmap") is not None,
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "casmvsnet_base": CASMVS_CKPT.exists(),
            "casmvsnet_iter_ft": CASMVS_FT_CKPT.exists(),
            "depth_refiner_net": REFINER_CKPT.exists(),
            "mvsnet_classic_iter": MVSNET_CKPT.exists(),
            "dtu_official_training_119": (DTU_TRAIN_DIR / "Depths").is_dir() and (DTU_TRAIN_DIR / "Rectified").is_dir(),
            "sparsesurf_aaai2026": (Path.home() / "cv11_repos" / "SparseSurf" / "utils" / "vismvsnet.pt").exists(),
            "patchmatch_cuda": True,
            "yolov8_seg": YOLO_SEG_WEIGHTS.exists(),
            "target_isolator_3d": True,
            "animal_resunet3d": ANIMAL_CKPT.exists(),
        },
        "hardware_budget": {
            "gpu_target": BUDGET.gpu_target,
            "total_vram_gb": BUDGET.total_vram_gb,
            "safe_vram_ceiling_gb": BUDGET.safe_vram_ceiling_gb,
            "amp_bf16_fp16": True,
        },
    }


@router.post("/api/system/cleanup")
def system_cleanup(keep_latest: int = Query(default=20, ge=3, le=100)):
    active = GPU_SCHEDULER.active_job
    exclude = {active["job_id"]} if active else set()
    res = cleanup_old_jobs(keep_latest=keep_latest, exclude_ids=exclude)
    return {"ok": True, **res, "storage": get_storage_stats()}


@router.get("/api/datasets")
def get_datasets(refresh: bool = False):
    return load_registry(refresh=refresh)


@router.get("/api/experiments")
def get_experiments():
    exps = load_experiments()
    return {"count": len(exps), "experiments": list(reversed(exps))}


@router.get("/api/training/logs")
def get_training_logs():
    charts_dir = EXPERIMENTS_DIR / "charts"
    charts = sorted(p.name for p in charts_dir.glob("*.png")) if charts_dir.exists() else []
    suite_path = EXPERIMENTS_DIR / "cv_benchmark_suite.json"
    cv_suite = json.loads(suite_path.read_text(encoding="utf-8")) if suite_path.exists() else None
    return {
        "casmvsnet_ft_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_casmvsnet_ft.csv"),
        "depth_refiner_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_depth_refiner.csv"),
        "mvsnet_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_mvsnet.csv"),
        "animal_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_animal_completion.csv"),
        "dtu_benchmark": _read_csv_rows(EXPERIMENTS_DIR / "dtu_subset_logs.csv"),
        "animal_benchmark": _read_csv_rows(EXPERIMENTS_DIR / "animal_benchmark_logs.csv"),
        "cv_benchmark_suite": cv_suite,
        "charts": [{"name": c, "url": f"/experiments/charts/{c}"} for c in charts],
        "gpu": GPU_SCHEDULER.read_gpu_telemetry(),
    }


@router.get("/api/report/export")
def get_report_content():
    md_p = OUTPUTS_DIR / "CV11_Technical_Report.md"
    tex_p = OUTPUTS_DIR / "CV11_Benchmark_Tables.tex"
    return {
        "ready": md_p.exists(),
        "markdown": md_p.read_text(encoding="utf-8") if md_p.exists() else "",
        "latex": tex_p.read_text(encoding="utf-8") if tex_p.exists() else "",
        "download_md": "/api/report/download/md",
        "download_tex": "/api/report/download/tex",
        "download_json": "/api/report/download/json",
    }


@router.get("/api/report/download/{fmt}")
def download_report(fmt: str):
    files = {
        "md": (OUTPUTS_DIR / "CV11_Technical_Report.md", "text/markdown", "CV11_Technical_Report.md"),
        "tex": (OUTPUTS_DIR / "CV11_Benchmark_Tables.tex", "text/plain", "CV11_Benchmark_Tables.tex"),
        "json": (EXPERIMENTS_DIR / "cv_benchmark_suite.json", "application/json", "cv_benchmark_suite.json"),
    }
    if fmt not in files:
        return JSONResponse({"error": "Invalid format"}, status_code=400)
    fp, mime, fname = files[fmt]
    if not fp.exists():
        return JSONResponse({"error": f"{fname} not generated yet"}, status_code=404)
    return FileResponse(fp, media_type=mime, filename=fname)


@router.post("/api/ml/train_iterative")
async def trigger_iterative_training(track: str = Form("refiner")):
    """Launch iterative self-improving ML training (`casmvs` | `mvsnet` | `refiner`) safely via GPU Lock."""
    track = track if track in ("casmvs", "mvsnet", "refiner") else "refiner"
    jid, jdir = JOB_MANAGER.create_job(job_type="ml_train", title=f"Iterative ML Train: {track}", params={"track": track})

    async def _bg():
        t0 = time.time()
        cas_py = resolve_python(CAS_PY)
        env = get_subprocess_env()
        try:
            async with GPU_SCHEDULER.acquire(jid, f"ML Iterative Train ({track})"):
                JOB_MANAGER.update_status(jid, stage="training", progress=30, message=f"Đang huấn luyện học lặp đa vòng ({track}) trên RTX 3050...")
                p = await asyncio.create_subprocess_exec(
                    cas_py, "-u", str(BASE_DIR / "experiments" / "iterative_ml_trainer.py"), "--track", track,
                    cwd=str(BASE_DIR), env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                o, e = await p.communicate()
                (jdir / "train.log").write_bytes((o or b"") + b"\n" + (e or b""))
            ok = (p.returncode == 0)
            JOB_MANAGER.update_status(
                jid, stage="done" if ok else "error", progress=100, fallback=not ok,
                message=f"{'Hoàn tất' if ok else 'Lỗi'} học lặp {track} trong {round(time.time()-t0, 1)}s",
            )
        except Exception as exc:
            JOB_MANAGER.update_status(
                jid, stage="error", progress=100, fallback=True,
                message=f"Iterative ML Train exception ({track}): {str(exc)[:300]}",
            )

    asyncio.create_task(_bg())
    return {"job_id": jid, "status_url": f"/api/jobs/{jid}"}
