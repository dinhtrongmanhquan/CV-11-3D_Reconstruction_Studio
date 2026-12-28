"""System Dashboard, GPU Telemetry, Dataset/Experiment Registries & Training Monitor APIs."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

from core.config import (
    ANIMAL_CKPT,
    BUDGET,
    CASMVS_CKPT,
    EXPERIMENTS_DIR,
    MVSNET_CKPT,
    YOLO_SEG_WEIGHTS,
)
from core.experiment_manager import load_experiments
from core.gpu_scheduler import GPU_SCHEDULER
from core.job_manager import JOB_MANAGER
from core.registry import load_registry
from core.storage import cleanup_old_jobs, get_storage_stats

router = APIRouter(tags=["system"])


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
                        parsed[k] = float(v) if "." in v else int(v)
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
        "recent_jobs": JOB_MANAGER.list_recent_jobs(limit=15),
        "components": {
            "colmap": shutil.which("colmap") is not None,
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "casmvsnet_ckpt": CASMVS_CKPT.exists(),
            "mvsnet_classic_ckpt": MVSNET_CKPT.exists(),
            "yolov8_seg_weights": YOLO_SEG_WEIGHTS.exists(),
            "animal_completion_ckpt": ANIMAL_CKPT.exists(),
            "patchmatch_cuda": True,
        },
        "hardware_budget": {
            "gpu_target": BUDGET.gpu_target,
            "total_vram_gb": BUDGET.total_vram_gb,
            "safe_vram_ceiling_gb": BUDGET.safe_vram_ceiling_gb,
            "amp_fp16": BUDGET.use_amp_fp16,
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
    return {
        "mvsnet_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_mvsnet.csv"),
        "animal_training": _read_csv_rows(EXPERIMENTS_DIR / "train_log_animal_completion.csv"),
        "dtu_benchmark": _read_csv_rows(EXPERIMENTS_DIR / "dtu_subset_logs.csv"),
        "animal_benchmark": _read_csv_rows(EXPERIMENTS_DIR / "animal_benchmark_logs.csv"),
        "charts": [{"name": c, "url": f"/experiments/charts/{c}"} for c in charts],
        "gpu": GPU_SCHEDULER.read_gpu_telemetry(),
    }
