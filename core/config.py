"""Centralized configuration & 4GB VRAM / D:-drive cache safety guards for CV-11."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Storage directories (strictly under D:\học\thigiacmaytinh\cv11_solo to protect C:)
CACHE_DIR = BASE_DIR / "_cache"
JOBS_DIR = BASE_DIR / "jobs"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"
FALLBACK_DIR = BASE_DIR / "fallback_dtu"
FRONTEND_DIR = BASE_DIR / "frontend"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
DTU_TEST_DIR = BASE_DIR / "data_dtu" / "dtu_test"
DTU_ML_DIR = BASE_DIR / "data_dtu" / "ml_dataset"

# Separate isolated Python environments in WSL2
WEB_PY = Path(os.environ.get("WEB_PY", str(Path.home() / "cv11_envs/web_3d/bin/python")))
CAS_PY = Path(os.environ.get("CAS_PY", str(Path.home() / "cv11_envs/casmvs_pt/bin/python")))
CASMVS_REPO = Path(os.environ.get("CASMVS_REPO", str(Path.home() / "cv11_repos/cascade-stereo/CasMVSNet")))
CASMVS_CKPT = CHECKPOINTS_DIR / "casmvsnet_dtu.ckpt"
MVSNET_CKPT = CHECKPOINTS_DIR / "mvsnet_sparse_finetuned.ckpt"
ANIMAL_CKPT = MODELS_DIR / "animals" / "animal_completion3d.ckpt"
YOLO_SEG_WEIGHTS = MODELS_DIR / "video" / "yolov8n-seg.pt"

# Strict held-out evaluation split policy (NEVER used in training!)
HELD_OUT_DTU_SCANS = ["scan9", "scan24", "scan114"]
DTU_VAL_SCANS = ["scan48", "scan77"]


@dataclass(frozen=True)
class HardwareBudget:
    gpu_target: str = "NVIDIA GeForce RTX 3050 Laptop GPU"
    total_vram_gb: float = 4.0
    safe_vram_ceiling_gb: float = 2.4
    use_amp_fp16: bool = True
    max_batch_size: int = 1
    max_src_views_per_pass: int = 4
    max_upload_images: int = 49
    max_upload_video_mb: int = 200
    max_kept_jobs: int = 25


BUDGET = HardwareBudget()


def ensure_directories() -> None:
    for d in (
        CACHE_DIR / "torch",
        CACHE_DIR / "hf",
        CACHE_DIR / "ultralytics",
        CACHE_DIR / "matplotlib",
        JOBS_DIR,
        OUTPUTS_DIR,
        LOGS_DIR,
        FALLBACK_DIR,
        MODELS_DIR / "dtu",
        MODELS_DIR / "video",
        MODELS_DIR / "segmentation",
        MODELS_DIR / "animals",
        DATASETS_DIR / "dtu",
        DATASETS_DIR / "animals" / "raw",
        DATASETS_DIR / "animals" / "processed",
        DATASETS_DIR / "animals" / "annotations",
        DATASETS_DIR / "animals" / "splits",
        EXPERIMENTS_DIR / "charts",
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return environment dict with all ML caches redirected to D: and CUDA allocator tuned."""
    ensure_directories()
    env = os.environ.copy()
    env["TORCH_HOME"] = str(CACHE_DIR / "torch")
    env["HF_HOME"] = str(CACHE_DIR / "hf")
    env["YOLO_CONFIG_DIR"] = str(CACHE_DIR / "ultralytics")
    env["MPLCONFIGDIR"] = str(CACHE_DIR / "matplotlib")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
    env["PYTHONPATH"] = f"{BASE_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if extra:
        env.update(extra)
    return env


def resolve_python(preferred: Path) -> str:
    if preferred.exists() and os.access(preferred, os.X_OK):
        return str(preferred)
    return shutil.which("python3") or "python3"
