"""Experiment Registry for reproducible quantitative tracking across DTU, Video, and Animal runs."""

from __future__ import annotations

import json
import math
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from core.config import BASE_DIR, EXPERIMENTS_DIR
from core.gpu_scheduler import GPUScheduler

EXP_REGISTRY_PATH = EXPERIMENTS_DIR / "experiment_registry.json"


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-JSON-compliant NaN / Inf floats with None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _git_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def load_experiments() -> list[dict[str, Any]]:
    EXP_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not EXP_REGISTRY_PATH.exists():
        return []
    try:
        raw = json.loads(EXP_REGISTRY_PATH.read_text(encoding="utf-8"))
        return _sanitize_json(raw)
    except Exception:
        return []


def log_experiment(
    *,
    branch: str,
    model_name: str,
    dataset: str,
    split: str,
    metrics: dict[str, Any],
    config: dict[str, Any] | None = None,
    checkpoint: str = "",
    seed: int = 42,
    vram_peak_gb: float | None = None,
    runtime_sec: float | None = None,
    notes: str = "",
    error: str | None = None,
) -> dict[str, Any]:
    gpu_info = GPUScheduler.read_gpu_telemetry()
    entry = _sanitize_json({
        "exp_id": f"{branch}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "branch": branch,
        "model": model_name,
        "code_commit": _git_commit(),
        "checkpoint": checkpoint,
        "dataset": dataset,
        "split": split,
        "config": config or {},
        "seed": seed,
        "gpu": gpu_info.get("name", "CPU"),
        "vram_peak_gb": vram_peak_gb,
        "runtime_sec": runtime_sec,
        "metrics": metrics,
        "notes": notes,
        "error": error,
    })
    records = load_experiments()
    records.append(entry)
    EXP_REGISTRY_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return entry
