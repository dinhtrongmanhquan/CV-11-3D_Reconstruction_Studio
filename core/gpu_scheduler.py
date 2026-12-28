"""Single-GPU lock, live RTX 3050 telemetry, and serialized job scheduler for CV-11."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Any

from core.config import BUDGET


class GPUScheduler:
    """Ensures at most ONE GPU-heavy job runs at a time on RTX 3050 4 GB VRAM."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._active_job: dict[str, Any] | None = None
        self._queue_count: int = 0
        self._history_count: int = 0

    @property
    def is_busy(self) -> bool:
        return self._lock.locked()

    @property
    def active_job(self) -> dict[str, Any] | None:
        return dict(self._active_job) if self._active_job else None

    @property
    def queue_length(self) -> int:
        return max(0, self._queue_count - (1 if self.is_busy else 0))

    @asynccontextmanager
    async def acquire(self, job_id: str, task_name: str):
        self._queue_count += 1
        try:
            async with self._lock:
                self._active_job = {
                    "job_id": job_id,
                    "task_name": task_name,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "started_ts": time.time(),
                }
                try:
                    yield
                finally:
                    self._active_job = None
                    self._history_count += 1
        finally:
            self._queue_count = max(0, self._queue_count - 1)

    @staticmethod
    def read_gpu_telemetry() -> dict[str, Any]:
        """Query nvidia-smi without importing PyTorch inside web_3d."""
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 6:
                    used_mb = float(parts[1])
                    free_mb = float(parts[2])
                    total_mb = float(parts[3])
                    return {
                        "available": True,
                        "name": parts[0],
                        "vram_used_mb": round(used_mb, 1),
                        "vram_free_mb": round(free_mb, 1),
                        "vram_total_mb": round(total_mb, 1),
                        "vram_used_pct": round(100.0 * used_mb / max(total_mb, 1.0), 1),
                        "gpu_util_pct": float(parts[4]),
                        "temp_c": float(parts[5]),
                        "safe_ceiling_gb": BUDGET.safe_vram_ceiling_gb,
                    }
        except Exception as exc:
            return {"available": False, "error": str(exc)}
        return {"available": False, "error": "nvidia-smi unavailable"}

    @staticmethod
    def read_ram_telemetry() -> dict[str, Any]:
        info: dict[str, int] = {}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        toks = v.strip().split()
                        if toks and toks[0].isdigit():
                            info[k] = int(toks[0])  # kB
            total_gb = info.get("MemTotal", 0) / (1024 * 1024)
            avail_gb = info.get("MemAvailable", 0) / (1024 * 1024)
            used_gb = max(0.0, total_gb - avail_gb)
            return {
                "ram_total_gb": round(total_gb, 2),
                "ram_used_gb": round(used_gb, 2),
                "ram_avail_gb": round(avail_gb, 2),
                "cpu_cores": os.cpu_count() or 1,
            }
        except Exception:
            return {"cpu_cores": os.cpu_count() or 1}

    def snapshot(self) -> dict[str, Any]:
        return {
            "gpu_busy": self.is_busy,
            "queue_length": self.queue_length,
            "completed_since_boot": self._history_count,
            "active_job": self.active_job,
            "gpu": self.read_gpu_telemetry(),
            "host": self.read_ram_telemetry(),
        }


GPU_SCHEDULER = GPUScheduler()
