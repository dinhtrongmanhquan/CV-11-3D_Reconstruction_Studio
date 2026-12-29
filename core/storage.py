"""Disk monitoring and safe job storage retention for CV-11 (fast TTL-cached for WSL2 /mnt/d)."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from core.config import BUDGET, CACHE_DIR, JOBS_DIR, OUTPUTS_DIR

_STORAGE_CACHE: tuple[float, dict[str, Any]] | None = None
_CACHE_TTL_SEC = 45.0


def _shallow_dir_size_mb(path: Path, max_depth: int = 2) -> float:
    """Fast bounded-depth size scan avoiding slow deep NTFS 9P walks."""
    if not path.exists():
        return 0.0
    total = 0

    def _walk(cur: Path, depth: int) -> None:
        nonlocal total
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            _walk(Path(entry.path), depth + 1)
                    except OSError:
                        pass
        except OSError:
            pass

    _walk(path, 0)
    return round(total / (1024 * 1024), 2)


def get_storage_stats(force_refresh: bool = False) -> dict[str, Any]:
    global _STORAGE_CACHE
    now = time.time()
    if not force_refresh and _STORAGE_CACHE is not None and (now - _STORAGE_CACHE[0]) < _CACHE_TTL_SEC:
        return dict(_STORAGE_CACHE[1])

    stats: dict[str, Any] = {}
    for label, mount in (("drive_c", Path("/mnt/c")), ("drive_d", Path("/mnt/d"))):
        if mount.exists():
            u = shutil.disk_usage(mount)
            stats[label] = {
                "total_gb": round(u.total / (1024**3), 1),
                "free_gb": round(u.free / (1024**3), 1),
                "used_pct": round(100.0 * u.used / max(u.total, 1), 1),
            }
    job_dirs = [p for p in JOBS_DIR.iterdir() if p.is_dir()] if JOBS_DIR.exists() else []
    stats["jobs_count"] = len(job_dirs)
    stats["jobs_size_mb"] = _shallow_dir_size_mb(JOBS_DIR, max_depth=2)
    stats["outputs_size_mb"] = _shallow_dir_size_mb(OUTPUTS_DIR, max_depth=2)
    stats["cache_size_mb"] = _shallow_dir_size_mb(CACHE_DIR, max_depth=1)
    stats["retention_limit"] = BUDGET.max_kept_jobs
    _STORAGE_CACHE = (now, stats)
    return dict(stats)


class UploadTooLargeError(ValueError):
    """Raised when a streamed upload exceeds its configured byte ceiling."""


async def save_upload_bounded(
    upload: Any,
    dst: Path,
    max_bytes: int,
    chunk_size: int = 1024 * 1024,
) -> int:
    """Stream an UploadFile to disk in bounded chunks, aborting immediately if `max_bytes` is exceeded."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with dst.open("wb") as out_f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise UploadTooLargeError(
                        f"Tệp tải lên vượt quá giới hạn {round(max_bytes / (1024 * 1024), 1)} MB"
                    )
                out_f.write(chunk)
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    if total == 0:
        dst.unlink(missing_ok=True)
    return total


def cleanup_old_jobs(keep_latest: int = BUDGET.max_kept_jobs, exclude_ids: set[str] | None = None) -> dict[str, Any]:
    """Delete oldest job folders beyond `keep_latest` safely without touching datasets or checkpoints."""
    exclude = exclude_ids or set()
    if not JOBS_DIR.exists():
        return {"removed": 0, "freed_mb": 0.0, "remaining": 0}

    dirs = [p for p in JOBS_DIR.iterdir() if p.is_dir() and p.name not in exclude]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    to_remove = dirs[max(1, keep_latest):]

    freed_mb = 0.0
    removed_ids = []
    for d in to_remove:
        freed_mb += _shallow_dir_size_mb(d, max_depth=2)
        shutil.rmtree(d, ignore_errors=True)
        removed_ids.append(d.name)

    # Invalidate storage cache
    get_storage_stats(force_refresh=True)
    return {
        "removed": len(removed_ids),
        "removed_ids": removed_ids,
        "freed_mb": round(freed_mb, 2),
        "remaining": len(dirs) - len(removed_ids),
    }
