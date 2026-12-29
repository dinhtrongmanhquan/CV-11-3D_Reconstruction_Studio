"""Unified Job Manager for Image, Video, and Animal pipelines (backwards-compatible with status.json)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from core.config import JOBS_DIR


class JobManager:
    def __init__(self, jobs_dir: Path = JOBS_DIR) -> None:
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def create_job(
        self,
        job_type: str,
        title: str,
        params: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> tuple[str, Path]:
        jid = job_id or uuid.uuid4().hex[:8]
        job_dir = self.jobs_dir / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        payload = {
            "job_id": jid,
            "job_type": job_type,
            "title": title,
            "stage": "queued",
            "progress": 5,
            "fallback": False,
            "message": f"Đã tạo job {title}, đang xếp hàng...",
            "glb_url": f"/jobs/{jid}/result.glb",
            "created_at": now,
            "updated_at": now,
            "params": params or {},
            "exports": {},
            "warnings": [],
        }
        self.write_status(jid, payload)
        return jid, job_dir

    def status_path(self, job_id: str) -> Path:
        return self.jobs_dir / job_id / "status.json"

    def write_status(self, job_id: str, payload: dict[str, Any]) -> None:
        st_path = self.status_path(job_id)
        st_path.parent.mkdir(parents=True, exist_ok=True)
        payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            tmp_name: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    "w",
                    encoding="utf-8",
                    dir=str(st_path.parent),
                    prefix=".status_",
                    suffix=".tmp",
                    delete=False,
                ) as tf:
                    json.dump(payload, tf, ensure_ascii=False, indent=2)
                    tmp_name = tf.name
                os.replace(tmp_name, st_path)
            except Exception:
                if tmp_name:
                    Path(tmp_name).unlink(missing_ok=True)
                raise

    def update_status(self, job_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            cur = self.get_status(job_id)
            if cur.get("stage") == "not_found":
                cur = {"job_id": job_id}
            cur.update(updates)
            self.write_status(job_id, cur)
            return cur

    def get_status(self, job_id: str) -> dict[str, Any]:
        st_path = self.status_path(job_id)
        if not st_path.exists():
            return {"job_id": job_id, "stage": "not_found", "fallback": True, "message": "Không tìm thấy job"}
        try:
            data = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"job_id": job_id, "stage": "error", "fallback": True, "message": f"Lỗi đọc status: {exc}"}

        # Auto-discover available export files for any legacy or new job
        job_dir = st_path.parent
        exports = dict(data.get("exports") or {})
        export_map = {
            "glb": "result.glb",
            "provenance_glb": "result_provenance.glb",
            "error_heatmap_glb": "result_error_heatmap.glb",
            "pcd_glb": "result_pcd.glb",
            "before_glb": "before_partial.glb",
            "cameras_json": "cameras_3d.json",
            "obj": "result.obj",
            "ply": "result.ply",
            "fused_ply": "fused.ply",
        }
        for key, fname in export_map.items():
            fp = job_dir / fname
            if fp.exists() and fp.stat().st_size > 0:
                exports[key] = f"/jobs/{job_id}/{fname}"
        data["exports"] = exports
        data.setdefault("job_id", job_id)
        return data

    def list_recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.jobs_dir.exists():
            return []
        entries = []
        for p in self.jobs_dir.iterdir():
            if not p.is_dir():
                continue
            st = p / "status.json"
            if not st.exists():
                continue
            try:
                mtime = st.stat().st_mtime
                data = json.loads(st.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "job_id": p.name,
                        "job_type": data.get("job_type", "image"),
                        "title": data.get("title", data.get("metrics", {}).get("scan", p.name)),
                        "stage": data.get("stage", "unknown"),
                        "fallback": bool(data.get("fallback", False)),
                        "message": data.get("message", ""),
                        "glb_url": data.get("glb_url", f"/jobs/{p.name}/result.glb"),
                        "updated_at": data.get("updated_at", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))),
                        "_mtime": mtime,
                    }
                )
            except Exception:
                continue
        entries.sort(key=lambda x: x["_mtime"], reverse=True)
        for e in entries:
            e.pop("_mtime", None)
        return entries[:limit]


JOB_MANAGER = JobManager()
