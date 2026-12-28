import asyncio
import csv
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
JOBS_DIR = BASE_DIR / "jobs"
FALLBACK_DIR = BASE_DIR / "fallback_dtu"
FRONTEND_DIR = BASE_DIR / "frontend"
LOGS_DIR = BASE_DIR / "logs"
DTU_TEST_DIR = BASE_DIR / "data_dtu" / "dtu_test"
LOG_CSV = LOGS_DIR / "jobs_history.csv"
RUN_SCRIPT = BASE_DIR / "backend" / "run_cv11_job.sh"
RUN_DTU_SCRIPT = BASE_DIR / "backend" / "run_dtu_scan.sh"

for d in (JOBS_DIR, FALLBACK_DIR, FRONTEND_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

if not LOG_CSV.exists():
    with LOG_CSV.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["timestamp", "job_id", "model", "views", "stage", "fallback", "elapsed_sec"]
        )

app = FastAPI(title="CV-11 Sparse-to-Dense 3D Reconstruction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GPU_LOCK = asyncio.Lock()

app.mount("/jobs", StaticFiles(directory=JOBS_DIR), name="jobs")
app.mount("/fallback", StaticFiles(directory=FALLBACK_DIR), name="fallback")
if DTU_TEST_DIR.exists():
    app.mount("/dtu_data", StaticFiles(directory=DTU_TEST_DIR), name="dtu_data")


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


def _write_status(status_file: Path, payload: dict) -> None:
    status_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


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
    """Mirror mvs_infer_sparse.py selector for 2 .. N views (cached in RAM for instant slider response)."""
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


async def _run_job_guarded(job_dir: Path, model: str, views: int) -> None:
    job_id = job_dir.name
    status_file = job_dir / "status.json"
    t0 = time.time()

    async with GPU_LOCK:
        _write_status(
            status_file,
            {
                "stage": "running",
                "fallback": False,
                "message": "Đã vào GPU, đang chạy pipeline tái tạo 3D...",
                "glb_url": f"/jobs/{job_id}/result.glb",
            },
        )
        proc = await asyncio.create_subprocess_exec(
            "bash",
            str(RUN_SCRIPT),
            str(job_dir),
            model,
            str(views),
            cwd=str(BASE_DIR),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        (job_dir / "stdout.log").write_bytes(out or b"")
        (job_dir / "stderr.log").write_bytes(err or b"")

    st = (
        json.loads(status_file.read_text(encoding="utf-8"))
        if status_file.exists()
        else {"stage": "error", "fallback": True, "message": "Không thấy status.json"}
    )
    st.setdefault("glb_url", f"/jobs/{job_id}/result.glb")
    _write_status(status_file, st)
    _append_history(
        job_id, model, views, str(st.get("stage", "error")), bool(st.get("fallback", True)), time.time() - t0
    )


async def _run_dtu_scan_guarded(
    job_dir: Path, scan: str, model: str, views: int, sampling: str, completion: str, image_ids: str
) -> None:
    job_id = job_dir.name
    status_file = job_dir / "status.json"
    t0 = time.time()

    async with GPU_LOCK:
        _write_status(
            status_file,
            {
                "stage": "mvs_infer",
                "fallback": False,
                "message": f"Bước 1–2/4: Đang chạy CasMVSNet trên {scan} ({views} ảnh, {sampling}, {completion})...",
                "glb_url": f"/jobs/{job_id}/result.glb",
            },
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
            cwd=str(BASE_DIR),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        (job_dir / "stdout.log").write_bytes(out or b"")
        (job_dir / "stderr.log").write_bytes(err or b"")

    st = (
        json.loads(status_file.read_text(encoding="utf-8"))
        if status_file.exists()
        else {"stage": "error", "fallback": True}
    )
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


@app.get("/api/health")
def health():
    glbs = sorted(p.name for p in FALLBACK_DIR.glob("*.glb"))
    return {
        "ok": True,
        "colmap_installed": shutil.which("colmap") is not None,
        "casmvs_ckpt_ready": (BASE_DIR / "checkpoints" / "casmvsnet_dtu.ckpt").exists(),
        "fallback_files": glbs,
        "gpu_busy": GPU_LOCK.locked(),
    }


@app.get("/api/metrics")
def get_metrics():
    metrics_path = FALLBACK_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"models": {}, "note": "metrics.json chưa được tạo"}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.get("/api/scans")
def list_scans():
    if not DTU_TEST_DIR.exists():
        return {"scans": [], "scan_info": []}
    names = sorted(
        (p.name for p in DTU_TEST_DIR.iterdir() if p.is_dir() and p.name.startswith("scan")),
        key=lambda s: int(s.replace("scan", "")) if s.replace("scan", "").isdigit() else 9999,
    )
    info = [{"name": n, "total_images": len(_valid_scan_cam_ids(DTU_TEST_DIR / n))} for n in names]
    return {"scans": names, "scan_info": info}


@app.get("/api/scans/{scan_name}/images")
def scan_images(scan_name: str, views: int = 3, mode: str = "optimal"):
    scan_dir = DTU_TEST_DIR / scan_name
    valid_ids = _valid_scan_cam_ids(scan_dir)
    if not valid_ids:
        return {"scan": scan_name, "total_images": 0, "all_names": [], "selected_names": [], "selected_ids": []}
    all_names = [f"{cid:08d}.jpg" for cid in valid_ids]
    clamped = max(2, min(int(views), len(valid_ids)))
    picked_ids = _select_dtu_preview_ids(scan_dir, views=clamped, mode=mode)
    picked_names = [f"{cid:08d}.jpg" for cid in picked_ids]
    return {
        "scan": scan_name,
        "mode": mode,
        "total_images": len(valid_ids),
        "all_names": all_names,
        "selected_names": picked_names,
        "selected_ids": picked_ids,
        "images": [f"/dtu_data/{scan_name}/images/{name}" for name in picked_names],
    }


@app.post("/api/reconstruct_scan")
async def reconstruct_scan(
    scan: str = Form(...),
    model: str = Form("casmvsnet"),
    views: int = Form(3),
    sampling: str = Form("optimal"),
    completion: str = Form("watertight"),
    image_names: str = Form(""),
):
    scan_dir = DTU_TEST_DIR / scan
    valid_ids = _valid_scan_cam_ids(scan_dir)
    if not valid_ids:
        return JSONResponse({"error": f"Không tìm thấy {scan}"}, status_code=404)

    views = max(2, min(int(views), len(valid_ids)))
    model = model if model in ("mvsnet", "casmvsnet") else "casmvsnet"
    sampling = sampling if sampling in ("optimal", "uniform", "random", "custom") else "optimal"
    completion = completion if completion in ("watertight", "balanced", "strict") else "watertight"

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

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    status_file = job_dir / "status.json"
    _write_status(
        status_file,
        {
            "stage": "queued",
            "fallback": False,
            "glb_url": f"/jobs/{job_id}/result.glb",
            "message": f"Đã xếp hàng dựng {scan} ({views}/{len(valid_ids)} ảnh · {sampling} · {completion})...",
        },
    )
    asyncio.create_task(
        _run_dtu_scan_guarded(job_dir, scan, model, views, sampling, completion, image_ids_str)
    )
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}", "views_clamped": views}


@app.post("/api/reconstruct")
async def reconstruct(
    model: str = Form("casmvsnet"),
    views: int = Form(3),
    files: list[UploadFile] = File(...),
):
    views = max(2, min(int(views), 49))
    model = model if model in ("mvsnet", "casmvsnet") else "casmvsnet"

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    img_dir = job_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for f in files[:24]:
        data = await f.read()
        if 0 < len(data) <= 12 * 1024 * 1024:
            (img_dir / f"{saved:04d}.jpg").write_bytes(data)
            saved += 1

    status_file = job_dir / "status.json"
    if saved < 2:
        fb = _pick_fallback_file(model, views)
        if fb is not None:
            (job_dir / "result.glb").write_bytes(fb.read_bytes())
        _write_status(
            status_file,
            {
                "stage": "done_fallback",
                "fallback": True,
                "fallback_file": fb.name if fb else None,
                "glb_url": f"/jobs/{job_id}/result.glb",
                "message": "Không đủ 2 ảnh hợp lệ -> tự động chuyển cảnh DTU dự phòng.",
            },
        )
        _append_history(job_id, model, views, "done_fallback", True, 0.0)
        return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}

    _write_status(
        status_file,
        {
            "stage": "queued",
            "fallback": False,
            "glb_url": f"/jobs/{job_id}/result.glb",
            "message": f"Đã nhận {saved} ảnh, đang xếp hàng chờ GPU...",
        },
    )
    asyncio.create_task(_run_job_guarded(job_dir, model, views))
    return {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    status_file = JOBS_DIR / job_id / "status.json"
    if not status_file.exists():
        return {"stage": "not_found", "fallback": True, "message": "Không tìm thấy job"}
    return json.loads(status_file.read_text(encoding="utf-8"))
