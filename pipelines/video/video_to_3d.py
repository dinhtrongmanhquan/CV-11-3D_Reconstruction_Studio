"""
End-to-End Video-to-3D Object Reconstruction Bridge (CV-11).

Reuses the shared CV-11 3D reconstruction core (COLMAP 3.12.6 Sparse SfM -> colmap_to_scan ->
CasMVSNet / PatchmatchMVS -> Object-Masked Fusion & Completion -> GLB/Provenance/PCD/OBJ/PLY)
while strictly isolating ONLY the user-selected object in 3D!

Key Engineering Design:
  - When `use_background_for_sfm=True` (static object, moving camera), COLMAP runs on FULL
    selected frames to achieve rock-solid camera poses from rich static scene features.
  - Then, right after MVS depth inference, we multiply each view's `prob_XXXX.npy` by the
    corresponding tracked `object_mask` (zeroing background confidence & darkening background RGB)
    so `mesh_reconstruct.py` reconstructs ONLY the selected object and NEVER the entire room!
  - If full-frame COLMAP fails (e.g., rotating turntable / moving object), automatically retries
    COLMAP with `--ImageReader.mask_path` focused strictly on the object!
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import (  # noqa: E402
    CAS_PY,
    CASMVS_CKPT,
    FALLBACK_DIR,
    MVSNET_CKPT,
    WEB_PY,
    get_subprocess_env,
    resolve_python,
)
from pipelines.dtu_mvs.colmap_to_scan import convert_colmap_txt_to_scan  # noqa: E402


def _run_colmap_sfm(images_dir: Path, work_dir: Path, masks_dir: Path | None, log_file: Path) -> bool:
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    undist_dir = work_dir / "undistorted"
    sparse_txt = work_dir / "sparse_txt"
    for d in (sparse_dir, undist_dir, sparse_txt):
        d.mkdir(parents=True, exist_ok=True)

    env = get_subprocess_env({"QT_QPA_PLATFORM": "offscreen"})
    fe_cmd = [
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.single_camera", "1",
        "--SiftExtraction.use_gpu", "0",
        "--SiftExtraction.max_image_size", "1280",
        "--SiftExtraction.max_num_features", "4096",
    ]
    if masks_dir is not None and masks_dir.exists():
        fe_cmd.extend(["--ImageReader.mask_path", str(masks_dir)])

    with log_file.open("a", encoding="utf-8") as lf:
        for step_name, cmd, timeout_s in [
            ("feature_extractor", fe_cmd, 60),
            ("exhaustive_matcher", [
                "colmap", "exhaustive_matcher",
                "--database_path", str(db_path),
                "--SiftMatching.use_gpu", "0",
            ], 45),
            ("mapper", [
                "colmap", "mapper",
                "--database_path", str(db_path),
                "--image_path", str(images_dir),
                "--output_path", str(sparse_dir),
                "--Mapper.min_num_matches", "10",
            ], 60),
        ]:
            lf.write(f"\n=== COLMAP {step_name} ===\n")
            try:
                r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
            except (subprocess.TimeoutExpired, OSError) as exc:
                lf.write(f"\n[ERROR] COLMAP {step_name} failed: {exc}\n")
                return False
            if r.returncode != 0:
                return False

        if not (sparse_dir / "0").exists():
            return False

        try:
            r_u = subprocess.run([
                "colmap", "image_undistorter",
                "--image_path", str(images_dir),
                "--input_path", str(sparse_dir / "0"),
                "--output_path", str(undist_dir),
                "--output_type", "COLMAP",
                "--max_image_size", "960",
            ], env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=45, check=False)
            if r_u.returncode != 0:
                return False

            r_c = subprocess.run([
                "colmap", "model_converter",
                "--input_path", str(undist_dir / "sparse"),
                "--output_path", str(sparse_txt),
                "--output_type", "TXT",
            ], env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=20, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            lf.write(f"\n[ERROR] COLMAP undistort/convert failed: {exc}\n")
            return False
        return r_c.returncode == 0 and (sparse_txt / "images.txt").exists()


def _apply_object_masks_to_inference(
    infer_dir: Path,
    colmap_meta: dict[str, Any],
    orig_mask_map: dict[str, Path],
) -> None:
    """Zero out background probability outside the selected object mask so ONLY the selected object becomes 3D!"""
    for rec in colmap_meta.get("records", []):
        idx = int(rec["idx"])
        orig_name = rec["orig_name"]
        mpath = orig_mask_map.get(orig_name)
        if not mpath or not mpath.exists():
            continue

        prob_file = infer_dir / f"prob_{idx:08d}.npy"
        rgb_file = infer_dir / f"rgb_{idx:08d}.png"
        if not prob_file.exists():
            continue

        prob = np.load(prob_file)
        h, w = prob.shape[:2]
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        mask_r = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        # Keep foreground object intact; suppress non-object background cleanly
        prob_masked = np.where(mask_r, prob, 0.0).astype(np.float32)
        np.save(prob_file, prob_masked)

        if rgb_file.exists():
            rgb = cv2.imread(str(rgb_file))
            if rgb is not None and rgb.shape[:2] == (h, w):
                rgb[~mask_r] = 0
                cv2.imwrite(str(rgb_file), rgb)


def reconstruct_selected_object_from_video(
    session_dir: Path,
    job_dir: Path,
    model: str = "casmvsnet_refined",
    completion: str = "clean_strict",
) -> dict[str, Any]:
    """
    Execute Stage 7 of Video-to-3D: take selected frames + masks + camera motion report from
    `session_dir` and produce isolated 3D object GLB/Provenance/PCD/OBJ/PLY in `job_dir`.
    """
    t0 = time.time()
    job_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = job_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    sel_manifest = json.loads((session_dir / "selected_frames.json").read_text(encoding="utf-8"))
    motion = json.loads((session_dir / "camera_motion.json").read_text(encoding="utf-8")) if (session_dir / "camera_motion.json").exists() else {}
    warnings = list(motion.get("warnings", []))

    sel_frames = [f for f in sel_manifest["frames"] if f.get("selected") and f.get("object_mask_path")]
    if len(sel_frames) < 2:
        raise RuntimeError("Cần ít nhất 2 frame được chọn hợp lệ để chạy tái tạo 3D từ video.")

    env = get_subprocess_env()
    cas_py = resolve_python(CAS_PY)
    web_py = resolve_python(WEB_PY)
    colmap_log = job_dir / "colmap.log"

    with tempfile.TemporaryDirectory(prefix="cv11_vid3d_") as tmp:
        tmp_path = Path(tmp)
        raw_imgs = tmp_path / "raw_images"
        obj_masks = tmp_path / "obj_masks"
        raw_imgs.mkdir(parents=True, exist_ok=True)
        obj_masks.mkdir(parents=True, exist_ok=True)

        orig_mask_map: dict[str, Path] = {}
        for k, f in enumerate(sel_frames):
            fname = f"vframe_{k:04d}.jpg"
            dst_img = raw_imgs / fname
            shutil.copy2(f["path"], dst_img)
            # COLMAP expects mask filename = <image_filename>.png (e.g., vframe_0000.jpg.png)
            mpath = Path(f["object_mask_path"])
            dst_mask = obj_masks / f"{fname}.png"
            shutil.copy2(mpath, dst_mask)
            orig_mask_map[fname] = mpath

        # Try SfM strategy matching camera motion analysis
        use_bg = bool(motion.get("use_background_for_sfm", True))
        sfm_work = tmp_path / "colmap_try1"
        sfm_ok = _run_colmap_sfm(raw_imgs, sfm_work, masks_dir=(None if use_bg else obj_masks), log_file=colmap_log)
        sfm_mode = "full_scene_pose_then_object_mask" if use_bg else "object_masked_pose"

        if not sfm_ok:
            sfm_work = tmp_path / "colmap_try2"
            sfm_ok = _run_colmap_sfm(raw_imgs, sfm_work, masks_dir=(obj_masks if use_bg else None), log_file=colmap_log)
            sfm_mode = "object_masked_pose_retry" if use_bg else "full_scene_pose_retry"

        if not sfm_ok:
            warnings.append("COLMAP không thể ước lượng camera pose từ các frame video (thiếu parallax/vân hoặc mờ) -> trả về cảnh DTU dự phòng.")
            fb = FALLBACK_DIR / "casmvsnet_3v.glb"
            if fb.exists():
                shutil.copy2(fb, job_dir / "result.glb")
            return {
                "stage": "done_fallback",
                "fallback": True,
                "sfm_mode": "failed",
                "warnings": warnings,
                "runtime_sec": round(time.time() - t0, 2),
                "message": "Video không đủ điều kiện ước lượng camera pose COLMAP -> kích hoạt cảnh dự phòng.",
            }

        scan_dir = tmp_path / "scan"
        colmap_meta = convert_colmap_txt_to_scan(
            images_dir=sfm_work / "undistorted" / "images",
            sparse_txt_dir=sfm_work / "sparse_txt",
            out_scan_dir=scan_dir,
        )
        (job_dir / "colmap_meta.json").write_text(json.dumps(colmap_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        n_reg = int(colmap_meta["registered_images"])

        infer_dir = tmp_path / "infer"
        if model == "patchmatch":
            mvs_cmd = [
                cas_py, str(BASE_DIR / "pipelines" / "dtu_mvs" / "algorithms" / "patchmatch_mvs.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--vis-dir", str(vis_dir), "--views", str(n_reg), "--mode", "optimal",
                "--max-w", "640", "--max-h", "480",
            ]
        elif model == "mvsnet" and MVSNET_CKPT.exists():
            mvs_cmd = [
                cas_py, str(BASE_DIR / "pipelines" / "dtu_mvs" / "algorithms" / "mvsnet_infer.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--vis-dir", str(vis_dir), "--ckpt", str(MVSNET_CKPT),
                "--views", str(n_reg), "--mode", "optimal", "--max-w", "384", "--max-h", "288",
            ]
        else:
            ft_ckpt = BASE_DIR / "checkpoints" / "casmvsnet_iterative_best.ckpt"
            use_ckpt = ft_ckpt if (model in ("casmvsnet_ft", "casmvsnet_refined") and ft_ckpt.exists()) else CASMVS_CKPT
            mvs_cmd = [
                cas_py, str(BASE_DIR / "backend" / "mvs_infer_sparse.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--vis-dir", str(vis_dir), "--ckpt", str(use_ckpt),
                "--views", str(n_reg), "--mode", "optimal", "--max-w", "640", "--max-h", "480",
            ]

        try:
            r_mvs = subprocess.run(mvs_cmd, env=env, capture_output=True, text=True, timeout=240, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"Video MVS inference timeout/error: {exc}") from exc
        (job_dir / "mvs.log").write_text((r_mvs.stdout or "") + "\n" + (r_mvs.stderr or ""), encoding="utf-8")
        if r_mvs.returncode != 0 or not (infer_dir / "meta.json").exists():
            raise RuntimeError(f"Video MVS inference lỗi: {(r_mvs.stderr or '')[-400:]}")

        # Strictly isolate ONLY the selected object before 3D Fusion & Mesh Reconstruction!
        _apply_object_masks_to_inference(infer_dir, colmap_meta, orig_mask_map)

        try:
            r_mesh = subprocess.run([
                web_py, str(BASE_DIR / "backend" / "mesh_reconstruct.py"),
                "--infer-dir", str(infer_dir),
                "--vis-dir", str(vis_dir),
                "--dst-glb", str(job_dir / "result.glb"),
                "--completion", completion,
                "--poisson-depth", "8",
                "--max-faces", "50000",
                "--save-ply", str(job_dir / "fused.ply"),
            ], env=env, capture_output=True, text=True, timeout=180, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"Video mesh reconstruction timeout/error: {exc}") from exc
        (job_dir / "glb.log").write_text((r_mesh.stdout or "") + "\n" + (r_mesh.stderr or ""), encoding="utf-8")
        if r_mesh.returncode != 0 or not (job_dir / "result.glb").exists():
            raise RuntimeError(f"Video mesh reconstruction lỗi: {(r_mesh.stderr or '')[-400:]}")

    meta = json.loads((job_dir / "result_meta.json").read_text(encoding="utf-8"))
    elapsed = round(time.time() - t0, 2)
    return {
        "stage": "done",
        "fallback": False,
        "sfm_mode": sfm_mode,
        "registered_frames": n_reg,
        "selected_frames_input": len(sel_frames),
        "sparse_points3d": colmap_meta["total_sparse_points3d"],
        "motion_analysis": motion,
        "warnings": warnings,
        "runtime_sec": elapsed,
        "metrics": meta,
        "provenance": meta.get("provenance"),
        "message": f"Hoàn tất tái tạo vật thể 3D từ video ({n_reg}/{len(sel_frames)} frame COLMAP · {model} · {completion}) trong {elapsed}s",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Video-to-3D Bridge CLI")
    p.add_argument("--session-dir", type=Path, required=True)
    p.add_argument("--job-dir", type=Path, required=True)
    p.add_argument("--model", default="casmvsnet_refined", choices=["casmvsnet_refined", "casmvsnet_ft", "casmvsnet", "patchmatch", "mvsnet"])
    p.add_argument("--completion", default="clean_strict", choices=["clean_strict", "strict", "balanced", "watertight"])
    args = p.parse_args()
    out = reconstruct_selected_object_from_video(args.session_dir, args.job_dir, args.model, args.completion)
    print("VIDEO_TO_3D_OK:", json.dumps({k: v for k, v in out.items() if k != "metrics"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
