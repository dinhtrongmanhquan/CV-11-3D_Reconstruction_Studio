"""
COLMAP 3.12.6 Sparse SfM -> CV-11 DTU-Compatible Scan Converter (`colmap_to_scan.py`).

Takes an undistorted COLMAP workspace (`images/` + `sparse_txt/{cameras,images,points3D}.txt`)
and produces a standardized scan folder:
  out_scan/
    images/00000000.jpg ...
    cams/00000000_cam.txt ...   (exact DTU format: extrinsic, intrinsic, depth_min, depth_interval)
    pair.txt
    colmap_meta.json

Works seamlessly for BOTH real multi-image uploads AND Video-to-3D extracted frames!
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    q = np.asarray(qvec, dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / nrm
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def _read_cameras_txt(path: Path) -> dict[int, dict]:
    cams = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cid = int(toks[0])
        model = toks[1]
        w, h = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE", "FOV"):
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        else:
            fx = fy = params[0]
            cx, cy = w / 2.0, h / 2.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        cams[cid] = {"model": model, "width": w, "height": h, "K": K}
    return cams


def _read_images_txt(path: Path) -> list[dict]:
    # Preserve blank lines after image header lines (COLMAP writes an empty 2nd line when an image has 0 keypoints!)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("#")]
    images = []
    i = 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        toks = lines[i].split()
        img_id = int(toks[0])
        qvec = np.array([float(x) for x in toks[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in toks[5:8]], dtype=np.float64)
        cam_id = int(toks[8])
        name = " ".join(toks[9:])
        pts_line = lines[i + 1].split() if i + 1 < len(lines) else []
        p3d_ids = []
        for k in range(2, len(pts_line), 3):
            pid = int(pts_line[k])
            if pid != -1:
                p3d_ids.append(pid)
        images.append({
            "image_id": img_id,
            "R": _qvec2rotmat(qvec),
            "t": tvec,
            "cam_id": cam_id,
            "name": name,
            "point3d_ids": p3d_ids,
        })
        i += 2
    images.sort(key=lambda x: x["name"])
    return images


def _read_points3d_txt(path: Path) -> dict[int, np.ndarray]:
    pts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        pid = int(toks[0])
        pts[pid] = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
    return pts


def convert_colmap_txt_to_scan(
    images_dir: Path,
    sparse_txt_dir: Path,
    out_scan_dir: Path,
    max_d: int = 192,
    scale_to_mm: float = 1.0,
) -> dict:
    cams = _read_cameras_txt(sparse_txt_dir / "cameras.txt")
    images = _read_images_txt(sparse_txt_dir / "images.txt")
    pts3d = _read_points3d_txt(sparse_txt_dir / "points3D.txt")

    if len(images) < 2:
        raise RuntimeError(f"COLMAP chỉ đăng ký được {len(images)} ảnh (< 2 ảnh).")

    all_xyz = np.array(list(pts3d.values()), dtype=np.float64) if pts3d else np.zeros((0, 3))

    # Normalize COLMAP arbitrary world scale so median camera-to-object distance ~ 650 (matching DTU CasMVSNet training scale!)
    med_depths = []
    for im in images:
        if len(all_xyz) > 0:
            z_all = (im["R"][2:3, :] @ all_xyz.T + im["t"][2]).reshape(-1)
            z_pos = z_all[z_all > 1e-4]
            if len(z_pos) > 5:
                med_depths.append(float(np.median(z_pos)))
    scene_scale = (650.0 / float(np.median(med_depths))) if med_depths else 100.0
    scene_scale *= scale_to_mm

    out_img_dir = out_scan_dir / "images"
    out_cam_dir = out_scan_dir / "cams"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_cam_dir.mkdir(parents=True, exist_ok=True)

    valid_records = []
    for im in images:
        src_img = images_dir / im["name"]
        if not src_img.exists():
            continue
        out_idx = len(valid_records)
        # Save as standard JPEG with contiguous 8-digit indices matching pair.txt!
        dst_img = out_img_dir / f"{out_idx:08d}.jpg"
        try:
            with Image.open(src_img) as pil_im:
                pil_rgb = pil_im.convert("RGB")
                w_act, h_act = pil_rgb.size
                pil_rgb.save(dst_img, quality=95)
        except Exception:
            dst_img.unlink(missing_ok=True)
            continue

        cam = cams[im["cam_id"]]
        R = im["R"]
        t = im["t"] * scene_scale
        ext = np.eye(4, dtype=np.float64)
        ext[:3, :3] = R
        ext[:3, 3] = t

        # Compute per-camera depth range from visible 3D points (or all points as fallback)
        obs_xyz = np.array([pts3d[pid] for pid in im["point3d_ids"] if pid in pts3d], dtype=np.float64)
        if len(obs_xyz) < 10:
            obs_xyz = all_xyz
        if len(obs_xyz) > 0:
            z_vals = (R[2:3, :] @ (obs_xyz * scene_scale).T + t[2]).reshape(-1)
            z_vals = z_vals[z_vals > 10.0]
        else:
            z_vals = np.array([425.0, 900.0], dtype=np.float64)

        if len(z_vals) >= 5:
            d_min = max(50.0, float(np.percentile(z_vals, 2)) * 0.78)
            d_max = max(d_min + 120.0, float(np.percentile(z_vals, 98)) * 1.25)
        else:
            d_min, d_max = 425.0, 935.0
        d_interval = (d_max - d_min) / (max_d * 1.06)

        K = cam["K"].copy()
        if w_act != cam["width"] or h_act != cam["height"]:
            K[0, :] *= w_act / max(cam["width"], 1)
            K[1, :] *= h_act / max(cam["height"], 1)

        cam_txt = [
            "extrinsic",
            *[f"{ext[r,0]:.8f} {ext[r,1]:.8f} {ext[r,2]:.8f} {ext[r,3]:.8f}" for r in range(4)],
            "",
            "intrinsic",
            *[f"{K[r,0]:.8f} {K[r,1]:.8f} {K[r,2]:.8f}" for r in range(3)],
            "",
            f"{d_min:.6f} {d_interval:.6f} {max_d} {d_max:.6f}",
        ]
        (out_cam_dir / f"{out_idx:08d}_cam.txt").write_text("\n".join(cam_txt) + "\n", encoding="utf-8")
        valid_records.append({
            "idx": out_idx,
            "orig_name": im["name"],
            "d_min": round(d_min, 2),
            "d_max": round(d_max, 2),
            "n_sparse_pts": len(im["point3d_ids"]),
            "center": (-R.T @ t).tolist(),
        })

    if len(valid_records) < 2:
        raise RuntimeError("Không đủ 2 ảnh có pose hợp lệ sau chuyển đổi COLMAP.")

    # Write pair.txt ranked by camera proximity
    n = len(valid_records)
    centers = np.array([r["center"] for r in valid_records])
    pair_lines = [str(n)]
    for i in range(n):
        dists = np.linalg.norm(centers - centers[i], axis=1)
        nbrs = [j for j in np.argsort(dists) if j != i][: min(10, n - 1)]
        pair_lines.append(str(i))
        tokens = [str(len(nbrs))]
        for j in nbrs:
            score = round(1000.0 / (1.0 + float(dists[j]) / 100.0), 2)
            tokens.extend([str(j), str(score)])
        pair_lines.append(" ".join(tokens))
    (out_scan_dir / "pair.txt").write_text("\n".join(pair_lines) + "\n", encoding="utf-8")

    meta = {
        "registered_images": n,
        "total_sparse_points3d": len(pts3d),
        "scene_scale_to_dtu_mm": round(scene_scale, 4),
        "records": valid_records,
    }
    (out_scan_dir / "colmap_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("COLMAP_TO_SCAN_OK:", json.dumps({k: v for k, v in meta.items() if k != "records"}, ensure_ascii=False))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Convert COLMAP TXT sparse model to CV-11 DTU-format scan")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--sparse-txt-dir", type=Path, required=True)
    p.add_argument("--out-scan-dir", type=Path, required=True)
    p.add_argument("--max-d", type=int, default=192)
    args = p.parse_args()
    convert_colmap_txt_to_scan(args.images_dir, args.sparse_txt_dir, args.out_scan_dir, max_d=args.max_d)


if __name__ == "__main__":
    main()
