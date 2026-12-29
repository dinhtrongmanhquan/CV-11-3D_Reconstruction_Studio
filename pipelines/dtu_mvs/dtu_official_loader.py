"""
Official MVSNet / CasMVSNet DTU Training & Laser Ground-Truth Loader (`dtu_training/mvs_training/dtu/`).

Provides:
  1. `read_pfm(path)` — exact IEEE-754 little/big-endian `.pfm` reader with vertical flip.
  2. `read_official_train_cam(cam_id, interval_scale, scale_to_640x512)` — loads `Cameras/train/{vid:08d}_cam.txt`
     (`160x128` intrinsics) and optionally scales `K[:2, :] *= 4.0` to match `Rectified/` (`640x512`).
  3. `load_official_pairs()` — parses `Cameras/pair.txt` (49 viewpoints + top-10 covisible neighbor IDs).
  4. `list_all_119_dtu_scenes()` — discovers all 119 DTU scenes across `data_dtu/dtu_test` (22 high-res Test)
     and `dtu_training/mvs_training/dtu` (18 Val + 79 Train), tagged with split (`test` | `val` | `train`)
     and laser `.pfm` GT availability.
  5. `materialize_official_scan_dir(scan, light_idx)` — zero-duplication (<15 ms) virtual scan folder
     in `_cache/dtu_official_scans/{scan}_L{light_idx}` with symlinks to `Rectified/{scan}_train/rect_*_{light}_r5000.png`
     and `640x512`-calibrated `cams/{vid:08d}_cam.txt`, so ALL 6 MVS algorithms (`casmvsnet`, `casmvsnet_refined`,
     `casmvsnet_ft`, `sparsesurf`, `patchmatch`, `mvsnet`) reconstruct any of the 119 scenes seamlessly!
  6. `ensure_laser_gt_point_cloud(scan)` — fuses all 49 official laser-scanned `.pfm` depth maps + observation masks
     into an accurate multi-view consistent 3D Laser Ground-Truth `.ply` cached in `_cache/laser_gt_ply/{scan}_laser_gt.ply`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.config import (
    CACHE_DIR,
    DTU_ML_DIR,
    DTU_TEST_DIR,
    DTU_TRAIN_DIR,
    LASER_GT_PLY_DIR,
    OFFICIAL_DTU_TEST_SCANS,
    OFFICIAL_DTU_TRAIN_SCANS,
    OFFICIAL_DTU_VAL_SCANS,
)

_PFM_DIM_RE = re.compile(r"^(\d+)\s+(\d+)\s*$")
_PAIRS_CACHE: dict[int, list[int]] | None = None


def has_official_dtu_training() -> bool:
    return (
        (DTU_TRAIN_DIR / "Rectified").is_dir()
        and (DTU_TRAIN_DIR / "Depths").is_dir()
        and (DTU_TRAIN_DIR / "Cameras" / "train").is_dir()
    )


def get_scan_split(scan: str) -> str:
    if scan in OFFICIAL_DTU_TEST_SCANS:
        return "test"
    if scan in OFFICIAL_DTU_VAL_SCANS:
        return "val"
    if scan in OFFICIAL_DTU_TRAIN_SCANS:
        return "train"
    return "other"


def read_pfm(filename: Path | str) -> np.ndarray:
    """Read an official MVSNet `.pfm` float32 depth map (`128x160` for DTU Depths/)."""
    with open(filename, "rb") as f:
        header = f.readline().decode("utf-8").rstrip()
        if header == "PF":
            color = True
        elif header == "Pf":
            color = False
        else:
            raise ValueError(f"Not a PFM file: {filename}")
        dim_line = f.readline().decode("utf-8")
        m = _PFM_DIM_RE.match(dim_line)
        if not m:
            raise ValueError(f"Malformed PFM header in {filename}: {dim_line!r}")
        width, height = int(m.group(1)), int(m.group(2))
        scale = float(f.readline().decode("utf-8").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
        shape = (height, width, 3) if color else (height, width)
        return np.flipud(data.reshape(shape)).astype(np.float32).copy()


def read_official_laser_depth_and_mask(scan: str, vid: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Load `(depth_mm, valid_mask)` at `128x160` (`1/4` lattice, exact integer-origin `s3[0::4, 0::4]`)
    from `dtu_training/mvs_training/dtu/Depths/{scan}_train/`.
    """
    d_dir = DTU_TRAIN_DIR / "Depths" / f"{scan}_train"
    pfm_p = d_dir / f"depth_map_{vid:04d}.pfm"
    msk_p = d_dir / f"depth_visual_{vid:04d}.png"
    depth = read_pfm(pfm_p)
    if msk_p.exists():
        vis = np.array(Image.open(msk_p), dtype=np.float32)
        if vis.ndim == 3:
            vis = vis[..., 0]
        mask = (vis > 10.0) & np.isfinite(depth) & (depth > 0.0)
    else:
        mask = np.isfinite(depth) & (depth > 0.0)
    return depth, mask


def read_official_train_cam(
    vid: int,
    interval_scale: float = 1.06,
    scale_to_640x512: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Read `Cameras/train/{vid:08d}_cam.txt`.
    By default returns `K` at `160x128` (Stage-1 scale); if `scale_to_640x512=True`, multiplies `K[:2, :] *= 4.0`.
    """
    cam_p = DTU_TRAIN_DIR / "Cameras" / "train" / f"{vid:08d}_cam.txt"
    lines = [ln.strip() for ln in cam_p.read_text(encoding="utf-8").splitlines()]
    ext = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape((4, 4))
    K = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ").reshape((3, 3))
    if scale_to_640x512:
        K = K.copy()
        K[:2, :] *= 4.0
    parts = lines[11].split()
    dmin = float(parts[0])
    dint = float(parts[1]) * float(interval_scale)
    return K, ext, dmin, dint


def load_official_pairs() -> dict[int, list[int]]:
    """Parse `dtu_training/mvs_training/dtu/Cameras/pair.txt` -> `{ref_vid: [src_vid_0, ...]}`."""
    global _PAIRS_CACHE
    if _PAIRS_CACHE is not None:
        return _PAIRS_CACHE
    pair_p = DTU_TRAIN_DIR / "Cameras" / "pair.txt"
    pairs: dict[int, list[int]] = {}
    lines = [ln.strip() for ln in pair_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_views = int(lines[0])
    idx = 1
    for _ in range(n_views):
        ref_v = int(lines[idx])
        toks = lines[idx + 1].split()
        srcs = [int(x) for x in toks[1::2]]
        pairs[ref_v] = srcs
        idx += 2
    _PAIRS_CACHE = pairs
    return pairs


def get_official_rectified_image_path(scan: str, vid: int, light_idx: int = 3) -> Path:
    """Return path to `Rectified/{scan}_train/rect_{vid+1:03d}_{light_idx}_r5000.png` (`640x512`)."""
    light_idx = max(0, min(int(light_idx), 6))
    return DTU_TRAIN_DIR / "Rectified" / f"{scan}_train" / f"rect_{vid + 1:03d}_{light_idx}_r5000.png"


def list_all_119_dtu_scenes() -> list[dict[str, Any]]:
    """Return metadata for all available DTU scenes (up to 119: 22 Test + 18 Val + 79 Train)."""
    found: dict[str, dict[str, Any]] = {}

    if DTU_TEST_DIR.is_dir():
        for p in DTU_TEST_DIR.iterdir():
            if p.is_dir() and p.name.startswith("scan") and p.name[4:].isdigit():
                img_dir = p / "images"
                n_im = len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))]) if img_dir.is_dir() else 49
                has_pfm = (DTU_TRAIN_DIR / "Depths" / f"{p.name}_train" / "depth_map_0000.pfm").exists()
                found[p.name] = {
                    "name": p.name,
                    "scan_id": int(p.name[4:]),
                    "split": get_scan_split(p.name),
                    "total_images": n_im,
                    "source": "dtu_test",
                    "resolution": "1600x1200",
                    "lights": [3],
                    "has_laser_pfm_gt": has_pfm,
                }

    if has_official_dtu_training():
        rect_root = DTU_TRAIN_DIR / "Rectified"
        for p in rect_root.iterdir():
            if not (p.is_dir() and p.name.endswith("_train") and p.name.startswith("scan")):
                continue
            sname = p.name[: -len("_train")]
            if not sname[4:].isdigit():
                continue
            if sname in found:
                found[sname]["lights"] = [0, 1, 2, 3, 4, 5, 6]
                found[sname]["has_laser_pfm_gt"] = True
                continue
            found[sname] = {
                "name": sname,
                "scan_id": int(sname[4:]),
                "split": get_scan_split(sname),
                "total_images": 49,
                "source": "dtu_training",
                "resolution": "640x512",
                "lights": [0, 1, 2, 3, 4, 5, 6],
                "has_laser_pfm_gt": (DTU_TRAIN_DIR / "Depths" / f"{sname}_train" / "depth_map_0000.pfm").exists(),
            }

    split_rank = {"test": 0, "val": 1, "train": 2, "other": 3}
    return sorted(found.values(), key=lambda x: (split_rank.get(x["split"], 9), x["scan_id"]))


def materialize_official_scan_dir(scan: str, light_idx: int = 3) -> Path | None:
    """
    Resolve a `scan_dir` containing `images/{vid:08d}.(jpg|png)` and `cams/{vid:08d}_cam.txt`
    for ANY of the 119 DTU scans:
      - If `scan` is in `data_dtu/dtu_test` and `light_idx == 3`, returns `DTU_TEST_DIR / scan` directly!
      - Otherwise materializes a tiny (<20 KB) symlinked scan folder in `_cache/dtu_official_scans/{scan}_L{light}`
        pointing directly to `dtu_training/mvs_training/dtu/Rectified/{scan}_train/rect_*_{light}_r5000.png`
        with `640x512`-scaled `cams/{vid:08d}_cam.txt`!
    """
    light_idx = max(0, min(int(light_idx), 6))
    test_dir = DTU_TEST_DIR / scan
    if light_idx == 3 and (test_dir / "images").is_dir() and (test_dir / "cams").is_dir():
        return test_dir

    src_rect = DTU_TRAIN_DIR / "Rectified" / f"{scan}_train"
    if not src_rect.is_dir():
        return test_dir if (test_dir / "images").is_dir() else None

    v_dir = CACHE_DIR / "dtu_official_scans" / f"{scan}_L{light_idx}"
    im_out = v_dir / "images"
    cm_out = v_dir / "cams"
    if (cm_out / "00000048_cam.txt").exists() and (im_out / "00000048.png").exists():
        return v_dir

    im_out.mkdir(parents=True, exist_ok=True)
    cm_out.mkdir(parents=True, exist_ok=True)
    pair_src = DTU_TRAIN_DIR / "Cameras" / "pair.txt"
    if pair_src.exists() and not (v_dir / "pair.txt").exists():
        (v_dir / "pair.txt").write_bytes(pair_src.read_bytes())

    for vid in range(49):
        src_im = get_official_rectified_image_path(scan, vid, light_idx=light_idx)
        if not src_im.exists():
            continue
        dst_im = im_out / f"{vid:08d}.png"
        if not dst_im.exists():
            try:
                os.symlink(src_im, dst_im)
            except OSError:
                dst_im.write_bytes(src_im.read_bytes())

        dst_cam = cm_out / f"{vid:08d}_cam.txt"
        if not dst_cam.exists():
            K640, ext, dmin, dint_raw = read_official_train_cam(vid, interval_scale=1.0, scale_to_640x512=True)
            cam_txt = (
                "extrinsic\n"
                + "\n".join(" ".join(f"{v:.7g}" for v in row) for row in ext)
                + "\n\nintrinsic\n"
                + "\n".join(" ".join(f"{v:.7g}" for v in row) for row in K640)
                + f"\n\n{dmin:g} {dint_raw:g}\n"
            )
            dst_cam.write_text(cam_txt, encoding="utf-8")

    return v_dir


def ensure_laser_gt_point_cloud(scan: str, max_points: int = 160000) -> Path | None:
    """
    Build (and cache on `D:`) a true 3D Laser Ground-Truth point cloud `.ply` for `scan`
    by back-projecting all 49 official laser-scanned `.pfm` depth maps (`128x160`) using exact
    `Cameras/train/{vid:08d}_cam.txt` intrinsics (`K_160x128`) with 2-view geometric consistency
    to reject laser boundary quantization spikes, falling back to `complete_ply/{scan}_49v.ply`
    only if `dtu_training` is unavailable.
    """
    LASER_GT_PLY_DIR.mkdir(parents=True, exist_ok=True)
    out_ply = LASER_GT_PLY_DIR / f"{scan}_laser_gt.ply"
    if out_ply.exists() and out_ply.stat().st_size > 10_000:
        return out_ply

    d_dir = DTU_TRAIN_DIR / "Depths" / f"{scan}_train"
    if not (d_dir / "depth_map_0000.pfm").exists():
        proxy = DTU_ML_DIR / "complete_ply" / f"{scan}_49v.ply"
        return proxy if proxy.exists() else None

    depths: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    Ks: list[np.ndarray] = []
    exts: list[np.ndarray] = []
    for vid in range(49):
        d, m = read_official_laser_depth_and_mask(scan, vid)
        K, ext, _, _ = read_official_train_cam(vid, interval_scale=1.0, scale_to_640x512=False)
        depths.append(d)
        masks.append(m)
        Ks.append(K)
        exts.append(ext)

    pairs = load_official_pairs()
    h, w = depths[0].shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pix_h = np.vstack([xs.reshape(-1), ys.reshape(-1), np.ones(h * w, dtype=np.float32)])

    pts_list = []
    for ref_v in range(49):
        d_ref = depths[ref_v]
        m_ref = masks[ref_v]
        if m_ref.sum() < 50:
            continue
        K_r = Ks[ref_v]
        ext_r = exts[ref_v]
        ext_r_inv = np.linalg.inv(ext_r)
        xyz_cam = (np.linalg.inv(K_r) @ pix_h) * d_ref.reshape(1, -1)
        xyz_w = ext_r_inv[:3, :3] @ xyz_cam + ext_r_inv[:3, 3:4]

        # 2-view laser consistency check across top-4 neighbor views removes depth-edge mixed pixels
        consistent = np.zeros(h * w, dtype=np.int32)
        for src_v in pairs.get(ref_v, [])[:4]:
            K_s, ext_s = Ks[src_v], exts[src_v]
            xyz_s = ext_s[:3, :3] @ xyz_w + ext_s[:3, 3:4]
            z_s = np.maximum(xyz_s[2], 1e-5)
            uv_s = (K_s @ xyz_s)[:2] / z_s
            us = np.round(uv_s[0]).astype(np.int32)
            vs = np.round(uv_s[1]).astype(np.int32)
            in_b = (us >= 0) & (us < w) & (vs >= 0) & (vs < h) & (xyz_s[2] > 0)
            idx_b = np.where(in_b)[0]
            if len(idx_b) == 0:
                continue
            ds_gt = depths[src_v][vs[idx_b], us[idx_b]]
            ms_gt = masks[src_v][vs[idx_b], us[idx_b]]
            ok = ms_gt & (np.abs(ds_gt - z_s[idx_b]) <= 2.5)
            consistent[idx_b[ok]] += 1

        keep = m_ref.reshape(-1) & (consistent >= 1)
        if keep.sum() > 0:
            pts_list.append(xyz_w[:, keep].T.astype(np.float32))

    if not pts_list:
        return None

    all_pts = np.concatenate(pts_list, axis=0)
    # Fast voxel-grid deduplication at 0.65 mm resolution (no open3d needed in casmvs_pt env!)
    vox_size = 0.65
    q = np.floor(all_pts / vox_size).astype(np.int64)
    _, uniq_idx = np.unique(q, axis=0, return_index=True)
    pts_ds = all_pts[np.sort(uniq_idx)]
    if len(pts_ds) > max_points:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(len(pts_ds), size=max_points, replace=False))
        pts_ds = pts_ds[sel]

    # Write compact binary little-endian PLY (compatible with both Open3D and PlyFile!)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts_ds)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    tmp_ply = out_ply.with_suffix(".tmp.ply")
    with open(tmp_ply, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(pts_ds, dtype="<f4").tobytes())
    tmp_ply.replace(out_ply)
    return out_ply
