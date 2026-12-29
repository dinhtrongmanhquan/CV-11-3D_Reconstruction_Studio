"""
Step 1: Build Real 3D Machine Learning Dataset from all 22 local DTU scans.

For every scan (22 total):
  1. Runs dense 49-view CasMVSNet (512x384, ~3-5s/scan on RTX 3050 4GB) +
     strict multi-view geometric fusion -> produces the COMPLETE 49-view 3D
     point cloud (`complete_ply/{scan}_49v.ply`) and upright normalized 96^3
     voxel volume (`voxels/{scan}_gt.npz`: occupancy [1,96,96,96] + RGB [3,96,96,96]).
  2. Runs sparse-view fusion using ONLY K = 2, 3, 5 images (optimal, uniform,
     and random subsets = 6 distinct realistic incomplete sparse 3D scans per scene ->
     132 real (partial_3d -> complete_3d) 3D completion training/eval pairs!).
  3. Saves Teacher Depth Supervision maps (`depth_gt/{scan}/gt_XXXXXXXX.npz`)
     for the 8 MVS training scans + 3 held-out test scans (`scan9, scan24, scan114`)
     so CasMVSNet fine-tuning and MVSNet training have zero data leakage.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parent.parent
CAS_REPO = Path.home() / "cv11_repos/cascade-stereo/CasMVSNet"
for p in (str(CAS_REPO), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.cas_mvsnet import CascadeMVSNet  # noqa: E402
from backend.mvs_infer_sparse import (  # noqa: E402
    get_camera_geometry,
    read_cam_file,
    scale_input,
    select_sparse_views,
)

DTU_DIR = ROOT / "data_dtu" / "dtu_test"
ML_DIR = ROOT / "data_dtu" / "ml_dataset"
COMPLETE_DIR = ML_DIR / "complete_ply"
VOXEL_DIR = ML_DIR / "voxels"
DEPTH_GT_DIR = ML_DIR / "depth_gt"
CKPT = ROOT / "checkpoints" / "casmvsnet_dtu.ckpt"

TEST_SCENES = ["scan9", "scan24", "scan114"]
MVS_TRAIN_SCENES = ["scan4", "scan10", "scan11", "scan12", "scan13", "scan15", "scan23", "scan29"]
GRID_RES = 96


def compute_upright_rotation(exts: list[np.ndarray]) -> np.ndarray:
    ups = [-e[:3, :3][1, :] for e in exts]
    fwds = [e[:3, :3][2, :] for e in exts]
    mu = np.mean(ups, axis=0); mu /= max(float(np.linalg.norm(mu)), 1e-8)
    z = -np.mean(fwds, axis=0); z /= max(float(np.linalg.norm(z)), 1e-8)
    y = mu - np.dot(mu, z) * z; y /= max(float(np.linalg.norm(y)), 1e-8)
    x = np.cross(y, z); x /= max(float(np.linalg.norm(x)), 1e-8)
    return np.vstack([x, y, z]).astype(np.float32)


def reproject_mask(d_ref, K_ref, ext_ref, d_src, K_src, ext_src, pix_th=1.3, rel_d_th=0.012):
    h, w = d_ref.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = xs.reshape(-1), ys.reshape(-1)
    K_ri, K_si = np.linalg.inv(K_ref), np.linalg.inv(K_src)
    r2s = ext_src @ np.linalg.inv(ext_ref)
    s2r = np.linalg.inv(r2s)

    xyz_r = (K_ri @ np.vstack([fx, fy, np.ones_like(fx)])) * d_ref.reshape(-1)
    xyz_s = r2s[:3, :3] @ xyz_r + r2s[:3, 3:4]
    uv_s = (K_src @ xyz_s)[:2] / np.maximum(xyz_s[2], 1e-6)
    sampled = cv2.remap(
        d_src,
        uv_s[0].reshape(h, w).astype(np.float32),
        uv_s[1].reshape(h, w).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    xyz_s2 = (K_si @ np.vstack([uv_s[0], uv_s[1], np.ones_like(fx)])) * sampled.reshape(-1)
    xyz_rep = s2r[:3, :3] @ xyz_s2 + s2r[:3, 3:4]
    d_rep = xyz_rep[2].reshape(h, w)
    uv_rep = (K_ref @ xyz_rep)[:2] / np.maximum(xyz_rep[2], 1e-6)
    pix_err = np.sqrt((uv_rep[0].reshape(h, w) - xs) ** 2 + (uv_rep[1].reshape(h, w) - ys) ** 2)
    rel_err = np.abs(d_rep - d_ref) / np.maximum(d_ref, 1e-6)
    m = (sampled > 0) & (pix_err < pix_th) & (rel_err < rel_d_th)
    return m, d_rep


def voxelize_points(pts_u: np.ndarray, cols: np.ndarray, center: np.ndarray, scale: float, res: int = GRID_RES):
    """Map upright points into [0, res-1]^3 voxel grid returning (occ[1,R,R,R], rgb[3,R,R,R])."""
    norm = (pts_u - center[None, :]) / scale  # roughly in [-0.9, 0.9]
    coords = ((norm * 0.45 + 0.5) * (res - 1)).round().astype(np.int32)
    in_b = np.all((coords >= 0) & (coords < res), axis=1)
    coords = coords[in_b]
    cols_b = cols[in_b]

    occ = np.zeros((res, res, res), dtype=np.float32)
    rgb_sum = np.zeros((3, res, res, res), dtype=np.float32)
    cnt = np.zeros((res, res, res), dtype=np.float32)

    if len(coords) > 0:
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        np.add.at(cnt, (x, y, z), 1.0)
        for ch in range(3):
            np.add.at(rgb_sum[ch], (x, y, z), cols_b[:, ch])
        occ = (cnt > 0).astype(np.float32)
        mask = cnt > 0
        for ch in range(3):
            rgb_sum[ch][mask] /= cnt[mask]

    return occ[None, ...], rgb_sum


def backproject_subset(
    cam_ids: list[int],
    loaded: dict,
    depths: dict,
    probs: dict,
    unit_dirs: dict,
    conf_th: float,
    min_geo: int,
    max_nbrs: int = 6,
    stride: int = 1,
):
    pts_l, cols_l = [], []
    for cid in cam_ids:
        im_s, K_s, ext, dmin, dint = loaded[cid]
        d_ref, p_ref = depths[cid], probs[cid]
        nbrs = sorted(
            [v for v in cam_ids if v != cid],
            key=lambda v: float(np.arccos(np.clip(float(unit_dirs[cid] @ unit_dirs[v]), -1.0, 1.0))),
        )[:max_nbrs]
        geo_sum = np.zeros_like(d_ref, dtype=np.int32)
        d_acc = d_ref.copy()
        for sv in nbrs:
            _, K_sv, ext_sv, _, _ = loaded[sv]
            gm, d_rep = reproject_mask(d_ref, K_s, ext, depths[sv], K_sv, ext_sv)
            geo_sum += gm.astype(np.int32)
            d_acc = np.where(gm, d_acc + d_rep, d_acc)
        d_fused = (d_acc / (geo_sum + 1.0)).astype(np.float32)
        max_rgb = np.max(im_s, axis=2)
        valid = (p_ref >= conf_th) & (geo_sum >= min_geo) & (max_rgb >= 0.065)
        if valid.mean() < 0.03:
            valid = (p_ref >= 0.45) & (max_rgb >= 0.065)

        h, w = d_fused.shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        x, y, dd = xs[valid][::stride], ys[valid][::stride], d_fused[valid][::stride]
        if len(x) == 0:
            continue
        xyz_c = (np.linalg.inv(K_s) @ np.vstack([x, y, np.ones_like(x)])) * dd
        ext_i = np.linalg.inv(ext)
        xyz_w = (ext_i[:3, :3] @ xyz_c + ext_i[:3, 3:4]).T
        cols = im_s[valid][::stride]
        pts_l.append(xyz_w.astype(np.float32))
        cols_l.append(cols.astype(np.float32))
    if not pts_l:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    return np.concatenate(pts_l, axis=0), np.concatenate(cols_l, axis=0)


def run_cas_depth_for_subset(model, device, subset_ids: list[int], loaded: dict, unit_dirs: dict):
    depths, probs = {}, {}
    with torch.no_grad():
        for ref_id in subset_ids:
            srcs = sorted(
                [v for v in subset_ids if v != ref_id],
                key=lambda v: float(np.arccos(np.clip(float(unit_dirs[ref_id] @ unit_dirs[v]), -1.0, 1.0))),
            )[:4]
            vids = [ref_id] + srcs
            imgs_l, pm1_l = [], []
            dvals = None
            for i, vid in enumerate(vids):
                im_s, K_s, ext, dmin, dint = loaded[vid]
                imgs_l.append(im_s)
                pm = np.zeros((2, 4, 4), dtype=np.float32)
                pm[0, :4, :4] = ext
                Kq = K_s.copy(); Kq[:2, :] /= 4.0
                pm[1, :3, :3] = Kq
                pm1_l.append(pm)
                if i == 0:
                    dvals = np.arange(dmin, dint * (192 - 0.5) + dmin, dint, dtype=np.float32)

            imgs_t = torch.from_numpy(np.stack(imgs_l).transpose(0, 3, 1, 2)[None]).to(device)
            pm1 = np.stack(pm1_l)[None]
            pm2 = pm1.copy(); pm2[:, :, 1, :2, :] *= 2.0
            pm3 = pm1.copy(); pm3[:, :, 1, :2, :] *= 4.0
            proj_t = {k: torch.from_numpy(v).to(device) for k, v in [("stage1", pm1), ("stage2", pm2), ("stage3", pm3)]}
            dvals_t = torch.from_numpy(dvals[None]).to(device)

            out = model(imgs_t, proj_t, dvals_t)
            depths[ref_id] = out["depth"][0].cpu().numpy().astype(np.float32)
            probs[ref_id] = out["photometric_confidence"][0].cpu().numpy().astype(np.float32)
            del imgs_t, proj_t, dvals_t, out
    return depths, probs


def process_scan(model, device, scan: str, save_depth_gt: bool):
    scan_dir = DTU_DIR / scan
    all_ids = sorted(
        int(p.stem)
        for p in (scan_dir / "images").iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.stem.isdigit()
    )
    _, _, _, _, unit_dirs = get_camera_geometry(scan_dir, all_ids)

    loaded = {}
    for cid in all_ids:
        im = np.array(Image.open(scan_dir / "images" / f"{cid:08d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        K, ext, dmin, dint = read_cam_file(scan_dir / "cams" / f"{cid:08d}_cam.txt", ndepths=192, interval_scale=1.06)
        im_s, K_s = scale_input(im, K, max_w=512, max_h=384, base=32)
        loaded[cid] = (im_s, K_s, ext, dmin, dint)

    # 1. Dense 49-view Teacher depth maps -> Complete 3D GT
    depths_49, probs_49 = run_cas_depth_for_subset(model, device, all_ids, loaded, unit_dirs)
    pts_49, cols_49 = backproject_subset(
        all_ids, loaded, depths_49, probs_49, unit_dirs, conf_th=0.58, min_geo=2, max_nbrs=6, stride=2
    )

    R_up = compute_upright_rotation([loaded[c][2] for c in all_ids])
    pts_49_u = pts_49 @ R_up.T

    # Trim bright white horizontal studio tabletop skirt at bottom 15% of Y so GT volume focuses on the 3D object
    y_lo, y_hi = np.percentile(pts_49_u[:, 1], [1, 99])
    bright_floor = (pts_49_u[:, 1] < y_lo + 0.14 * (y_hi - y_lo)) & (np.min(cols_49, axis=1) > 0.82)
    if np.sum(~bright_floor) > 20000:
        pts_49 = pts_49[~bright_floor]
        pts_49_u = pts_49_u[~bright_floor]
        cols_49 = cols_49[~bright_floor]

    # Save complete 49-view reference PLY (used for quantitative Accuracy/Completeness/Chamfer eval!)
    v_arr = np.empty(
        len(pts_49),
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    v_arr["x"], v_arr["y"], v_arr["z"] = pts_49[:, 0], pts_49[:, 1], pts_49[:, 2]
    c_u8 = np.clip(cols_49 * 255.0, 0, 255).astype(np.uint8)
    v_arr["red"], v_arr["green"], v_arr["blue"] = c_u8[:, 0], c_u8[:, 1], c_u8[:, 2]
    PlyData([PlyElement.describe(v_arr, "vertex")]).write(str(COMPLETE_DIR / f"{scan}_49v.ply"))

    # Normalization frame for 96^3 voxel volume (robust 2..98 percentile bounds)
    lo = np.percentile(pts_49_u, 2, axis=0)
    hi = np.percentile(pts_49_u, 98, axis=0)
    center = ((lo + hi) / 2.0).astype(np.float32)
    scale = float(max(np.max(hi - lo) * 0.55, 1.0))

    gt_occ, gt_rgb = voxelize_points(pts_49_u, cols_49, center, scale, res=GRID_RES)
    np.savez_compressed(
        VOXEL_DIR / f"{scan}_gt.npz",
        occ=gt_occ.astype(np.uint8),
        rgb=(gt_rgb * 255.0).astype(np.uint8),
        center=center,
        scale=np.float32(scale),
        R_up=R_up,
    )

    # Save teacher depth maps for MVSNet/CasMVSNet fine-tuning on selected scenes
    if save_depth_gt:
        s_dir = DEPTH_GT_DIR / scan
        s_dir.mkdir(parents=True, exist_ok=True)
        for cid in all_ids:
            im_s, K_s, ext, dmin, dint = loaded[cid]
            d_ref, p_ref = depths_49[cid], probs_49[cid]
            nbrs = sorted(
                [v for v in all_ids if v != cid],
                key=lambda v: float(np.arccos(np.clip(float(unit_dirs[cid] @ unit_dirs[v]), -1.0, 1.0))),
            )[:6]
            geo_sum = np.zeros_like(d_ref, dtype=np.int32)
            d_acc = d_ref.copy()
            for sv in nbrs:
                _, K_sv, ext_sv, _, _ = loaded[sv]
                gm, d_rep = reproject_mask(d_ref, K_s, ext, depths_49[sv], K_sv, ext_sv)
                geo_sum += gm.astype(np.int32)
                d_acc = np.where(gm, d_acc + d_rep, d_acc)
            d_fused = (d_acc / (geo_sum + 1.0)).astype(np.float32)
            valid = (p_ref >= 0.58) & (geo_sum >= 2) & (np.max(im_s, axis=2) >= 0.065)
            np.savez_compressed(
                s_dir / f"gt_{cid:08d}.npz",
                depth=np.where(valid, d_fused, 0.0).astype(np.float16),
                mask=valid.astype(np.uint8),
                K=K_s.astype(np.float32),
                ext=ext.astype(np.float32),
                dmin=np.float32(dmin),
                dint=np.float32(dint),
            )

    # 2. Generate 6 realistic sparse partial 3D voxel inputs per scan (2v, 3v, 5v x optimal & random seeds)
    partial_specs = [
        ("2v_opt", 2, "optimal", 42),
        ("3v_opt", 3, "optimal", 42),
        ("5v_opt", 5, "optimal", 42),
        ("2v_rnd1", 2, "random", 11),
        ("3v_rnd1", 3, "random", 22),
        ("3v_rnd2", 3, "random", 33),
    ]
    for tag, nv, mode, seed in partial_specs:
        sub_ids = select_sparse_views(scan_dir, num_views=nv, mode=mode, seed=seed)
        d_sub, p_sub = run_cas_depth_for_subset(model, device, sub_ids, loaded, unit_dirs)
        pts_p, cols_p = backproject_subset(
            sub_ids, loaded, d_sub, p_sub, unit_dirs,
            conf_th=0.25 if nv <= 2 else 0.32, min_geo=1, max_nbrs=nv - 1, stride=1,
        )
        pts_p_u = pts_p @ R_up.T if len(pts_p) > 0 else np.empty((0, 3), dtype=np.float32)
        p_occ, p_rgb = voxelize_points(pts_p_u, cols_p, center, scale, res=GRID_RES)
        np.savez_compressed(
            VOXEL_DIR / f"{scan}_partial_{tag}.npz",
            occ=p_occ.astype(np.uint8),
            rgb=(p_rgb * 255.0).astype(np.uint8),
            cam_ids=np.array(sub_ids, dtype=np.int32),
        )

    return int(len(pts_49)), int(gt_occ.sum())


def main() -> None:
    t0 = time.time()
    for d in (COMPLETE_DIR, VOXEL_DIR, DEPTH_GT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    all_scans = sorted(
        (p.name for p in DTU_DIR.iterdir() if p.is_dir() and p.name.startswith("scan")),
        key=lambda s: int(s.replace("scan", "")),
    )
    academic_train_scans = [s for s in all_scans if s not in TEST_SCENES]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CascadeMVSNet(
        refine=False, ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 2.0, 1.0],
        share_cr=False, cr_base_chs=[8, 8, 8], grad_method="detach",
    )
    sd = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"], strict=True)
    model.to(device).eval()

    print(f"Building ML 3D dataset across ALL {len(all_scans)} DTU scans (grid={GRID_RES}^3)...")
    stats = {}
    for idx, s in enumerate(all_scans, 1):
        ts = time.time()
        need_depth_gt = (s in MVS_TRAIN_SCENES) or (s in TEST_SCENES)
        n_pts, n_vox = process_scan(model, device, s, save_depth_gt=need_depth_gt)
        stats[s] = {"gt_points_49v": n_pts, "gt_voxels_96": n_vox, "depth_gt_saved": need_depth_gt}
        print(f"[{idx:02d}/{len(all_scans)}] {s:7s}: {n_pts:7,} pts | {n_vox:6,} GT voxels | depth_gt={need_depth_gt} ({time.time()-ts:.1f}s)", flush=True)

    meta = {
        "all_scans": all_scans,
        "academic_train_scans": academic_train_scans,
        "academic_test_scans": TEST_SCENES,
        "mvs_train_scans": MVS_TRAIN_SCENES,
        "grid_res": GRID_RES,
        "partials_per_scan": 6,
        "total_3d_pairs": len(all_scans) * 6,
        "elapsed_sec": round(time.time() - t0, 1),
        "scans": stats,
    }
    (ML_DIR / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    torch.cuda.empty_cache()
    gc.collect()
    print(f"\nBUILD_ML_DATASET_OK: {len(all_scans)} scans, {len(all_scans)*6} partial->complete 3D pairs in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
