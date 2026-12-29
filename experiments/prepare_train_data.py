"""
Step 1 of CV-11 ML Training Pipeline:
Create strict Train / Test split on local DTU scenes (ZERO data leakage!) and
generate dense multi-view depth supervision (512x384) for training + dense 49-view
reference 3D point clouds for quantitative Accuracy/Completeness/Chamfer evaluation.

Train scenes (8): scan4, scan10, scan11, scan12, scan13, scan15, scan23, scan29
Test  scenes (3): scan9, scan24, scan114  (strictly held out — NEVER seen in train!)
"""

from __future__ import annotations

import gc
import json
import os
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
if str(CAS_REPO) not in sys.path:
    sys.path.insert(0, str(CAS_REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.cas_mvsnet import CascadeMVSNet  # noqa: E402
from backend.mvs_infer_sparse import read_cam_file, scale_input  # noqa: E402

TRAIN_SCENES = ["scan4", "scan10", "scan11", "scan12", "scan13", "scan15", "scan23", "scan29"]
TEST_SCENES = ["scan9", "scan24", "scan114"]

DTU_DIR = ROOT / "data_dtu" / "dtu_test"
SUP_DIR = ROOT / "data_dtu" / "ml_supervision"
REF_DIR = ROOT / "data_dtu" / "eval_ref_49v"
CKPT = ROOT / "checkpoints" / "casmvsnet_dtu.ckpt"


def read_pair_txt(pair_path: Path) -> list[tuple[int, list[int]]]:
    lines = [ln.strip() for ln in pair_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = int(lines[0])
    out = []
    for i in range(n):
        ref = int(lines[1 + 2 * i])
        parts = lines[2 + 2 * i].split()
        k = int(parts[0])
        srcs = [int(parts[1 + 2 * j]) for j in range(k)]
        out.append((ref, srcs))
    return out


def reproject_mask(d_ref, K_ref, ext_ref, d_src, K_src, ext_src, pix_th=1.2, rel_d_th=0.01):
    h, w = d_ref.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = xs.reshape(-1), ys.reshape(-1)
    K_ri, K_si = np.linalg.inv(K_ref), np.linalg.inv(K_src)
    r2s = ext_src @ np.linalg.inv(ext_ref)
    s2r = np.linalg.inv(r2s)

    xyz_r = (K_ri @ np.vstack([fx, fy, np.ones_like(fx)])) * d_ref.reshape(-1)
    xyz_s = r2s[:3, :3] @ xyz_r + r2s[:3, 3:4]
    uv_s = (K_src @ xyz_s)[:2] / np.maximum(xyz_s[2], 1e-6)
    us = uv_s[0].reshape(h, w).astype(np.float32)
    vs = uv_s[1].reshape(h, w).astype(np.float32)
    sampled = cv2.remap(d_src, us, vs, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    xyz_s2 = (K_si @ np.vstack([uv_s[0], uv_s[1], np.ones_like(fx)])) * sampled.reshape(-1)
    xyz_rep = s2r[:3, :3] @ xyz_s2 + s2r[:3, 3:4]
    d_rep = xyz_rep[2].reshape(h, w)
    uv_rep = (K_ref @ xyz_rep)[:2] / np.maximum(xyz_rep[2], 1e-6)
    pix_err = np.sqrt((uv_rep[0].reshape(h, w) - xs) ** 2 + (uv_rep[1].reshape(h, w) - ys) ** 2)
    rel_err = np.abs(d_rep - d_ref) / np.maximum(d_ref, 1e-6)
    m = (sampled > 0) & (pix_err < pix_th) & (rel_err < rel_d_th)
    return m, d_rep


def generate_scene_teacher(model, device, scan: str, target_w: int, target_h: int, save_ref_ply: bool = False):
    scan_dir = DTU_DIR / scan
    pairs = read_pair_txt(scan_dir / "pair.txt")
    pair_map = dict(pairs)

    out_scan = SUP_DIR / scan
    out_scan.mkdir(parents=True, exist_ok=True)

    # Preload all 49 resized RGBs & cameras
    loaded = {}
    for ref_id, _ in pairs:
        im = np.array(Image.open(scan_dir / "images" / f"{ref_id:08d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        K, ext, dmin, dint = read_cam_file(scan_dir / "cams" / f"{ref_id:08d}_cam.txt", ndepths=192, interval_scale=1.06)
        im_s, K_s = scale_input(im, K, max_w=target_w, max_h=target_h, base=32)
        loaded[ref_id] = (im_s, K_s, ext, dmin, dint)

    depths, probs = {}, {}
    with torch.no_grad():
        for ref_id, srcs in pairs:
            vids = [ref_id] + srcs[:4]
            imgs_l, pm1_l = [], []
            dvals = None
            for i, vid in enumerate(vids):
                im_s, K_s, ext, dmin, dint = loaded[vid]
                imgs_l.append(im_s)
                pm = np.zeros((2, 4, 4), dtype=np.float32)
                pm[0, :4, :4] = ext
                Kq = K_s.copy()
                Kq[:2, :] /= 4.0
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

    # Multi-view geometric consistency fusion across top-6 dense neighbors
    all_pts, all_cols = [], []
    saved_cnt = 0
    for ref_id, srcs in pairs:
        im_s, K_s, ext, dmin, dint = loaded[ref_id]
        d_ref, p_ref = depths[ref_id], probs[ref_id]
        geo_sum = np.zeros_like(d_ref, dtype=np.int32)
        d_acc = d_ref.copy()
        for sv in srcs[:6]:
            if sv not in depths:
                continue
            _, K_sv, ext_sv, _, _ = loaded[sv]
            gm, d_rep = reproject_mask(d_ref, K_s, ext, depths[sv], K_sv, ext_sv, pix_th=1.2, rel_d_th=0.01)
            geo_sum += gm.astype(np.int32)
            d_acc = np.where(gm, d_acc + d_rep, d_acc)

        d_fused = (d_acc / (geo_sum + 1.0)).astype(np.float32)
        max_rgb = np.max(im_s, axis=2)
        valid = (p_ref >= 0.60) & (geo_sum >= 2) & (max_rgb >= 0.06)

        # Save supervised depth GT + mask for every view (float16 depth saves disk space!)
        np.savez_compressed(
            out_scan / f"gt_{ref_id:08d}.npz",
            depth=np.where(valid, d_fused, 0.0).astype(np.float16),
            mask=valid.astype(np.uint8),
            K=K_s.astype(np.float32),
            ext=ext.astype(np.float32),
            dmin=np.float32(dmin),
            dint=np.float32(dint),
        )
        saved_cnt += 1

        if save_ref_ply:
            h, w = d_fused.shape
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            x, y, dd = xs[valid], ys[valid], d_fused[valid]
            # Subsample 1/2 pixels to keep dense 49-view reference PLY crisp (~1.5M points, ~30 MB)
            if len(x) > 0:
                xyz_c = (np.linalg.inv(K_s) @ np.vstack([x[::2], y[::2], np.ones_like(x[::2])])) * dd[::2]
                ext_i = np.linalg.inv(ext)
                xyz_w = (ext_i[:3, :3] @ xyz_c + ext_i[:3, 3:4]).T
                cols = np.clip(im_s[valid][::2] * 255.0, 0, 255).astype(np.uint8)
                all_pts.append(xyz_w.astype(np.float32))
                all_cols.append(cols)

    if save_ref_ply and all_pts:
        REF_DIR.mkdir(parents=True, exist_ok=True)
        pts = np.concatenate(all_pts, axis=0)
        cols = np.concatenate(all_cols, axis=0)
        v_arr = np.empty(
            len(pts),
            dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
        )
        v_arr["x"], v_arr["y"], v_arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        v_arr["red"], v_arr["green"], v_arr["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
        ref_ply = REF_DIR / f"{scan}_ref49v.ply"
        PlyData([PlyElement.describe(v_arr, "vertex")]).write(str(ref_ply))
        print(f"  -> Saved dense 49v reference PLY: {ref_ply.name} ({len(pts):,} pts)")

    return saved_cnt


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CascadeMVSNet(
        refine=False, ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 2.0, 1.0],
        share_cr=False, cr_base_chs=[8, 8, 8], grad_method="detach",
    )
    sd = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"], strict=True)
    model.to(device).eval()

    SUP_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Preparing Teacher Depth Supervision (512x384) for {len(TRAIN_SCENES)} TRAIN scenes ===")
    for s in TRAIN_SCENES:
        ts = time.time()
        n = generate_scene_teacher(model, device, s, target_w=512, target_h=384, save_ref_ply=False)
        print(f"[TRAIN] {s}: {n} GT depth maps saved ({time.time()-ts:.1f}s)")

    print(f"\n=== Preparing Held-Out TEST Evaluation References (640x480) for {len(TEST_SCENES)} TEST scenes ===")
    for s in TEST_SCENES:
        ts = time.time()
        n = generate_scene_teacher(model, device, s, target_w=640, target_h=480, save_ref_ply=True)
        print(f"[TEST ] {s}: {n} GT depth maps + 49v reference PLY saved ({time.time()-ts:.1f}s)")

    split_meta = {
        "train_scenes": TRAIN_SCENES,
        "test_scenes": TEST_SCENES,
        "train_res": "512x384",
        "test_ref_res": "640x480",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (SUP_DIR / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    torch.cuda.empty_cache()
    gc.collect()
    print(f"\nPREPARE_SUPERVISION_OK in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
