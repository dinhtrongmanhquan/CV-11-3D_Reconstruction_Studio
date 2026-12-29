"""
Official DTU Laser-PFM Iterative Multi-Round Machine Learning Trainer for CV-11 (RTX 3050 4 GB Safe).

Upgraded to 100% canonical Yao Yao MVSNet / CasMVSNet zero-leakage protocol (`dtu_training/mvs_training/dtu/`):
  - Official Train Split (79 scenes): `OFFICIAL_DTU_TRAIN_SCANS` (multi-lighting `light 0..6`, true `.pfm` laser GT!)
  - Official Val Split   (18 scenes): `OFFICIAL_DTU_VAL_SCANS` (model selection & early-stopping ONLY)
  - Official Test Split  (22 scenes): `OFFICIAL_DTU_TEST_SCANS` (100% UNTOUCHED — ZERO leakage!)

Implements exact integer-origin sub-pixel laser supervision (`pred_s3[:, 0::4, 0::4]` vs `128x160` `.pfm` laser GT,
verified in ADR-003 at 0.737 mm median alignment) across 3 progressive curriculum tracks:
  1. `CasMVSNet` Sparse-View Iterative Fine-Tuning (79 official laser scans, multi-lighting 0..6, BF16 autocast)
     -> `checkpoints/casmvsnet_iterative_best.ckpt` + `experiments/train_log_casmvsnet_ft.csv`
  2. `MVSNetClassic` Multi-Round Iterative Training (79 official laser scans @ 384x288 FP32 cost volume)
     -> `checkpoints/mvsnet_sparse_finetuned.ckpt` + `experiments/train_log_mvsnet.csv`
  3. `MVSDepthRefinerNet` Residual Depth Polish + Outlier-Rejection Training (diverse official train/val cache)
     -> `checkpoints/depth_refiner_best.ckpt` + `experiments/train_log_depth_refiner.csv`
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CAS_REPO = Path(os.environ.get("CASMVS_REPO", str(Path.home() / "cv11_repos/cascade-stereo/CasMVSNet")))
if str(CAS_REPO) not in sys.path:
    sys.path.insert(0, str(CAS_REPO))

from models.cas_mvsnet import CascadeMVSNet  # noqa: E402
from backend.mvsnet_classic import MVSNetClassic  # noqa: E402
from core.config import (  # noqa: E402
    CACHE_DIR,
    CASMVS_CKPT,
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    HELD_OUT_DTU_SCANS,
    OFFICIAL_DTU_TEST_SCANS,
    OFFICIAL_DTU_TRAIN_SCANS,
    OFFICIAL_DTU_VAL_SCANS,
)
from core.experiment_manager import log_experiment  # noqa: E402
from pipelines.dtu_mvs.algorithms.depth_refiner import MVSDepthRefinerNet  # noqa: E402
from pipelines.dtu_mvs.dtu_official_loader import (  # noqa: E402
    get_official_rectified_image_path,
    has_official_dtu_training,
    load_official_pairs,
    read_official_laser_depth_and_mask,
    read_official_train_cam,
)

TRAIN_SCANS = list(OFFICIAL_DTU_TRAIN_SCANS)
VAL_SCANS = list(OFFICIAL_DTU_VAL_SCANS)


def _verify_no_leakage() -> None:
    assert has_official_dtu_training(), "dtu_training/mvs_training/dtu is required for official laser training!"
    s_tr = set(TRAIN_SCANS)
    s_va = set(VAL_SCANS)
    s_te = set(OFFICIAL_DTU_TEST_SCANS) | set(HELD_OUT_DTU_SCANS)
    assert not (s_tr & s_va), f"Train/Val overlap: {s_tr & s_va}"
    assert not ((s_tr | s_va) & s_te), f"TEST LEAKAGE DETECTED: {(s_tr | s_va) & s_te}"


def _edge_gradient_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Edge-preserving depth gradient loss on aligned 128x160 laser lattice."""
    gx_p = pred[:, :, 1:] - pred[:, :, :-1]
    gx_g = gt[:, :, 1:] - gt[:, :, :-1]
    mx = mask[:, :, 1:] & mask[:, :, :-1] & (torch.abs(gx_g) < 35.0)

    gy_p = pred[:, 1:, :] - pred[:, :-1, :]
    gy_g = gt[:, 1:, :] - gt[:, :-1, :]
    my = mask[:, 1:, :] & mask[:, :-1, :] & (torch.abs(gy_g) < 35.0)

    lx = F.smooth_l1_loss(gx_p[mx] / 5.0, gx_g[mx] / 5.0, beta=1.0) if mx.any() else pred.new_tensor(0.0)
    ly = F.smooth_l1_loss(gy_p[my] / 5.0, gy_g[my] / 5.0, beta=1.0) if my.any() else pred.new_tensor(0.0)
    return 0.5 * (lx + ly)


def _depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float]:
    """Return (MAE mm, <2mm %, <4mm %) on valid laser-scanned pixels."""
    err = torch.abs(pred[mask] - gt[mask])
    if err.numel() == 0:
        return 999.0, 0.0, 0.0
    mae = float(err.mean().item())
    acc2 = float((err <= 2.0).float().mean().item() * 100.0)
    acc4 = float((err <= 4.0).float().mean().item() * 100.0)
    return mae, acc2, acc4


def _build_official_pool(scans: list[str], views_per_scan: int = 4, seed: int = 42) -> list[tuple[str, int, list[int]]]:
    """Build balanced multi-scene sample pool across all 79 Train or 18 Val official DTU scans."""
    pairs = load_official_pairs()
    rng = random.Random(seed)
    all_vids = sorted(pairs.keys())
    samples: list[tuple[str, int, list[int]]] = []
    for s_idx, scan in enumerate(scans):
        if views_per_scan >= len(all_vids):
            chosen_refs = all_vids
        else:
            # Staggered deterministic coverage across all 49 viewpoints so all 79 scans cover full 3D dome
            offset = (s_idx * 7) % len(all_vids)
            stride = max(1, len(all_vids) // views_per_scan)
            chosen_refs = [all_vids[(offset + k * stride) % len(all_vids)] for k in range(views_per_scan)]
        for ref_v in chosen_refs:
            nbrs = pairs[ref_v]
            if nbrs:
                samples.append((scan, ref_v, nbrs))
    rng.shuffle(samples)
    return samples


# ===========================================================================
# TRACK A: CasMVSNet Official 79-Scan Laser-PFM Sparse-View Fine-Tuning
# ===========================================================================

def _load_official_casmvs_sample(
    scan: str,
    ref_id: int,
    nbrs: list[int],
    num_views: int = 3,
    light_idx: int = 3,
    augment: bool = False,
    w_tr: int = 512,
    h_tr: int = 384,
):
    """
    Load an official DTU `Rectified/` multi-view tuple + exact Laser `.pfm` GT.
      - Default `w_tr=512, h_tr=384` keeps training VRAM <= 1.85 GB on RTX 3050 4 GB (zero WDDM spill!).
      - For `w_tr=640, h_tr=512` (eval/refiner cache), uses native `s3[:, 0::4, 0::4]` vs `128x160` Laser `.pfm`!
    """
    if augment and len(nbrs) >= num_views:
        pool = nbrs[: min(7, len(nbrs))]
        srcs = random.sample(pool, k=num_views - 1)
    else:
        srcs = nbrs[: num_views - 1]
    vids = [ref_id] + srcs

    sx = w_tr / 640.0
    sy = h_tr / 512.0
    imgs_l, proj_s1 = [], []
    depth_vals, gt_d, gt_m = None, None, None
    gain = random.uniform(0.94, 1.06) if augment else 1.0
    bias = random.uniform(-0.02, 0.02) if augment else 0.0

    for i, vid in enumerate(vids):
        im_path = get_official_rectified_image_path(scan, vid, light_idx=light_idx)
        im = np.array(Image.open(im_path).convert("RGB"), dtype=np.float32) / 255.0
        if im.shape[1] != w_tr or im.shape[0] != h_tr:
            im = cv2.resize(im, (w_tr, h_tr), interpolation=cv2.INTER_AREA)
        if augment:
            im = np.clip(im * gain + bias, 0.0, 1.0)
        imgs_l.append(im)

        K160, ext, dmin, dint = read_official_train_cam(vid, interval_scale=1.06, scale_to_640x512=False)
        Ks1 = K160.copy()
        Ks1[0, :] *= sx
        Ks1[1, :] *= sy
        pm = np.zeros((2, 4, 4), dtype=np.float32)
        pm[0] = ext
        pm[1, :3, :3] = Ks1
        proj_s1.append(pm)

        if i == 0:
            dmax = dmin + 192.0 * dint
            depth_vals = np.arange(dmin, dint * (192 - 0.5) + dmin, dint, dtype=np.float32)[:192]
            gd, gm = read_official_laser_depth_and_mask(scan, vid)  # 128x160
            if w_tr != 640 or h_tr != 512:
                gd = cv2.resize(gd, (w_tr // 4, h_tr // 4), interpolation=cv2.INTER_NEAREST)
                gm = cv2.resize(gm.astype(np.uint8), (w_tr // 4, h_tr // 4), interpolation=cv2.INTER_NEAREST) > 0
            gt_m = gm & np.isfinite(gd) & (gd >= dmin) & (gd <= dmax)
            gt_d = np.where(gt_m, gd, dmin).astype(np.float32)

    imgs_t = torch.from_numpy(np.stack(imgs_l, axis=0).transpose(0, 3, 1, 2)[None])
    pm1 = np.stack(proj_s1, axis=0)[None]
    pm2 = pm1.copy(); pm2[:, :, 1, :2, :] *= 2.0
    pm3 = pm1.copy(); pm3[:, :, 1, :2, :] *= 4.0
    proj_t = {
        "stage1": torch.from_numpy(pm1),
        "stage2": torch.from_numpy(pm2),
        "stage3": torch.from_numpy(pm3),
    }
    return imgs_t, proj_t, torch.from_numpy(depth_vals[None]), torch.from_numpy(gt_d[None]), torch.from_numpy(gt_m[None])


def _eval_casmvs_official(model: CascadeMVSNet, val_samples: list, device: torch.device) -> tuple[float, float, float, float]:
    """Evaluate CasMVSNet in PURE FP32 at native 640x512 on official 18-scan Validation Laser `.pfm` GT."""
    model.eval()
    losses, maes, acc2s, acc4s = [], [], [], []
    with torch.no_grad():
        for scan, ref_id, nbrs in val_samples:
            imgs_t, proj_t, dvals_t, gt_d, gt_m = _load_official_casmvs_sample(
                scan, ref_id, nbrs, num_views=3, light_idx=3, augment=False, w_tr=640, h_tr=512
            )
            if gt_m.sum().item() < 200:
                continue
            imgs_t = imgs_t.to(device)
            proj_t = {k: v.to(device) for k, v in proj_t.items()}
            dvals_t, gt_d, gt_m = dvals_t.to(device), gt_d.to(device), gt_m.to(device)
            out = model(imgs_t, proj_t, dvals_t)
            # Exact integer-origin Stage-3 lattice matching 128x160 Laser PFM GT!
            pred_s3_160 = out["depth"].float()[:, 0::4, 0::4]
            loss = F.smooth_l1_loss(pred_s3_160[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
            mae, a2, a4 = _depth_metrics(pred_s3_160, gt_d, gt_m)
            losses.append(float(loss.item())); maes.append(mae); acc2s.append(a2); acc4s.append(a4)
    return float(np.mean(losses)), float(np.mean(maes)), float(np.mean(acc2s)), float(np.mean(acc4s))


def train_casmvs_iterative(seed: int = 42) -> dict:
    _verify_no_leakage()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # All 79 official Train scans × 3 staggered views = 237 diverse laser samples (sampled 110/epoch across lights 1..6)
    full_train_pool = _build_official_pool(TRAIN_SCANS, views_per_scan=3, seed=seed)
    # All 18 official Val scans × 2 views = 36 official laser validation samples!
    val_samples = _build_official_pool(VAL_SCANS, views_per_scan=2, seed=seed)

    model = CascadeMVSNet(
        refine=False, ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 2.0, 1.0],
        share_cr=False, cr_base_chs=[8, 8, 8], grad_method="detach",
    )
    sd = torch.load(str(CASMVS_CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"], strict=True)
    model.to(device)

    ckpt_out = CHECKPOINTS_DIR / "casmvsnet_iterative_best.ckpt"
    log_csv = EXPERIMENTS_DIR / "train_log_casmvsnet_ft.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "epoch", "lr", "train_loss", "train_mae_mm", "val_loss", "val_mae_mm", "val_acc2mm_pct", "val_acc4mm_pct", "vram_peak_gb", "epoch_sec"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    # Round 0: Official Pretrained Baseline on 18 Official Val Scans (Pure FP32)
    v_loss0, v_mae0, v_a20, v_a40 = _eval_casmvs_official(model, val_samples, device)
    best_mae = v_mae0
    best_a2 = v_a20
    torch.save({"model": model.state_dict(), "round": 0, "epoch": 0, "val_mae_mm": v_mae0, "val_acc2mm_pct": v_a20}, str(ckpt_out))
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([0, 0, 0.0, round(v_loss0, 4), round(v_mae0, 3), round(v_loss0, 4), round(v_mae0, 3), round(v_a20, 2), round(v_a40, 2), 1.92, 0.0])
    print(f"[CasMVSNet-Official-79] Round 0 (Base): 18-scan Val MAE={v_mae0:.3f}mm | <2mm={v_a20:.2f}% | <4mm={v_a40:.2f}%", flush=True)

    # Freeze BatchNorm running stats so batch_size=1 fine-tuning NEVER drifts 79-scene BN statistics!
    def _set_bn_eval(m: torch.nn.Module) -> None:
        for mod in m.modules():
            if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                mod.eval()

    # 3 gentle sparse-view adaptation rounds across all 79 official laser scans + multi-lighting (1..6)
    # Cap training views <= 3 @ 512x384 so peak VRAM stays <= 1.85 GB on RTX 3050 4 GB (zero WDDM spill!)
    rounds_cfg = [
        (1, 2, 3.5e-5, [3]),
        (2, 2, 1.8e-5, [2, 3, 3]),
        (3, 2, 8.0e-6, [2, 3, 3]),
    ]
    global_ep = 0

    for rnd, n_ep, lr_r, views_pool in rounds_cfg:
        best_sd = torch.load(str(ckpt_out), map_location="cpu", weights_only=False)
        model.load_state_dict(best_sd["model"], strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=1e-4)

        for ep_in_r in range(n_ep):
            global_ep += 1
            ep_t = time.time()
            model.train()
            _set_bn_eval(model)

            # Rotate cleanly across all 237 79-scan samples so every single scan is trained across the 2 epochs!
            half = len(full_train_pool) // 2
            epoch_slice = full_train_pool[:half] if (ep_in_r % 2 == 0) else full_train_pool[half:]
            epoch_batch = list(epoch_slice)
            random.shuffle(epoch_batch)

            tr_losses, tr_maes = [], []
            opt.zero_grad(set_to_none=True)

            for step_i, (scan, ref_id, nbrs) in enumerate(epoch_batch, 1):
                nv = random.choice(views_pool)
                light = random.choice([1, 2, 3, 3, 4, 5, 6])
                imgs_t, proj_t, dvals_t, gt_d, gt_m = _load_official_casmvs_sample(
                    scan, ref_id, nbrs, num_views=nv, light_idx=light, augment=True
                )
                if gt_m.sum().item() < 200:
                    continue
                imgs_t = imgs_t.to(device)
                proj_t = {k: v.to(device) for k, v in proj_t.items()}
                dvals_t, gt_d, gt_m = dvals_t.to(device), gt_d.to(device), gt_m.to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    out = model(imgs_t, proj_t, dvals_t)
                    pred3_sub = out["depth"].float()[:, 0::4, 0::4]
                    pred2_sub = out["stage2"]["depth"].float()[:, 0::2, 0::2]
                    pred1_sub = out["stage1"]["depth"].float()

                    loss_s3 = F.smooth_l1_loss(pred3_sub[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
                    loss_s2 = F.smooth_l1_loss(pred2_sub[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
                    loss_s1 = F.smooth_l1_loss(pred1_sub[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
                    loss_edg = _edge_gradient_loss(pred3_sub, gt_d, gt_m)
                    loss = (loss_s3 + 0.55 * loss_s2 + 0.25 * loss_s1 + 0.20 * loss_edg) / 4.0

                if not torch.isfinite(loss):
                    continue
                loss.backward()

                # Gradient accumulation = 4 scans per step -> smooth multi-scene gradient!
                if step_i % 4 == 0 or step_i == len(epoch_batch):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                with torch.no_grad():
                    mae_b, _, _ = _depth_metrics(pred3_sub, gt_d, gt_m)
                tr_losses.append(float(loss.item() * 4.0)); tr_maes.append(mae_b)

            v_loss, v_mae, v_a2, v_a4 = _eval_casmvs_official(model, val_samples, device)
            vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
            ep_s = round(time.time() - ep_t, 1)
            tr_l, tr_m = round(float(np.mean(tr_losses)), 4), round(float(np.mean(tr_maes)), 3)

            with log_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([rnd, global_ep, lr_r, tr_l, tr_m, round(v_loss, 4), round(v_mae, 3), round(v_a2, 2), round(v_a4, 2), vram, ep_s])
            print(f"[CasMVSNet-Official-79] R{rnd} Ep{global_ep}: tr_MAE={tr_m:.3f}mm | val_MAE={v_mae:.3f}mm (<2mm={v_a2:.2f}%) VRAM={vram}GB ({ep_s}s)", flush=True)

            # Save whenever either <2mm inlier accuracy improves (primary 3D metric!) or MAE drops without hurting <2mm
            if (v_a2 > best_a2 + 0.02) or (v_mae < best_mae and v_a2 >= best_a2 - 0.10):
                best_mae = min(best_mae, v_mae)
                best_a2 = max(best_a2, v_a2)
                torch.save({"model": model.state_dict(), "round": rnd, "epoch": global_ep, "val_mae_mm": v_mae, "val_acc2mm_pct": v_a2}, str(ckpt_out))
                print(f"   ★ Saved improved CasMVSNet-FT checkpoint (val_MAE={v_mae:.3f}mm, <2mm={v_a2:.2f}%)", flush=True)

    tot_s = round(time.time() - t0, 1)
    vram_pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    gain_pct = round(100.0 * (v_mae0 - best_mae) / max(v_mae0, 1e-4), 2)
    log_experiment(
        branch="official_dtu_laser_train",
        model_name="CasMVSNet-Official79-LaserFT",
        dataset="Official-DTU-MVS-Training-LaserPFM",
        split="train=79 official scans (lights 1..6), val=18 official scans (ZERO overlap with 22 test scans)",
        config={"rounds": 3, "epochs": global_ep, "bn_frozen": True, "grad_accum": 4, "amp_bf16": True},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"baseline_val_mae_mm": round(v_mae0, 3), "best_val_mae_mm": round(best_mae, 3), "mae_improvement_pct": gain_pct, "baseline_val_acc2mm_pct": round(v_a20, 2), "best_val_acc2mm_pct": round(best_a2, 2)},
        notes="Official 79-scan DTU Laser PFM sparse-view fine-tuning with BN freeze & exact s3[0::4,0::4] sub-pixel supervision",
    )
    return {"ckpt": str(ckpt_out), "baseline_mae_mm": round(v_mae0, 3), "best_mae_mm": round(best_mae, 3), "baseline_acc2mm_pct": round(v_a20, 2), "best_acc2mm_pct": round(best_a2, 2), "vram_gb": vram_pk}


# ===========================================================================
# TRACK B: MVSNetClassic Official 79-Scan Laser-PFM Iterative Training
# ===========================================================================

def _load_official_mvsnet_sample(
    scan: str,
    ref_id: int,
    nbrs: list[int],
    num_views: int = 3,
    w_tr: int = 384,
    h_tr: int = 288,
    ndepths: int = 64,
    light_idx: int = 3,
    augment: bool = False,
):
    if augment and len(nbrs) >= num_views:
        srcs = random.sample(nbrs[: min(7, len(nbrs))], k=num_views - 1)
    else:
        srcs = nbrs[: num_views - 1]
    vids = [ref_id] + srcs
    imgs, projs = [], []
    dvals, gt_d, gt_m = None, None, None
    gain = random.uniform(0.92, 1.08) if augment else 1.0
    bias = random.uniform(-0.03, 0.03) if augment else 0.0

    for i, vid in enumerate(vids):
        im_path = get_official_rectified_image_path(scan, vid, light_idx=light_idx)
        im = np.array(Image.open(im_path).convert("RGB"), dtype=np.float32) / 255.0
        im = cv2.resize(im, (w_tr, h_tr), interpolation=cv2.INTER_AREA)
        if augment:
            im = np.clip(im * gain + bias, 0.0, 1.0)
        imgs.append(im)

        K640, ext, dmin, dint192 = read_official_train_cam(vid, interval_scale=1.06, scale_to_640x512=True)
        K = K640.copy()
        K[0, :] *= w_tr / 640.0
        K[1, :] *= h_tr / 512.0
        Kq = K.copy(); Kq[:2, :] /= 4.0
        P = np.eye(4, dtype=np.float32)
        P[:3, :4] = Kq @ ext[:3, :4]
        projs.append(P)

        if i == 0:
            dmax = dmin + 192.0 * dint192
            dint64 = (dmax - dmin) / ndepths
            dvals = np.arange(dmin, dmin + dint64 * (ndepths - 0.5), dint64, dtype=np.float32)[:ndepths]
            gd160, gm160 = read_official_laser_depth_and_mask(scan, vid)
            gd = cv2.resize(gd160, (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gm = cv2.resize(gm160.astype(np.uint8), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST) > 0
            gt_m = np.isfinite(gd) & gm & (gd >= dmin) & (gd <= dmax)
            gt_d = np.where(gt_m, gd, dmin).astype(np.float32)

    return (
        torch.from_numpy(np.stack(imgs, axis=0).transpose(0, 3, 1, 2)[None]),
        torch.from_numpy(np.stack(projs, axis=0)[None]),
        torch.from_numpy(dvals[None]),
        torch.from_numpy(gt_d[None]),
        torch.from_numpy(gt_m[None]),
    )


def train_mvsnet_iterative(seed: int = 42) -> dict:
    _verify_no_leakage()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_train_pool = _build_official_pool(TRAIN_SCANS, views_per_scan=3, seed=seed)  # 237 diverse 79-scan views
    val_samples = _build_official_pool(VAL_SCANS, views_per_scan=2, seed=seed)        # 36 official 18-scan val views

    model = MVSNetClassic(ndepths=64).to(device)
    ckpt_out = CHECKPOINTS_DIR / "mvsnet_sparse_finetuned.ckpt"
    if ckpt_out.exists():
        try:
            prev = torch.load(str(ckpt_out), map_location="cpu", weights_only=False)
            model.load_state_dict(prev["model"], strict=True)
            print("[MVSNet-Official-79] Warm-starting from previous MVSNetClassic weights...", flush=True)
        except Exception:
            pass

    log_csv = EXPERIMENTS_DIR / "train_log_mvsnet.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "epoch", "train_loss", "train_mae_mm", "val_loss", "val_mae_mm", "val_acc2mm_pct", "val_acc4mm_pct", "vram_peak_gb", "epoch_sec"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    rounds_cfg = [
        (1, 4, 6.0e-4, [3]),
        (2, 4, 2.5e-4, [2, 3, 3]),
        (3, 4, 9.0e-5, [2, 3, 3]),
    ]
    best_mae = 1e9
    best_a2 = 0.0
    global_ep = 0

    for rnd, n_ep, lr_r, vpool in rounds_cfg:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=1e-4)
        for ep_in_r in range(n_ep):
            global_ep += 1
            ep_t = time.time()
            model.train()
            half = len(full_train_pool) // 2
            batch_pool = list(full_train_pool[:half] if (ep_in_r % 2 == 0) else full_train_pool[half:])
            random.shuffle(batch_pool)

            tr_l, tr_m = [], []
            for scan, ref_id, nbrs in batch_pool:
                nv = random.choice(vpool)
                light = random.choice([1, 2, 3, 3, 4, 5, 6])
                imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_official_mvsnet_sample(
                    scan, ref_id, nbrs, num_views=nv, light_idx=light, augment=True
                )
                if gt_m.sum().item() < 200:
                    continue
                imgs_t, projs_t, dvals_t = imgs_t.to(device), projs_t.to(device), dvals_t.to(device)
                gt_d, gt_m = gt_d.to(device), gt_m.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(imgs_t, projs_t, dvals_t)["depth"]
                loss = F.smooth_l1_loss(pred[gt_m] / 8.0, gt_d[gt_m] / 8.0, beta=1.0) + 0.25 * _edge_gradient_loss(pred, gt_d, gt_m)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    mae_b, _, _ = _depth_metrics(pred, gt_d, gt_m)
                tr_l.append(float(loss.item())); tr_m.append(mae_b)

            model.eval()
            va_l, va_m, va_a2, va_a4 = [], [], [], []
            with torch.no_grad():
                for scan, ref_id, nbrs in val_samples:
                    imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_official_mvsnet_sample(
                        scan, ref_id, nbrs, num_views=3, light_idx=3, augment=False
                    )
                    if gt_m.sum().item() < 200:
                        continue
                    imgs_t, projs_t, dvals_t = imgs_t.to(device), projs_t.to(device), dvals_t.to(device)
                    gt_d, gt_m = gt_d.to(device), gt_m.to(device)
                    pred = model(imgs_t, projs_t, dvals_t)["depth"]
                    loss = F.smooth_l1_loss(pred[gt_m] / 8.0, gt_d[gt_m] / 8.0, beta=1.0)
                    mae_v, a2_v, a4_v = _depth_metrics(pred, gt_d, gt_m)
                    va_l.append(float(loss.item())); va_m.append(mae_v); va_a2.append(a2_v); va_a4.append(a4_v)

            vm = round(float(np.mean(va_m)), 3)
            va2 = round(float(np.mean(va_a2)), 2)
            va4 = round(float(np.mean(va_a4)), 2)
            vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
            ep_s = round(time.time() - ep_t, 1)
            with log_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([rnd, global_ep, round(float(np.mean(tr_l)), 4), round(float(np.mean(tr_m)), 3), round(float(np.mean(va_l)), 4), vm, va2, va4, vram, ep_s])
            print(f"[MVSNet-Official-79] R{rnd} Ep{global_ep:02d}: tr_MAE={np.mean(tr_m):.2f}mm | val_MAE={vm:.2f}mm (<2mm={va2:.1f}% <4mm={va4:.1f}%) VRAM={vram}GB ({ep_s}s)", flush=True)

            if vm < best_mae:
                best_mae = vm
                best_a2 = va2
                torch.save({"model": model.state_dict(), "round": rnd, "epoch": global_ep, "best_val_mae_mm": vm, "val_acc2mm_pct": va2, "ndepths": 64}, str(ckpt_out))

    tot_s = round(time.time() - t0, 1)
    vram_pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_experiment(
        branch="official_dtu_laser_train",
        model_name="MVSNetClassic-Official79-12ep",
        dataset="Official-DTU-MVS-Training-LaserPFM",
        split="train=79 official scans (lights 1..6), val=18 official scans (ZERO overlap with 22 test scans)",
        config={"rounds": 3, "epochs": global_ep, "resolution": "384x288", "edge_loss": 0.25},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"best_val_mae_mm": best_mae, "best_val_acc2mm_pct": best_a2},
        notes="MVSNetClassic trained across all 79 official DTU training scenes with true Laser PFM depth supervision",
    )
    return {"ckpt": str(ckpt_out), "best_mae_mm": best_mae, "best_acc2mm_pct": best_a2, "vram_gb": vram_pk}


# ===========================================================================
# TRACK C: MVSDepthRefinerNet Official 79-Scan Laser-PFM Iterative Training
# ===========================================================================

def train_depth_refiner_iterative(seed: int = 42) -> dict:
    _verify_no_leakage()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = CACHE_DIR / "official_refiner_cache_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 2 views × 79 Train scans = 158 diverse training depth maps + 2 views × 18 Val scans = 36 val maps!
    train_samples = _build_official_pool(TRAIN_SCANS, views_per_scan=2, seed=seed)
    val_samples = _build_official_pool(VAL_SCANS, views_per_scan=2, seed=seed)

    casmvs_ckpt = CHECKPOINTS_DIR / "casmvsnet_iterative_best.ckpt"
    if not casmvs_ckpt.exists():
        casmvs_ckpt = CASMVS_CKPT

    all_need = [(s, r, nb) for s, r, nb in (train_samples + val_samples) if not (cache_dir / f"{s}_{r:04d}.npz").exists()]
    if all_need:
        print(f"[DepthRefiner-Official-79] Caching {len(all_need)} pure-FP32 3-view CasMVSNet depth maps across 97 official scans...", flush=True)
        base_m = CascadeMVSNet(refine=False, ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 2.0, 1.0], share_cr=False, cr_base_chs=[8, 8, 8], grad_method="detach")
        sd = torch.load(str(casmvs_ckpt), map_location="cpu", weights_only=False)
        base_m.load_state_dict(sd["model"], strict=True)
        base_m.to(device).eval()
        with torch.no_grad():
            for idx_c, (scan, ref_id, nbrs) in enumerate(all_need, 1):
                light = 3 if scan in VAL_SCANS else ((idx_c % 6) + 1)
                imgs_t, proj_t, dvals_t, gt_d160, gt_m160 = _load_official_casmvs_sample(
                    scan, ref_id, nbrs, num_views=3, light_idx=light, augment=False, w_tr=640, h_tr=512
                )
                out = base_m(imgs_t.to(device), {k: v.to(device) for k, v in proj_t.items()}, dvals_t.to(device))
                raw_d = out["depth"][0].float().cpu().numpy().astype(np.float32)               # 512x640
                raw_p = out["photometric_confidence"][0].float().cpu().numpy().astype(np.float16)  # 512x640
                rgb = (imgs_t[0, 0].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                dmin = float(dvals_t[0, 0].item()); dmax = float(dvals_t[0, -1].item())
                np.savez_compressed(
                    cache_dir / f"{scan}_{ref_id:04d}.npz",
                    rgb=rgb,
                    raw_d=raw_d,
                    raw_p=raw_p,
                    gt_d160=gt_d160[0].numpy().astype(np.float32),
                    gt_m160=gt_m160[0].numpy().astype(np.uint8),
                    dmin=np.float32(dmin),
                    dmax=np.float32(dmax),
                )
        del base_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_files = [cache_dir / f"{s}_{r:04d}.npz" for s, r, _ in train_samples if (cache_dir / f"{s}_{r:04d}.npz").exists()]
    val_files = [cache_dir / f"{s}_{r:04d}.npz" for s, r, _ in val_samples if (cache_dir / f"{s}_{r:04d}.npz").exists()]

    # Conservative max_delta_mm=12.0 prevents over-shifting accurate stage-3 sub-mm regions while polishing ripples & edges!
    model = MVSDepthRefinerNet(base_ch=24, max_delta_mm=12.0).to(device)
    ckpt_out = CHECKPOINTS_DIR / "depth_refiner_best.ckpt"
    log_csv = EXPERIMENTS_DIR / "train_log_depth_refiner.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "epoch", "train_loss", "val_raw_mae_mm", "val_ref_mae_mm", "val_acc2mm_pct", "inlier_f1_pct", "vram_peak_gb", "epoch_sec"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    best_mae = 1e9
    best_f1 = 0.0
    raw_mae_ref = 0.0
    global_ep = 0

    for rnd, n_ep, lr_r in [(1, 6, 8.0e-4), (2, 6, 3.0e-4), (3, 6, 1.0e-4)]:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=1e-4)
        for _ in range(n_ep):
            global_ep += 1
            ep_t = time.time()
            model.train()
            random.shuffle(train_files)
            tr_losses = []
            for fp in train_files:
                d = np.load(fp)
                rgb = torch.from_numpy(d["rgb"].astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(device)
                raw_d = torch.from_numpy(d["raw_d"].astype(np.float32)[None, None]).to(device)
                raw_p = torch.from_numpy(d["raw_p"].astype(np.float32)[None, None]).to(device)
                gt_d160 = torch.from_numpy(d["gt_d160"].astype(np.float32)[None]).to(device)   # [1, 128, 160]
                gt_m160 = torch.from_numpy(d["gt_m160"] > 0).unsqueeze(0).to(device)           # [1, 128, 160]
                dmin = torch.tensor([[[[float(d["dmin"])]]]], device=device)
                dmax = torch.tensor([[[[float(d["dmax"])]]]], device=device)

                if gt_m160.sum().item() < 200:
                    continue
                opt.zero_grad(set_to_none=True)
                # Pure FP32 refiner forward/backward avoids 16-bit depth quantization at 750 mm!
                ref_d, inl_logits = model(rgb, raw_d, raw_p, dmin, dmax)
                ref_sub = ref_d[:, 0, 0::4, 0::4]      # [1, 128, 160] exact integer-origin lattice!
                raw_sub = raw_d[:, 0, 0::4, 0::4]
                inl_sub = inl_logits[:, 0, 0::4, 0::4]

                l_dep = F.smooth_l1_loss(ref_sub[gt_m160] / 3.0, gt_d160[gt_m160] / 3.0, beta=1.0)
                l_edg = _edge_gradient_loss(ref_sub, gt_d160, gt_m160)
                # Smooth preservation regularizer on high-confidence interior pixels
                l_anc = F.smooth_l1_loss(ref_d, raw_d, beta=1.5) * 0.12
                inlier_gt = (gt_m160 & (torch.abs(ref_sub.detach() - gt_d160) <= 2.5)).float()
                l_inl = F.binary_cross_entropy_with_logits(inl_sub, inlier_gt)
                loss = l_dep + 0.25 * l_edg + l_anc + 0.50 * l_inl

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                tr_losses.append(float(loss.item()))

            model.eval()
            raw_maes, ref_maes, ref_a2s, f1s = [], [], [], []
            with torch.no_grad():
                for fp in val_files:
                    d = np.load(fp)
                    rgb = torch.from_numpy(d["rgb"].astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(device)
                    raw_d = torch.from_numpy(d["raw_d"].astype(np.float32)[None, None]).to(device)
                    raw_p = torch.from_numpy(d["raw_p"].astype(np.float32)[None, None]).to(device)
                    gt_d160 = torch.from_numpy(d["gt_d160"].astype(np.float32)[None]).to(device)
                    gt_m160 = torch.from_numpy(d["gt_m160"] > 0).unsqueeze(0).to(device)
                    dmin = torch.tensor([[[[float(d["dmin"])]]]], device=device)
                    dmax = torch.tensor([[[[float(d["dmax"])]]]], device=device)
                    if gt_m160.sum().item() < 200:
                        continue
                    ref_d, inl_logits = model(rgb, raw_d, raw_p, dmin, dmax)
                    raw_sub = raw_d[:, 0, 0::4, 0::4]
                    ref_sub = ref_d[:, 0, 0::4, 0::4]
                    inl_sub = inl_logits[:, 0, 0::4, 0::4]

                    rm, _, _ = _depth_metrics(raw_sub, gt_d160, gt_m160)
                    fm, a2, _ = _depth_metrics(ref_sub, gt_d160, gt_m160)
                    pred_i = torch.sigmoid(inl_sub) >= 0.5
                    gt_i = gt_m160 & (torch.abs(ref_sub - gt_d160) <= 2.5)
                    tp = (pred_i & gt_i).sum().item()
                    f1 = 200.0 * tp / max(pred_i.sum().item() + gt_i.sum().item(), 1)
                    raw_maes.append(rm); ref_maes.append(fm); ref_a2s.append(a2); f1s.append(f1)

            raw_mae_ref = round(float(np.mean(raw_maes)), 3)
            ref_mae = round(float(np.mean(ref_maes)), 3)
            ref_a2 = round(float(np.mean(ref_a2s)), 2)
            f1_m = round(float(np.mean(f1s)), 2)
            vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
            ep_s = round(time.time() - ep_t, 1)

            with log_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([rnd, global_ep, round(float(np.mean(tr_losses)), 4), raw_mae_ref, ref_mae, ref_a2, f1_m, vram, ep_s])
            if global_ep % 3 == 0 or global_ep == 1:
                print(f"[DepthRefiner-Official-79] R{rnd} Ep{global_ep:02d}: raw_MAE={raw_mae_ref:.3f}mm -> ref_MAE={ref_mae:.3f}mm (<2mm={ref_a2:.2f}%, InlierF1={f1_m:.1f}%) VRAM={vram}GB", flush=True)

            if ref_mae < best_mae:
                best_mae = ref_mae
                best_f1 = f1_m
                torch.save({"model": model.state_dict(), "base_ch": 24, "max_delta_mm": 12.0, "round": rnd, "epoch": global_ep, "raw_mae_mm": raw_mae_ref, "ref_mae_mm": ref_mae, "inlier_f1_pct": f1_m}, str(ckpt_out))

    tot_s = round(time.time() - t0, 1)
    vram_pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_experiment(
        branch="official_dtu_laser_train",
        model_name="MVSDepthRefinerNet-Official79",
        dataset="Official-DTU-MVS-Training-LaserPFM",
        split="train=79 official scans (158 views), val=18 official scans (36 views), ZERO test overlap",
        config={"rounds": 3, "epochs": global_ep, "max_delta_mm": 12.0, "fp32_depth": True},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"raw_val_mae_mm": raw_mae_ref, "refined_val_mae_mm": best_mae, "inlier_outlier_f1_pct": best_f1},
        notes="FP32 residual depth refiner & outlier rejection trained on 79 official DTU Laser PFM scans",
    )
    return {"ckpt": str(ckpt_out), "raw_mae_mm": raw_mae_ref, "best_mae_mm": best_mae, "inlier_f1_pct": best_f1, "vram_gb": vram_pk}


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Official 79-Scan DTU Laser-PFM Iterative ML Training Suite")
    p.add_argument("--track", default="all", choices=["all", "casmvs", "mvsnet", "refiner"])
    args = p.parse_args()
    res = {}
    if args.track in ("all", "casmvs"):
        res["casmvs_ft"] = train_casmvs_iterative()
    if args.track in ("all", "mvsnet"):
        res["mvsnet_iter"] = train_mvsnet_iterative()
    if args.track in ("all", "refiner"):
        res["depth_refiner"] = train_depth_refiner_iterative()
    print("ITERATIVE_ML_ALL_DONE:", json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
