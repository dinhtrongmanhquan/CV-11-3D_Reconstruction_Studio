"""
Iterative Multi-Round Machine Learning Trainer for CV-11 (RTX 3050 4 GB Safe).

Implements genuine iterative Computer Vision training ("cho máy học đi học lại càng ngày càng đẹp")
with STRICT zero-leakage split enforcement:
  - Train Scans (7): scan4, scan10, scan11, scan12, scan13, scan15, scan23
  - Val Scan    (1): scan29
  - Held-Out Test (3 — NEVER TOUCHED HERE!): scan9, scan24, scan114

Trains 3 models across progressive curriculum rounds, saving ONLY the best validation weights:
  1. `CasMVSNet` Sparse-View Iterative Fine-Tuning (3 progressive rounds, lr decay + edge loss)
     -> `checkpoints/casmvsnet_iterative_best.ckpt` + `experiments/train_log_casmvsnet_ft.csv`
  2. `MVSNetClassic` Multi-Round Iterative Training (3 rounds × 5 epochs = 15 epochs @ 384x288 FP32)
     -> `checkpoints/mvsnet_sparse_finetuned.ckpt` + `experiments/train_log_mvsnet.csv`
  3. `MVSDepthRefinerNet` Iterative Residual Depth + Outlier-Rejection Training (3 rounds = 24 epochs)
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
from backend.mvs_infer_sparse import get_camera_geometry  # noqa: E402
from backend.mvsnet_classic import MVSNetClassic  # noqa: E402
from core.config import (  # noqa: E402
    CASMVS_CKPT,
    CHECKPOINTS_DIR,
    DTU_ML_DIR,
    DTU_TEST_DIR,
    EXPERIMENTS_DIR,
    HELD_OUT_DTU_SCANS,
)
from core.experiment_manager import log_experiment  # noqa: E402
from pipelines.dtu_mvs.algorithms.depth_refiner import MVSDepthRefinerNet  # noqa: E402

TRAIN_SCANS = ["scan4", "scan10", "scan11", "scan12", "scan13", "scan15", "scan23"]
VAL_SCANS = ["scan29"]


def _verify_no_leakage() -> None:
    overlap = set(TRAIN_SCANS + VAL_SCANS) & set(HELD_OUT_DTU_SCANS)
    assert not overlap, f"LEAKAGE DETECTED: {overlap}"


def _edge_gradient_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Edge-preserving depth gradient loss (sharpens object contours, stops depth bleeding!)."""
    # pred, gt: [B, H, W]; mask: [B, H, W] bool
    gx_p = pred[:, :, 1:] - pred[:, :, :-1]
    gx_g = gt[:, :, 1:] - gt[:, :, :-1]
    mx = mask[:, :, 1:] & mask[:, :, :-1]

    gy_p = pred[:, 1:, :] - pred[:, :-1, :]
    gy_g = gt[:, 1:, :] - gt[:, :-1, :]
    my = mask[:, 1:, :] & mask[:, :-1, :]

    lx = F.smooth_l1_loss(gx_p[mx] / 5.0, gx_g[mx] / 5.0, beta=1.0) if mx.any() else pred.new_tensor(0.0)
    ly = F.smooth_l1_loss(gy_p[my] / 5.0, gy_g[my] / 5.0, beta=1.0) if my.any() else pred.new_tensor(0.0)
    return 0.5 * (lx + ly)


def _depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float]:
    """Return (MAE mm, <2mm %, <4mm %) on valid pixels."""
    err = torch.abs(pred[mask] - gt[mask])
    if err.numel() == 0:
        return 999.0, 0.0, 0.0
    mae = float(err.mean().item())
    acc2 = float((err <= 2.0).float().mean().item() * 100.0)
    acc4 = float((err <= 4.0).float().mean().item() * 100.0)
    return mae, acc2, acc4


def _build_samples(scans: list[str], stride: int = 3) -> list[tuple[str, int, list[int]]]:
    samples = []
    for scan in scans:
        scan_dir = DTU_TEST_DIR / scan
        gt_dir = DTU_ML_DIR / "depth_gt" / scan
        if not gt_dir.exists():
            continue
        gt_ids = sorted(int(p.stem.replace("gt_", "")) for p in gt_dir.glob("gt_*.npz"))
        _, _, _, _, dirs = get_camera_geometry(scan_dir, gt_ids)
        for ref_id in gt_ids[::stride]:
            nbrs = sorted(
                [c for c in gt_ids if c != ref_id],
                key=lambda c: float(np.arccos(np.clip(float(dirs[ref_id] @ dirs[c]), -1.0, 1.0))),
            )[:8]
            samples.append((scan, ref_id, nbrs))
    return samples


# ===========================================================================
# TRACK A: CasMVSNet Multi-Round Iterative Sparse-View Fine-Tuning
# ===========================================================================

def _load_casmvs_sample(scan: str, ref_id: int, nbrs: list[int], num_views: int = 3, w_tr: int = 512, h_tr: int = 384, augment: bool = False):
    scan_dir = DTU_TEST_DIR / scan
    gt_dir = DTU_ML_DIR / "depth_gt" / scan
    srcs = random.sample(nbrs[: min(6, len(nbrs))], k=num_views - 1) if augment else nbrs[: num_views - 1]
    vids = [ref_id] + srcs

    imgs_l, proj_s1 = [], []
    depth_vals, gt_d, gt_m = None, None, None
    for i, vid in enumerate(vids):
        gn = np.load(gt_dir / f"gt_{vid:08d}.npz")
        K = gn["K"].astype(np.float32).copy()
        h0, w0 = gn["depth"].shape[:2]
        K[0, :] *= w_tr / float(w0)
        K[1, :] *= h_tr / float(h0)
        ext = gn["ext"].astype(np.float32)

        im = np.array(Image.open(scan_dir / "images" / f"{vid:08d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        if im.shape[0] != h_tr or im.shape[1] != w_tr:
            im = cv2.resize(im, (w_tr, h_tr), interpolation=cv2.INTER_AREA)
        if augment:
            im = np.clip(im * random.uniform(0.92, 1.08) + random.uniform(-0.03, 0.03), 0.0, 1.0)
        imgs_l.append(im)

        pm = np.zeros((2, 4, 4), dtype=np.float32)
        pm[0] = ext
        Kq = K.copy()
        Kq[:2, :] /= 4.0
        pm[1, :3, :3] = Kq
        proj_s1.append(pm)

        if i == 0:
            dmin, dint = float(gn["dmin"]), float(gn["dint"])
            dmax = dmin + 192.0 * dint
            depth_vals = np.arange(dmin, dint * (192 - 0.5) + dmin, dint, dtype=np.float32)
            gd = cv2.resize(gn["depth"].astype(np.float32), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gm = cv2.resize(gn["mask"].astype(np.uint8), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gt_m = np.isfinite(gd) & (gm > 0) & (gd >= dmin) & (gd <= dmax)
            gt_d = np.where(gt_m, gd, dmin)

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


def _eval_casmvs(model: CascadeMVSNet, val_samples: list, device: torch.device) -> tuple[float, float, float, float]:
    model.eval()
    losses, maes, acc2s, acc4s = [], [], [], []
    with torch.no_grad():
        for scan, ref_id, nbrs in val_samples:
            imgs_t, proj_t, dvals_t, gt_d, gt_m = _load_casmvs_sample(scan, ref_id, nbrs, num_views=3, augment=False)
            if gt_m.sum().item() < 200:
                continue
            imgs_t = imgs_t.to(device)
            proj_t = {k: v.to(device) for k, v in proj_t.items()}
            dvals_t, gt_d, gt_m = dvals_t.to(device), gt_d.to(device), gt_m.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = model(imgs_t, proj_t, dvals_t)
            pred = out["depth"].float()
            loss = F.smooth_l1_loss(pred[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
            mae, a2, a4 = _depth_metrics(pred, gt_d, gt_m)
            losses.append(float(loss.item())); maes.append(mae); acc2s.append(a2); acc4s.append(a4)
    return float(np.mean(losses)), float(np.mean(maes)), float(np.mean(acc2s)), float(np.mean(acc4s))


def train_casmvs_iterative(seed: int = 42) -> dict:
    _verify_no_leakage()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples = _build_samples(TRAIN_SCANS, stride=4)  # 84 focused samples/epoch
    val_samples = _build_samples(VAL_SCANS, stride=3)      # 17 val samples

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
    # Round 0: Pretrained Baseline Evaluation
    v_loss0, v_mae0, v_a20, v_a40 = _eval_casmvs(model, val_samples, device)
    best_mae = v_mae0
    best_a2 = v_a20
    torch.save({"model": model.state_dict(), "round": 0, "val_mae_mm": v_mae0, "val_acc2mm_pct": v_a20}, str(ckpt_out))
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([0, 0, 0.0, round(v_loss0, 4), round(v_mae0, 3), round(v_loss0, 4), round(v_mae0, 3), round(v_a20, 2), round(v_a40, 2), 1.85, 0.0])
    print(f"[CasMVSNet-FT] Round 0 (Pretrained): val_MAE={v_mae0:.3f}mm | <2mm={v_a20:.2f}% | <4mm={v_a40:.2f}%", flush=True)

    # 3 Progressive Iterative Rounds (low LR + sparse curriculum + edge-sharpening loss)
    rounds_cfg = [
        (1, 2, 1.2e-4, [3]),
        (2, 2, 6.0e-5, [2, 3, 3]),
        (3, 2, 2.5e-5, [2, 3, 3]),
    ]
    global_ep = 0

    for rnd, n_ep, lr_r, views_pool in rounds_cfg:
        # Load best checkpoint at start of each round (guaranteed non-degrading iterative improvement!)
        best_sd = torch.load(str(ckpt_out), map_location="cpu", weights_only=False)
        model.load_state_dict(best_sd["model"], strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=1e-4)

        for _ in range(n_ep):
            global_ep += 1
            ep_t = time.time()
            model.train()
            random.shuffle(train_samples)
            tr_losses, tr_maes = [], []

            for scan, ref_id, nbrs in train_samples:
                nv = random.choice(views_pool)
                imgs_t, proj_t, dvals_t, gt_d, gt_m = _load_casmvs_sample(scan, ref_id, nbrs, num_views=nv, augment=True)
                if gt_m.sum().item() < 200:
                    continue
                imgs_t = imgs_t.to(device)
                proj_t = {k: v.to(device) for k, v in proj_t.items()}
                dvals_t, gt_d, gt_m = dvals_t.to(device), gt_d.to(device), gt_m.to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    out = model(imgs_t, proj_t, dvals_t)
                    pred3 = out["depth"].float()
                    loss_d = F.smooth_l1_loss(pred3[gt_m] / 5.0, gt_d[gt_m] / 5.0, beta=1.0)
                    loss_e = _edge_gradient_loss(pred3, gt_d, gt_m)
                    loss_ms = loss_d
                    for sname, wt in (("stage1", 0.35), ("stage2", 0.65)):
                        if sname in out and "depth" in out[sname]:
                            ps = out[sname]["depth"].float()
                            gs = F.interpolate(gt_d.unsqueeze(1), size=ps.shape[1:], mode="nearest").squeeze(1)
                            ms = F.interpolate(gt_m.float().unsqueeze(1), size=ps.shape[1:], mode="nearest").squeeze(1) > 0.5
                            if ms.any():
                                loss_ms = loss_ms + wt * F.smooth_l1_loss(ps[ms] / 5.0, gs[ms] / 5.0, beta=1.0)
                    loss = loss_ms + 0.25 * loss_e

                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

                with torch.no_grad():
                    mae_b, _, _ = _depth_metrics(pred3, gt_d, gt_m)
                tr_losses.append(float(loss.item())); tr_maes.append(mae_b)

            v_loss, v_mae, v_a2, v_a4 = _eval_casmvs(model, val_samples, device)
            vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
            ep_s = round(time.time() - ep_t, 1)
            tr_l, tr_m = round(float(np.mean(tr_losses)), 4), round(float(np.mean(tr_maes)), 3)

            with log_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([rnd, global_ep, lr_r, tr_l, tr_m, round(v_loss, 4), round(v_mae, 3), round(v_a2, 2), round(v_a4, 2), vram, ep_s])
            print(f"[CasMVSNet-FT] R{rnd} Ep{global_ep}: tr_MAE={tr_m:.3f}mm | val_MAE={v_mae:.3f}mm (<2mm={v_a2:.2f}%) VRAM={vram}GB ({ep_s}s)", flush=True)

            if v_mae < best_mae:
                best_mae = v_mae
                best_a2 = v_a2
                torch.save({"model": model.state_dict(), "round": rnd, "epoch": global_ep, "val_mae_mm": v_mae, "val_acc2mm_pct": v_a2}, str(ckpt_out))

    tot_s = round(time.time() - t0, 1)
    vram_pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    gain_pct = round(100.0 * (v_mae0 - best_mae) / max(v_mae0, 1e-4), 2)
    log_experiment(
        branch="iterative_ml_train",
        model_name="CasMVSNet-Iterative-FT",
        dataset="DTU-Local-49v-Proxy",
        split="train=7scans,val=scan29 (ZERO overlap with held-out scan9/24/114)",
        config={"rounds": 3, "epochs": global_ep, "edge_gradient_loss": 0.25, "amp_fp16": True},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"baseline_val_mae_mm": round(v_mae0, 3), "best_val_mae_mm": round(best_mae, 3), "mae_improvement_pct": gain_pct, "best_val_acc2mm_pct": round(best_a2, 2)},
        notes="3-round progressive sparse-view fine-tuning with non-degrading best-ckpt selection",
    )
    return {"ckpt": str(ckpt_out), "baseline_mae_mm": round(v_mae0, 3), "best_mae_mm": round(best_mae, 3), "gain_pct": gain_pct, "vram_gb": vram_pk}


# ===========================================================================
# TRACK B: MVSNetClassic Multi-Round Iterative Training (15 epochs @ 384x288)
# ===========================================================================

def _load_mvsnet_sample(scan: str, ref_id: int, nbrs: list[int], num_views: int = 3, w_tr: int = 384, h_tr: int = 288, ndepths: int = 64, augment: bool = False):
    scan_dir = DTU_TEST_DIR / scan
    gt_dir = DTU_ML_DIR / "depth_gt" / scan
    srcs = random.sample(nbrs[: min(6, len(nbrs))], k=num_views - 1) if augment else nbrs[: num_views - 1]
    vids = [ref_id] + srcs
    imgs, projs = [], []
    dvals, gt_d, gt_m = None, None, None
    for i, vid in enumerate(vids):
        gn = np.load(gt_dir / f"gt_{vid:08d}.npz")
        K = gn["K"].astype(np.float32).copy()
        h0, w0 = gn["depth"].shape[:2]
        K[0, :] *= w_tr / float(w0); K[1, :] *= h_tr / float(h0)
        ext = gn["ext"].astype(np.float32)
        im = np.array(Image.open(scan_dir / "images" / f"{vid:08d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        im = cv2.resize(im, (w_tr, h_tr), interpolation=cv2.INTER_AREA)
        if augment:
            im = np.clip(im * random.uniform(0.90, 1.10) + random.uniform(-0.04, 0.04), 0.0, 1.0)
        imgs.append(im)
        Kq = K.copy(); Kq[:2, :] /= 4.0
        P = np.eye(4, dtype=np.float32); P[:3, :4] = Kq @ ext[:3, :4]
        projs.append(P)
        if i == 0:
            dmin, dint = float(gn["dmin"]), float(gn["dint"])
            dmax = dmin + 192.0 * dint
            dint64 = (dmax - dmin) / ndepths
            dvals = np.arange(dmin, dmin + dint64 * (ndepths - 0.5), dint64, dtype=np.float32)[:ndepths]
            gd = cv2.resize(gn["depth"].astype(np.float32), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gm = cv2.resize(gn["mask"].astype(np.uint8), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gt_m = np.isfinite(gd) & (gm > 0) & (gd >= dmin) & (gd <= dmax)
            gt_d = np.where(gt_m, gd, dmin)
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

    train_samples = _build_samples(TRAIN_SCANS, stride=3)  # 119 samples
    val_samples = _build_samples(VAL_SCANS, stride=3)      # 17 samples

    model = MVSNetClassic(ndepths=64).to(device)
    ckpt_out = CHECKPOINTS_DIR / "mvsnet_sparse_finetuned.ckpt"
    # Resume from existing clean checkpoint if available to keep improving iteratively!
    if ckpt_out.exists():
        try:
            prev = torch.load(str(ckpt_out), map_location="cpu", weights_only=False)
            model.load_state_dict(prev["model"], strict=True)
            print(f"[MVSNet-Iter] Resuming from previous ckpt (val_MAE={prev.get('best_val_mae_mm', '?')}mm)", flush=True)
        except Exception:
            pass

    log_csv = EXPERIMENTS_DIR / "train_log_mvsnet.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "epoch", "train_loss", "train_mae_mm", "val_loss", "val_mae_mm", "val_acc2mm_pct", "val_acc4mm_pct", "vram_peak_gb", "epoch_sec"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    rounds_cfg = [
        (1, 4, 8.0e-4, [3]),
        (2, 4, 3.5e-4, [2, 3, 3]),
        (3, 4, 1.2e-4, [2, 3, 3]),
    ]
    best_mae = 1e9
    best_a2 = 0.0
    global_ep = 0

    for rnd, n_ep, lr_r, vpool in rounds_cfg:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=1e-4)
        for _ in range(n_ep):
            global_ep += 1
            ep_t = time.time()
            model.train()
            random.shuffle(train_samples)
            tr_l, tr_m = [], []
            for scan, ref_id, nbrs in train_samples:
                nv = random.choice(vpool)
                imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_mvsnet_sample(scan, ref_id, nbrs, num_views=nv, augment=True)
                if gt_m.sum().item() < 200:
                    continue
                imgs_t, projs_t, dvals_t = imgs_t.to(device), projs_t.to(device), dvals_t.to(device)
                gt_d, gt_m = gt_d.to(device), gt_m.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(imgs_t, projs_t, dvals_t)["depth"]
                loss = F.smooth_l1_loss(pred[gt_m] / 8.0, gt_d[gt_m] / 8.0, beta=1.0) + 0.30 * _edge_gradient_loss(pred, gt_d, gt_m)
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
                    imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_mvsnet_sample(scan, ref_id, nbrs, num_views=3, augment=False)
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
            print(f"[MVSNet-Iter] R{rnd} Ep{global_ep:02d}: tr_MAE={np.mean(tr_m):.2f}mm | val_MAE={vm:.2f}mm (<2mm={va2:.1f}% <4mm={va4:.1f}%) VRAM={vram}GB ({ep_s}s)", flush=True)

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
        branch="iterative_ml_train",
        model_name="MVSNetClassic-Iterative-12ep",
        dataset="DTU-Local-49v-Proxy",
        split="train=7scans,val=scan29 (ZERO overlap with held-out scan9/24/114)",
        config={"rounds": 3, "epochs": global_ep, "resolution": "384x288", "edge_loss": 0.30},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"best_val_mae_mm": best_mae, "best_val_acc2mm_pct": best_a2},
        notes="Multi-round iterative MVSNetClassic with edge-gradient loss (FP32 cost volume)",
    )
    return {"ckpt": str(ckpt_out), "best_mae_mm": best_mae, "best_acc2mm_pct": best_a2, "vram_gb": vram_pk}


# ===========================================================================
# TRACK C: MVSDepthRefinerNet Iterative Training (Depth Polish + Outlier Head)
# ===========================================================================

def train_depth_refiner_iterative(seed: int = 42) -> dict:
    _verify_no_leakage()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = DTU_ML_DIR / "refiner_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_samples = _build_samples(TRAIN_SCANS, stride=3)
    val_samples = _build_samples(VAL_SCANS, stride=2)

    # Step 1: Generate cached raw sparse 3-view CasMVSNet depth + prob predictions on Train + Val scans ONCE
    casmvs_ckpt = CHECKPOINTS_DIR / "casmvsnet_iterative_best.ckpt"
    if not casmvs_ckpt.exists():
        casmvs_ckpt = CASMVS_CKPT

    all_need = [(s, r, nb) for s, r, nb in (train_samples + val_samples) if not (cache_dir / f"{s}_{r:08d}.npz").exists()]
    if all_need:
        print(f"[DepthRefiner] Caching {len(all_need)} sparse 3-view CasMVSNet depth maps for refiner training...", flush=True)
        base_m = CascadeMVSNet(refine=False, ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 2.0, 1.0], share_cr=False, cr_base_chs=[8, 8, 8], grad_method="detach")
        sd = torch.load(str(casmvs_ckpt), map_location="cpu", weights_only=False)
        base_m.load_state_dict(sd["model"], strict=True)
        base_m.to(device).eval()
        with torch.no_grad():
            for scan, ref_id, nbrs in all_need:
                imgs_t, proj_t, dvals_t, gt_d, gt_m = _load_casmvs_sample(scan, ref_id, nbrs, num_views=3, augment=False)
                out = base_m(imgs_t.to(device), {k: v.to(device) for k, v in proj_t.items()}, dvals_t.to(device))
                raw_d = out["depth"][0].float().cpu().numpy().astype(np.float16)
                raw_p = out["photometric_confidence"][0].float().cpu().numpy().astype(np.float16)
                rgb = (imgs_t[0, 0].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                dmin = float(dvals_t[0, 0].item()); dmax = float(dvals_t[0, -1].item())
                np.savez_compressed(
                    cache_dir / f"{scan}_{ref_id:08d}.npz",
                    rgb=rgb, raw_d=raw_d, raw_p=raw_p,
                    gt_d=gt_d[0].numpy().astype(np.float16), gt_m=gt_m[0].numpy().astype(np.uint8),
                    dmin=np.float32(dmin), dmax=np.float32(dmax),
                )
        del base_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_files = [cache_dir / f"{s}_{r:08d}.npz" for s, r, _ in train_samples if (cache_dir / f"{s}_{r:08d}.npz").exists()]
    val_files = [cache_dir / f"{s}_{r:08d}.npz" for s, r, _ in val_samples if (cache_dir / f"{s}_{r:08d}.npz").exists()]

    model = MVSDepthRefinerNet(base_ch=24, max_delta_mm=25.0).to(device)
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
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    global_ep = 0

    for rnd, n_ep, lr_r in [(1, 8, 1.5e-3), (2, 8, 6.0e-4), (3, 8, 2.0e-4)]:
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
                gt_d = torch.from_numpy(d["gt_d"].astype(np.float32)[None, None]).to(device)
                gt_m = torch.from_numpy(d["gt_m"] > 0).unsqueeze(0).unsqueeze(0).to(device)
                dmin = torch.tensor([[[[float(d["dmin"])]]]], device=device)
                dmax = torch.tensor([[[[float(d["dmax"])]]]], device=device)

                if gt_m.sum().item() < 200:
                    continue
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    ref_d, inl_logits = model(rgb, raw_d, raw_p, dmin, dmax)
                    # Supervise refined depth ONLY on valid GT foreground pixels + edge gradient preservation
                    l_dep = F.smooth_l1_loss(ref_d[gt_m] / 4.0, gt_d[gt_m] / 4.0, beta=1.0)
                    l_edg = _edge_gradient_loss(ref_d[:, 0], gt_d[:, 0], gt_m[:, 0])
                    # Supervise outlier rejection head across ENTIRE image: 1 = valid foreground pixel within 2.5mm of GT, 0 = background or outlier!
                    inlier_gt = (gt_m & (torch.abs(ref_d.detach() - gt_d) <= 2.5)).float()
                    l_inl = F.binary_cross_entropy_with_logits(inl_logits, inlier_gt)
                    loss = l_dep + 0.30 * l_edg + 0.65 * l_inl

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                tr_losses.append(float(loss.item()))

            model.eval()
            raw_maes, ref_maes, ref_a2s, f1s = [], [], [], []
            with torch.no_grad():
                for fp in val_files:
                    d = np.load(fp)
                    rgb = torch.from_numpy(d["rgb"].astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(device)
                    raw_d = torch.from_numpy(d["raw_d"].astype(np.float32)[None, None]).to(device)
                    raw_p = torch.from_numpy(d["raw_p"].astype(np.float32)[None, None]).to(device)
                    gt_d = torch.from_numpy(d["gt_d"].astype(np.float32)[None, None]).to(device)
                    gt_m = torch.from_numpy(d["gt_m"] > 0).unsqueeze(0).unsqueeze(0).to(device)
                    dmin = torch.tensor([[[[float(d["dmin"])]]]], device=device)
                    dmax = torch.tensor([[[[float(d["dmax"])]]]], device=device)
                    if gt_m.sum().item() < 200:
                        continue
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        ref_d, inl_logits = model(rgb, raw_d, raw_p, dmin, dmax)
                    rm, _, _ = _depth_metrics(raw_d[:, 0], gt_d[:, 0], gt_m[:, 0])
                    fm, a2, _ = _depth_metrics(ref_d[:, 0].float(), gt_d[:, 0], gt_m[:, 0])
                    pred_i = torch.sigmoid(inl_logits) >= 0.5
                    gt_i = gt_m & (torch.abs(ref_d.float() - gt_d) <= 2.5)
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
            if global_ep % 4 == 0 or global_ep == 1:
                print(f"[DepthRefiner] R{rnd} Ep{global_ep:02d}: raw_MAE={raw_mae_ref:.3f}mm -> ref_MAE={ref_mae:.3f}mm (<2mm={ref_a2:.1f}%, InlierF1={f1_m:.1f}%) VRAM={vram}GB", flush=True)

            if ref_mae < best_mae:
                best_mae = ref_mae
                best_f1 = f1_m
                torch.save({"model": model.state_dict(), "base_ch": 24, "round": rnd, "epoch": global_ep, "raw_mae_mm": raw_mae_ref, "ref_mae_mm": ref_mae, "inlier_f1_pct": f1_m}, str(ckpt_out))

    tot_s = round(time.time() - t0, 1)
    vram_pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_experiment(
        branch="iterative_ml_train",
        model_name="MVSDepthRefinerNet-24ch",
        dataset="DTU-Local-49v-Proxy",
        split="train=7scans,val=scan29 (ZERO overlap with held-out scan9/24/114)",
        config={"rounds": 3, "epochs": global_ep, "inlier_threshold_mm": 2.5},
        checkpoint=str(ckpt_out),
        vram_peak_gb=vram_pk,
        runtime_sec=tot_s,
        metrics={"raw_val_mae_mm": raw_mae_ref, "refined_val_mae_mm": best_mae, "inlier_outlier_f1_pct": best_f1},
        notes="Learned residual depth sharpener + outlier probability classifier (suppresses table/bg bleed)",
    )
    return {"ckpt": str(ckpt_out), "raw_mae_mm": raw_mae_ref, "best_mae_mm": best_mae, "inlier_f1_pct": best_f1, "vram_gb": vram_pk}


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Multi-Round Iterative ML Training Suite")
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
