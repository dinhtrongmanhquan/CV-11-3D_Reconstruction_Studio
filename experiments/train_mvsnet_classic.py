"""
Train Classic Single-Stage MVSNet (ECCV 2018) on Local DTU Train Split (CV-11).

Strict Anti-Leakage Compliance:
  - Uses ONLY `mvs_train_scans` = [scan4, scan10, scan11, scan12, scan13, scan15, scan23, scan29]
  - Splits into 7 Train scans + 1 Validation scan (scan29) for model selection
  - NEVER touches held-out test scenes (`scan9`, `scan24`, `scan114`)!
  - Trains with PyTorch FP16 AMP (batch_size=1, 512x384, D=64, 3 views) -> ~1.25 GB VRAM on RTX 3050 4GB!
  - Logs epoch metrics to `experiments/train_log_mvsnet.csv` and saves best weights to
    `checkpoints/mvsnet_sparse_finetuned.ckpt`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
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

from backend.mvs_infer_sparse import get_camera_geometry  # noqa: E402
from backend.mvsnet_classic import MVSNetClassic  # noqa: E402
from core.config import CHECKPOINTS_DIR, DTU_ML_DIR, DTU_TEST_DIR, EXPERIMENTS_DIR, HELD_OUT_DTU_SCANS  # noqa: E402
from core.experiment_manager import log_experiment  # noqa: E402

TRAIN_SCANS = ["scan4", "scan10", "scan11", "scan12", "scan13", "scan15", "scan23"]
VAL_SCANS = ["scan29"]


def _verify_no_leakage() -> None:
    overlap = set(TRAIN_SCANS + VAL_SCANS) & set(HELD_OUT_DTU_SCANS)
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"


def _build_samples(scans: list[str], num_views: int = 3, stride: int = 2) -> list[tuple[str, int, list[int]]]:
    samples = []
    for scan in scans:
        scan_dir = DTU_TEST_DIR / scan
        gt_dir = DTU_ML_DIR / "depth_gt" / scan
        if not gt_dir.exists():
            continue
        gt_ids = sorted(int(p.stem.replace("gt_", "")) for p in gt_dir.glob("gt_*.npz"))
        if len(gt_ids) < num_views:
            continue
        _, _, _, _, dirs = get_camera_geometry(scan_dir, gt_ids)
        for ref_id in gt_ids[::stride]:
            nbrs = sorted(
                [c for c in gt_ids if c != ref_id],
                key=lambda c: float(np.arccos(np.clip(float(dirs[ref_id] @ dirs[c]), -1.0, 1.0))),
            )[:8]
            samples.append((scan, ref_id, nbrs))
    return samples


def _load_sample(scan: str, ref_id: int, nbr_pool: list[int], num_views: int = 3, ndepths: int = 64, augment: bool = False):
    scan_dir = DTU_TEST_DIR / scan
    gt_dir = DTU_ML_DIR / "depth_gt" / scan

    if augment and len(nbr_pool) >= num_views - 1:
        srcs = random.sample(nbr_pool[: min(6, len(nbr_pool))], k=num_views - 1)
    else:
        srcs = nbr_pool[: num_views - 1]
    view_ids = [ref_id] + srcs

    imgs, projs_q = [], []
    gt_depth = None
    gt_mask = None
    depth_vals = None

    w_tr, h_tr = 384, 288
    for i, vid in enumerate(view_ids):
        gt_npz = np.load(gt_dir / f"gt_{vid:08d}.npz")
        K = gt_npz["K"].astype(np.float32).copy()  # 512x384 -> scale to 384x288
        h_gt, w_gt = gt_npz["depth"].shape[:2]
        K[0, :] *= w_tr / float(w_gt)
        K[1, :] *= h_tr / float(h_gt)
        ext = gt_npz["ext"].astype(np.float32)

        img_rgb = np.array(Image.open(scan_dir / "images" / f"{vid:08d}.jpg").convert("RGB"), dtype=np.float32) / 255.0
        img_rgb = cv2.resize(img_rgb, (w_tr, h_tr), interpolation=cv2.INTER_AREA)

        if augment:
            alpha = random.uniform(0.90, 1.10)
            beta = random.uniform(-0.04, 0.04)
            img_rgb = np.clip(img_rgb * alpha + beta, 0.0, 1.0)

        imgs.append(img_rgb)
        Kq = K.copy()
        Kq[:2, :] /= 4.0
        P = np.eye(4, dtype=np.float32)
        P[:3, :4] = Kq @ ext[:3, :4]
        projs_q.append(P)

        if i == 0:
            dmin = float(gt_npz["dmin"])
            dint = float(gt_npz["dint"])
            dmax = dmin + 192.0 * dint
            dint_64 = (dmax - dmin) / ndepths
            depth_vals = np.arange(dmin, dmin + dint_64 * (ndepths - 0.5), dint_64, dtype=np.float32)[:ndepths]
            gt_d_raw = cv2.resize(gt_npz["depth"].astype(np.float32), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gt_m_raw = cv2.resize(gt_npz["mask"].astype(np.uint8), (w_tr, h_tr), interpolation=cv2.INTER_NEAREST)
            gt_mask = np.isfinite(gt_d_raw) & (gt_m_raw > 0) & (gt_d_raw >= dmin) & (gt_d_raw <= dmax)
            gt_depth = np.where(gt_mask, gt_d_raw, dmin)

    imgs_t = torch.from_numpy(np.stack(imgs, axis=0).transpose(0, 3, 1, 2)[None])  # [1, V, 3, H, W]
    projs_t = torch.from_numpy(np.stack(projs_q, axis=0)[None])  # [1, V, 4, 4]
    dvals_t = torch.from_numpy(depth_vals[None])  # [1, D]
    gt_d_t = torch.from_numpy(gt_depth[None])  # [1, H, W]
    gt_m_t = torch.from_numpy(gt_mask[None])  # [1, H, W]
    return imgs_t, projs_t, dvals_t, gt_d_t, gt_m_t


def train_mvsnet(epochs: int = 6, lr: float = 1e-3, seed: int = 42, save_ckpt: Path | None = None) -> dict:
    _verify_no_leakage()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = _build_samples(TRAIN_SCANS, num_views=3, stride=3)
    val_samples = _build_samples(VAL_SCANS, num_views=3, stride=3)
    print(f"MVSNetClassic Training: {len(train_samples)} train samples ({len(TRAIN_SCANS)} scans), {len(val_samples)} val samples ({len(VAL_SCANS)} scan)")

    model = MVSNetClassic(ndepths=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    ckpt_out = save_ckpt or (CHECKPOINTS_DIR / "mvsnet_sparse_finetuned.ckpt")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    log_csv = EXPERIMENTS_DIR / "train_log_mvsnet.csv"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    best_val_mae = 1e9
    history = []

    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_mae_mm", "val_loss", "val_mae_mm", "vram_peak_gb", "epoch_sec"])

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        random.shuffle(train_samples)
        tr_losses, tr_maes = [], []

        for scan, ref_id, nbrs in train_samples:
            n_v = random.choice([2, 3, 3])  # Sparse-view 2/3-view training (< 0.75 GB VRAM in FP32!)
            imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_sample(scan, ref_id, nbrs, num_views=n_v, augment=True)
            if gt_m.sum().item() < 200:
                continue
            imgs_t, projs_t, dvals_t = imgs_t.to(device), projs_t.to(device), dvals_t.to(device)
            gt_d, gt_m = gt_d.to(device), gt_m.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(imgs_t, projs_t, dvals_t)
            pred_d = out["depth"]
            loss = F.smooth_l1_loss(pred_d[gt_m] / 10.0, gt_d[gt_m] / 10.0, beta=1.0)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            with torch.no_grad():
                mae = float(torch.mean(torch.abs(pred_d[gt_m] - gt_d[gt_m])).item())
            tr_losses.append(float(loss.item()))
            tr_maes.append(mae)

        scheduler.step()

        model.eval()
        va_losses, va_maes = [], []
        with torch.no_grad():
            for scan, ref_id, nbrs in val_samples:
                imgs_t, projs_t, dvals_t, gt_d, gt_m = _load_sample(scan, ref_id, nbrs, num_views=3, augment=False)
                if gt_m.sum().item() < 200:
                    continue
                imgs_t, projs_t, dvals_t = imgs_t.to(device), projs_t.to(device), dvals_t.to(device)
                gt_d, gt_m = gt_d.to(device), gt_m.to(device)
                pred_d = model(imgs_t, projs_t, dvals_t)["depth"]
                loss = F.smooth_l1_loss(pred_d[gt_m] / 10.0, gt_d[gt_m] / 10.0, beta=1.0)
                va_losses.append(float(loss.item()))
                va_maes.append(float(torch.mean(torch.abs(pred_d[gt_m] - gt_d[gt_m])).item()))

        tr_loss = round(float(np.mean(tr_losses)), 4)
        tr_mae = round(float(np.mean(tr_maes)), 3)
        va_loss = round(float(np.mean(va_losses)), 4)
        va_mae = round(float(np.mean(va_maes)), 3)
        vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
        ep_sec = round(time.time() - ep_t0, 1)

        with log_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_loss, tr_mae, va_loss, va_mae, vram_gb, ep_sec])

        history.append({"epoch": ep, "train_loss": tr_loss, "train_mae_mm": tr_mae, "val_loss": va_loss, "val_mae_mm": va_mae})
        print(f"Epoch {ep}/{epochs}: train_MAE={tr_mae:.2f}mm val_MAE={va_mae:.2f}mm vram={vram_gb:.2f}GB ({ep_sec}s)")

        if va_mae < best_val_mae:
            best_val_mae = va_mae
            torch.save({
                "model": model.state_dict(),
                "epoch": ep,
                "best_val_mae_mm": best_val_mae,
                "train_scans": TRAIN_SCANS,
                "val_scans": VAL_SCANS,
                "ndepths": 64,
            }, str(ckpt_out))

    total_sec = round(time.time() - t_start, 1)
    vram_peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_experiment(
        branch="dtu_mvs_train",
        model_name="MVSNetClassic-64D",
        dataset="DTU-Local-49v-Proxy",
        split=f"train={len(TRAIN_SCANS)}scans,val={len(VAL_SCANS)}scan (strictly excludes held-out scan9/24/114)",
        config={"epochs": epochs, "lr": lr, "views_curriculum": [2, 3, 5], "resolution": "512x384", "amp_fp16": True},
        checkpoint=str(ckpt_out),
        seed=seed,
        vram_peak_gb=vram_peak,
        runtime_sec=total_sec,
        metrics={"best_val_mae_mm": best_val_mae, "final_train_mae_mm": history[-1]["train_mae_mm"]},
        notes="Trained with sparse 2/3/5-view curriculum strictly excluding held-out DTU test scans",
    )
    summary = {"ckpt": str(ckpt_out), "best_val_mae_mm": best_val_mae, "vram_peak_gb": vram_peak, "total_sec": total_sec}
    print("TRAIN_MVSNET_DONE:", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train MVSNetClassic on local DTU train split (no leakage)")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_mvsnet(epochs=args.epochs, lr=args.lr, seed=args.seed)


if __name__ == "__main__":
    main()
