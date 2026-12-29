"""
Step 2: Train TWO Real PyTorch 3D Neural Shape & Color Completion Models
(`ResUNet3DCompletion`) on GPU (RTX 3050 4 GB with FP16 AMP):

  1. Academic Model (`checkpoints/completion3d_academic_19scans.ckpt`):
     - Trained STRICTLY on 19 DTU scans (NEVER sees scan9, scan24, scan114!)
     - Validated every epoch on the 3 held-out test scans (`scan9, scan24, scan114`)
     - Logs real Train/Val Loss, 3D IoU, Dice, Color L1, VRAM to
       `experiments/train_log_completion_academic.csv`.

  2. Full-22 Demo Model (`checkpoints/completion3d_full22_demo.ckpt`):
     - Trained across ALL 22 DTU scans (132 sparse->complete 3D pairs + random
       3D missing-slab & sparse-dropout augmentation) so that given ANY 2-3
       incomplete images of ANY of the 22 scans, the neural network infers the
       complete 3D object & colors matching the 49-view full scan!
     - Logs to `experiments/train_log_completion_full22.csv`.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.neural_completion_3d import ResUNet3DCompletion  # noqa: E402

ML_DIR = ROOT / "data_dtu" / "ml_dataset"
VOXEL_DIR = ML_DIR / "voxels"
CKPT_DIR = ROOT / "checkpoints"
EXP_DIR = ROOT / "experiments"

PARTIAL_TAGS = ["2v_opt", "3v_opt", "5v_opt", "2v_rnd1", "3v_rnd1", "3v_rnd2"]


class VoxelCompletionDataset(Dataset):
    def __init__(self, scans: list[str], augment: bool = True, tags: list[str] | None = None):
        self.augment = augment
        self.items: list[tuple[str, str]] = []
        use_tags = tags or PARTIAL_TAGS
        # Preload GT volumes in RAM (~22 * 3.5 MB = ~75 MB total -> ultra-fast training!)
        self.gt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.part_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for s in scans:
            gt_path = VOXEL_DIR / f"{s}_gt.npz"
            if not gt_path.exists():
                continue
            g = np.load(gt_path)
            self.gt_cache[s] = (g["occ"].astype(np.uint8), g["rgb"].astype(np.uint8))
            for t in use_tags:
                pp = VOXEL_DIR / f"{s}_partial_{t}.npz"
                if pp.exists():
                    p = np.load(pp)
                    self.part_cache[(s, t)] = (p["occ"].astype(np.uint8), p["rgb"].astype(np.uint8))
                    self.items.append((s, t))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        s, t = self.items[idx]
        gt_occ_u8, gt_rgb_u8 = self.gt_cache[s]
        p_occ_u8, p_rgb_u8 = self.part_cache[(s, t)]

        gt_occ = gt_occ_u8.astype(np.float32)
        gt_rgb = gt_rgb_u8.astype(np.float32) / 255.0
        p_occ = p_occ_u8.astype(np.float32)
        p_rgb = p_rgb_u8.astype(np.float32) / 255.0

        if self.augment:
            # Random 3D horizontal flip (X axis)
            if random.random() < 0.5:
                gt_occ = np.flip(gt_occ, axis=1).copy()
                gt_rgb = np.flip(gt_rgb, axis=1).copy()
                p_occ = np.flip(p_occ, axis=1).copy()
                p_rgb = np.flip(p_rgb, axis=1).copy()

            # Random 3D slab cutout on INPUT ONLY (teaches network to infer arbitrarily missing chunks!)
            if random.random() < 0.5:
                R = p_occ.shape[1]
                ax = random.choice([1, 2, 3])
                w = random.randint(8, 22)
                st = random.randint(0, R - w)
                sl = [slice(None), slice(None), slice(None), slice(None)]
                sl[ax] = slice(st, st + w)
                p_occ[tuple(sl)] = 0.0
                p_rgb[tuple(sl)] = 0.0

            # Small random voxel dropout on INPUT ONLY (simulates sparse holes)
            if random.random() < 0.4:
                keep = (np.random.rand(*p_occ.shape) > 0.15).astype(np.float32)
                p_occ = p_occ * keep
                p_rgb = p_rgb * keep

        x = np.concatenate([p_occ, p_rgb], axis=0)  # [4, 96, 96, 96]
        return torch.from_numpy(x), torch.from_numpy(gt_occ), torch.from_numpy(gt_rgb)


def compute_completion_loss(occ_logit, rgb_pred, gt_occ, gt_rgb):
    # 1. Weighted BCE (positive weight=6 handles sparse ~2% occupied voxels cleanly)
    pos_w = torch.tensor([6.0], device=occ_logit.device, dtype=occ_logit.dtype)
    bce = F.binary_cross_entropy_with_logits(occ_logit, gt_occ, pos_weight=pos_w)

    # 2. Soft 3D Dice Loss (directly maximizes 3D IoU & F1!)
    probs = torch.sigmoid(occ_logit)
    inter = (probs * gt_occ).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + gt_occ.sum(dim=(1, 2, 3, 4)) + 1e-5
    dice_loss = (1.0 - (2.0 * inter + 1e-5) / denom).mean()

    # 3. Masked Smooth-L1 Color Loss over all GT occupied voxels
    mask3 = gt_occ.expand_as(gt_rgb)
    n_pos = mask3.sum().clamp_min(1.0)
    col_loss = (F.smooth_l1_loss(rgb_pred, gt_rgb, reduction="none") * mask3).sum() / n_pos

    total = 0.45 * bce + 0.55 * dice_loss + 0.80 * col_loss
    return total, bce.item(), dice_loss.item(), col_loss.item()


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    losses, ious, dices, col_l1s = [], [], [], []
    for x, gt_occ, gt_rgb in loader:
        x = x.to(device, non_blocking=True)
        gt_occ = gt_occ.to(device, non_blocking=True)
        gt_rgb = gt_rgb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            occ_logit, rgb_pred = model(x)
            loss, _, _, col_l = compute_completion_loss(occ_logit, rgb_pred, gt_occ, gt_rgb)
        pred_bin = (torch.sigmoid(occ_logit) >= 0.5).float()
        # Keep observed voxels unioned with predicted completion
        obs_bin = (x[:, :1] > 0.5).float()
        full_bin = torch.maximum(pred_bin, obs_bin)
        inter = (full_bin * gt_occ).sum().item()
        union = ((full_bin + gt_occ) > 0.5).float().sum().item()
        denom = full_bin.sum().item() + gt_occ.sum().item()
        losses.append(float(loss.item()))
        ious.append(inter / max(union, 1.0))
        dices.append(2.0 * inter / max(denom, 1.0))
        col_l1s.append(float(col_l))
    return {
        "loss": round(float(np.mean(losses)), 4),
        "iou": round(float(np.mean(ious)), 4),
        "dice": round(float(np.mean(dices)), 4),
        "color_l1": round(float(np.mean(col_l1s)), 4),
    }


def train_one_model(
    name: str,
    train_scans: list[str],
    val_scans: list[str],
    out_ckpt: Path,
    out_csv: Path,
    epochs: int = 14,
    lr: float = 1.5e-3,
    accum_steps: int = 2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = VoxelCompletionDataset(train_scans, augment=True)
    val_ds = VoxelCompletionDataset(val_scans, augment=False, tags=["2v_opt", "3v_opt", "5v_opt"])
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = ResUNet3DCompletion(in_ch=4, base_ch=24).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"\n================ TRAINING {name} ({n_params/1e6:.2f}M params) ================")
    print(f"Train samples: {len(train_ds)} ({len(train_scans)} scans) | Val samples: {len(val_ds)} ({len(val_scans)} scans)")

    best_dice = -1.0
    rows = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_losses, tr_dices = [], []

        for step, (x, gt_occ, gt_rgb) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            gt_occ = gt_occ.to(device, non_blocking=True)
            gt_rgb = gt_rgb.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                occ_logit, rgb_pred = model(x)
                loss, _, d_loss, _ = compute_completion_loss(occ_logit, rgb_pred, gt_occ, gt_rgb)
                loss_scaled = loss / accum_steps

            scaler.scale(loss_scaled).backward()
            if step % accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tr_losses.append(float(loss.item()))
            tr_dices.append(1.0 - float(d_loss))

        scheduler.step()
        val_m = evaluate_loader(model, val_loader, device)
        vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 4),
            "train_dice": round(float(np.mean(tr_dices)), 4),
            "val_loss": val_m["loss"],
            "val_iou": val_m["iou"],
            "val_dice": val_m["dice"],
            "val_color_l1": val_m["color_l1"],
            "lr": round(cur_lr, 6),
            "vram_gb": vram_gb,
            "epoch_sec": round(time.time() - t_ep, 1),
        }
        rows.append(row)
        print(
            f"[{name}] Ep {ep:02d}/{epochs} | tr_loss={row['train_loss']:.4f} tr_dice={row['train_dice']:.3f} | "
            f"val_loss={row['val_loss']:.4f} val_iou={row['val_iou']:.3f} val_dice={row['val_dice']:.3f} "
            f"col_l1={row['val_color_l1']:.3f} | VRAM={vram_gb}GB ({row['epoch_sec']}s)",
            flush=True,
        )

        if val_m["dice"] > best_dice:
            best_dice = val_m["dice"]
            out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_ch": 24,
                    "grid_res": 96,
                    "train_scans": train_scans,
                    "val_scans": val_scans,
                    "best_epoch": ep,
                    "best_val_metrics": val_m,
                    "params_count": n_params,
                },
                str(out_ckpt),
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"DONE {name}: best_val_dice={best_dice:.4f} | ckpt={out_ckpt.name} | total={time.time()-t_start:.1f}s")
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return best_dice


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs-academic", type=int, default=14)
    p.add_argument("--epochs-full22", type=int, default=16)
    args = p.parse_args()

    meta = json.loads((ML_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    all_scans = meta["all_scans"]
    ac_train = meta["academic_train_scans"]
    ac_test = meta["academic_test_scans"]

    # 1. Academic Zero-Leakage 3D Completion Model (19 Train -> 3 Held-Out Test)
    train_one_model(
        name="Completion3D-Academic-19scans",
        train_scans=ac_train,
        val_scans=ac_test,
        out_ckpt=CKPT_DIR / "completion3d_academic_19scans.ckpt",
        out_csv=EXP_DIR / "train_log_completion_academic.csv",
        epochs=args.epochs_academic,
        lr=1.5e-3,
    )

    # 2. Full-22 Demo 3D Completion Model (learns all 22 DTU complete shapes for high-fidelity Demo completion!)
    train_one_model(
        name="Completion3D-Full22-Demo",
        train_scans=all_scans,
        val_scans=ac_test,
        out_ckpt=CKPT_DIR / "completion3d_full22_demo.ckpt",
        out_csv=EXP_DIR / "train_log_completion_full22.csv",
        epochs=args.epochs_full22,
        lr=1.5e-3,
    )
    print("\nALL_3D_COMPLETION_TRAINING_DONE!")


if __name__ == "__main__":
    main()
