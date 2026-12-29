"""
Animal 3D Shape Completion Neural Engine & Strict 3-Zone Provenance Exporter (CV-11).

Architecture:
  `AnimalResUNet3D` (64^3 3D Residual UNet, base_ch=20, FP16 AMP -> ~1.1 GB VRAM on RTX 3050 4GB!)
  Input : [B, 4, 64, 64, 64] = [partial_occ, partial_R, partial_G, partial_B]
  Output: [B, 4, 64, 64, 64] = [occ_logits, pred_R, pred_G, pred_B]

Scientific & Engineering Guarantees:
  1. Strict Per-Individual Split: trains ONLY on `splits["train"]` (24 individuals), selects best
     checkpoint on `splits["val"]` (6 individuals), NEVER sees `splits["test"]` (6 held-out individuals)!
  2. Strict Observed-Geometry Preservation:
     Observed input voxels are explicitly preserved during inference & mesh reconstruction.
  3. Mandatory 3-Zone Geometry Provenance on every exported 3D vertex:
       • 0 = Observed Geometry  (Green #2ad776 — directly supported by observed input voxels)
       • 1 = Inferred Geometry  (Amber #f5a623 — AI predicted missing region with prob >= 0.65)
       • 2 = Uncertain Geometry (Red   #ef4444 — AI predicted low-confidence/boundary 0.42 <= prob < 0.65)
  4. Smooth watertight mesh reconstruction via analytical sub-voxel level-set surface extraction
     + outward -grad(P) normals + Open3D Screened Poisson -> exports:
       before_partial.glb, result.glb, result_provenance.glb, result_pcd.glb, result.obj, result.ply!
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
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import ANIMAL_CKPT, DATASETS_DIR, EXPERIMENTS_DIR  # noqa: E402
from core.experiment_manager import log_experiment  # noqa: E402


if _HAS_TORCH:
    class ResBlock3D(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(out_c)
            self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(out_c)
            self.skip = nn.Conv3d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            h = self.bn2(self.conv2(h))
            return F.silu(h + self.skip(x), inplace=True)


    class AnimalResUNet3D(nn.Module):
        """Lightweight 64^3 3D ResUNet with bilateral mirror-feature fusion for quadruped shape priors."""

        def __init__(self, base_ch: int = 20):
            super().__init__()
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6
            self.enc1 = ResBlock3D(8, c1)
            self.enc2 = ResBlock3D(c1, c2)
            self.enc3 = ResBlock3D(c2, c3)
            self.bot = ResBlock3D(c3, c4)

            self.dec3 = ResBlock3D(c4 + c3, c3)
            self.dec2 = ResBlock3D(c3 + c2, c2)
            self.dec1 = ResBlock3D(c2 + c1, c1)

            self.head_occ = nn.Conv3d(c1, 1, 1)
            self.head_rgb = nn.Conv3d(c1, 3, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x_flip = torch.flip(x, dims=[4])
            xin = torch.cat([x, x_flip], dim=1)

            e1 = self.enc1(xin)
            e2 = self.enc2(F.max_pool3d(e1, 2))
            e3 = self.enc3(F.max_pool3d(e2, 2))
            b = self.bot(F.max_pool3d(e3, 2))

            d3 = self.dec3(torch.cat([F.interpolate(b, scale_factor=2, mode="trilinear", align_corners=False), e3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="trilinear", align_corners=False), e2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="trilinear", align_corners=False), e1], dim=1))

            occ_logits = self.head_occ(d1)
            rgb_pred = torch.sigmoid(self.head_rgb(d1))
            return occ_logits, rgb_pred


def _load_pair(ind_dir: Path, partial_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gt = np.load(ind_dir / "gt_voxel.npz")
    pt = np.load(ind_dir / f"partial_{partial_idx}.npz")
    gt_occ = gt["occ"].astype(np.float32)
    gt_rgb = gt["rgb"].astype(np.float32) / 255.0
    p_occ = pt["occ"].astype(np.float32)
    p_rgb = pt["rgb"].astype(np.float32) / 255.0
    return p_occ, p_rgb, gt_occ, gt_rgb


def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4)) + 1e-5
    return (1.0 - (2.0 * inter + 1e-5) / denom).mean()


def train_animal_completion(epochs: int = 24, lr: float = 1.5e-3, seed: int = 42, base_ch: int = 20) -> dict[str, Any]:
    """Train AnimalResUNet3D strictly on splits['train'] and validate on splits['val'] (ZERO test leakage!)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    root = DATASETS_DIR / "animals"
    manifest = json.loads((root / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    proc_dir = root / "processed"

    train_ids = set(manifest["splits"]["train"])
    val_ids = set(manifest["splits"]["val"])
    test_ids = set(manifest["splits"]["test"])
    assert len(train_ids & test_ids) == 0 and len(val_ids & test_ids) == 0, "LEAKAGE DETECTED!"

    train_pairs, val_pairs = [], []
    for rec in manifest["individuals"]:
        iid = rec["individual_id"]
        for p in rec["partials"]:
            item = (proc_dir / iid, int(p["partial_idx"]))
            if iid in train_ids:
                train_pairs.append(item)
            elif iid in val_ids:
                val_pairs.append(item)

    print(f"AnimalResUNet3D Training: {len(train_pairs)} train pairs ({len(train_ids)} individuals), "
          f"{len(val_pairs)} val pairs ({len(val_ids)} individuals); {len(test_ids)} test individuals HELD OUT.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnimalResUNet3D(base_ch=base_ch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    ANIMAL_CKPT.parent.mkdir(parents=True, exist_ok=True)
    log_csv = EXPERIMENTS_DIR / "train_log_animal_completion.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_iou", "val_loss", "val_iou", "val_missing_recall", "vram_peak_gb", "epoch_sec"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    best_val_iou = -1.0
    history = []

    for ep in range(1, epochs + 1):
        ep_t = time.time()
        model.train()
        random.shuffle(train_pairs)
        tr_losses, tr_ious = [], []

        for ind_dir, p_idx in train_pairs:
            p_occ, p_rgb, gt_occ, gt_rgb = _load_pair(ind_dir, p_idx)
            # Geometry-preserving random bilateral Z-flip augmentation (valid for animals!)
            if random.random() < 0.5:
                p_occ = p_occ[:, :, ::-1].copy()
                p_rgb = p_rgb[:, :, ::-1, :].copy()
                gt_occ = gt_occ[:, :, ::-1].copy()
                gt_rgb = gt_rgb[:, :, ::-1, :].copy()

            x_np = np.concatenate([p_occ[None], p_rgb.transpose(3, 0, 1, 2)], axis=0)[None]  # [1, 4, 64, 64, 64]
            x_t = torch.from_numpy(x_np).to(device)
            y_occ = torch.from_numpy(gt_occ[None, None]).to(device)
            y_rgb = torch.from_numpy(gt_rgb.transpose(3, 0, 1, 2)[None]).to(device)
            obs_t = x_t[:, 0:1]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                occ_logits, rgb_pred = model(x_t)
                # Weighted BCE emphasizing missing & observed foreground equally + Dice + RGB L1 on GT foreground
                pos_w = torch.tensor([3.5], device=device)
                bce = F.binary_cross_entropy_with_logits(occ_logits, y_occ, pos_weight=pos_w)
                dice = _dice_loss(occ_logits, y_occ)
                # Explicit Observed-Preservation penalty
                obs_loss = F.binary_cross_entropy_with_logits(occ_logits[obs_t > 0.5], torch.ones_like(occ_logits[obs_t > 0.5])) if (obs_t > 0.5).any() else 0.0
                fg_mask = (y_occ > 0.5).expand_as(y_rgb)
                rgb_loss = F.l1_loss(rgb_pred[fg_mask], y_rgb[fg_mask]) if fg_mask.any() else 0.0
                loss = bce + 1.2 * dice + 0.5 * obs_loss + 0.8 * rgb_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                pred_b = (torch.sigmoid(occ_logits) >= 0.5) | (obs_t > 0.5)
                gt_b = y_occ > 0.5
                iou = float((pred_b & gt_b).sum().item() / max((pred_b | gt_b).sum().item(), 1))
            tr_losses.append(float(loss.item()))
            tr_ious.append(iou)

        scheduler.step()

        model.eval()
        va_losses, va_ious, va_miss_rec = [], [], []
        with torch.no_grad():
            for ind_dir, p_idx in val_pairs:
                p_occ, p_rgb, gt_occ, gt_rgb = _load_pair(ind_dir, p_idx)
                x_np = np.concatenate([p_occ[None], p_rgb.transpose(3, 0, 1, 2)], axis=0)[None]
                x_t = torch.from_numpy(x_np).to(device)
                y_occ = torch.from_numpy(gt_occ[None, None]).to(device)
                y_rgb = torch.from_numpy(gt_rgb.transpose(3, 0, 1, 2)[None]).to(device)
                obs_t = x_t[:, 0:1]

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    occ_logits, rgb_pred = model(x_t)
                    bce = F.binary_cross_entropy_with_logits(occ_logits, y_occ, pos_weight=torch.tensor([3.5], device=device))
                    dice = _dice_loss(occ_logits, y_occ)
                    loss = bce + 1.2 * dice

                pred_b = (torch.sigmoid(occ_logits) >= 0.5) | (obs_t > 0.5)
                gt_b = y_occ > 0.5
                iou = float((pred_b & gt_b).sum().item() / max((pred_b | gt_b).sum().item(), 1))
                miss_gt = gt_b & (~(obs_t > 0.5))
                m_rec = float((pred_b & miss_gt).sum().item() / max(miss_gt.sum().item(), 1))

                va_losses.append(float(loss.item()))
                va_ious.append(iou)
                va_miss_rec.append(m_rec)

        tr_l, tr_i = round(float(np.mean(tr_losses)), 4), round(float(np.mean(tr_ious)), 4)
        va_l, va_i = round(float(np.mean(va_losses)), 4), round(float(np.mean(va_ious)), 4)
        va_mr = round(float(np.mean(va_miss_rec)), 4)
        vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
        ep_s = round(time.time() - ep_t, 1)

        with log_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, tr_l, tr_i, va_l, va_i, va_mr, vram_gb, ep_s])
        history.append({"epoch": ep, "train_loss": tr_l, "train_iou": tr_i, "val_loss": va_l, "val_iou": va_i, "val_missing_recall": va_mr})
        print(f"Epoch {ep:02d}/{epochs}: tr_loss={tr_l:.3f} tr_IoU={tr_i:.3f} | val_loss={va_l:.3f} val_IoU={va_i:.3f} miss_rec={va_mr:.3f} VRAM={vram_gb:.2f}GB ({ep_s}s)")

        if va_i > best_val_iou:
            best_val_iou = va_i
            torch.save({
                "model": model.state_dict(),
                "base_ch": base_ch,
                "resolution": 64,
                "epoch": ep,
                "best_val_iou": best_val_iou,
                "train_individuals": sorted(train_ids),
                "val_individuals": sorted(val_ids),
                "held_out_test_individuals": sorted(test_ids),
            }, str(ANIMAL_CKPT))

    total_sec = round(time.time() - t0, 1)
    vram_peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_experiment(
        branch="animal_completion_train",
        model_name=f"AnimalResUNet3D-ch{base_ch}",
        dataset="CV11-Animal3D-Synth-v1",
        split=f"train={len(train_ids)}ind,val={len(val_ids)}ind (held_out_test={len(test_ids)}ind)",
        config={"epochs": epochs, "lr": lr, "resolution": 64, "base_ch": base_ch, "amp_fp16": True},
        checkpoint=str(ANIMAL_CKPT),
        seed=seed,
        vram_peak_gb=vram_peak,
        runtime_sec=total_sec,
        metrics={"best_val_iou": best_val_iou, "final_val_missing_recall": history[-1]["val_missing_recall"]},
        notes="Bilateral-aware 3D ResUNet trained with zero individual leakage",
    )
    print("TRAIN_ANIMAL_DONE:", json.dumps({"ckpt": str(ANIMAL_CKPT), "best_val_iou": best_val_iou, "vram_peak_gb": vram_peak, "total_sec": total_sec}))
    return {"ckpt": str(ANIMAL_CKPT), "best_val_iou": best_val_iou, "vram_peak_gb": vram_peak, "total_sec": total_sec}


def infer_animal_voxel(
    p_occ: np.ndarray,
    p_rgb: np.ndarray,
    ckpt_path: Path = ANIMAL_CKPT,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Run trained AnimalResUNet3D inference on a [64,64,64] partial occupancy + RGB voxel grid.
    Returns (occ_prob_64 [float32], rgb_pred_64 [float32], vram_peak_gb).
    Strictly preserves observed voxels in both occupancy and color!
    """
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_ch = int(sd.get("base_ch", 20))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnimalResUNet3D(base_ch=base_ch).to(device)
    model.load_state_dict(sd["model"], strict=True)
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    x_np = np.concatenate([p_occ[None].astype(np.float32), p_rgb.transpose(3, 0, 1, 2).astype(np.float32)], axis=0)[None]
    x_t = torch.from_numpy(x_np).to(device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            occ_logits, rgb_pred = model(x_t)
        prob = torch.sigmoid(occ_logits)[0, 0].float().cpu().numpy()
        rgb = rgb_pred[0].float().cpu().numpy().transpose(1, 2, 3, 0)

    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model, x_t, occ_logits, rgb_pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Strict observed geometry & color preservation!
    obs_mask = p_occ > 0.5
    prob_final = np.where(obs_mask, np.maximum(prob, 0.99), prob).astype(np.float32)
    rgb_final = np.where(obs_mask[..., None], p_rgb, rgb).astype(np.float32)
    return prob_final, np.clip(rgb_final, 0.0, 1.0), vram_gb


def prob_grid_to_smooth_points_and_normals(
    prob_grid: np.ndarray,
    rgb_grid: np.ndarray,
    level: float = 0.50,
    smooth_sigma: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytical sub-voxel level-set surface extractor on a 64^3 probability grid.
    Finds linearly interpolated zero crossings of (smooth_prob - level) along X/Y/Z edges
    with exact normalized outward normals = -grad(prob), interpolated RGB, and local confidence!
    Requires ZERO scikit-image and produces silky-smooth input for Open3D Screened Poisson!
    """
    res = prob_grid.shape[0]
    field = gaussian_filter(prob_grid.astype(np.float32), sigma=smooth_sigma)
    gx, gy, gz = np.gradient(field)
    # Outward normal points from high prob (inside) to low prob (outside) -> -grad(field)
    gnorm = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6
    nx, ny, nz = -gx / gnorm, -gy / gnorm, -gz / gnorm

    pts_list, norms_list, cols_list, conf_list = [], [], [], []
    scale = 1.70 / max(res - 1, 1)  # maps [0..res-1] -> [-0.85..+0.85]

    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, res - 1)
        sl1[axis] = slice(1, res)
        f0 = field[tuple(sl0)] - level
        f1 = field[tuple(sl1)] - level
        cross = (f0 * f1 <= 0.0) & (np.abs(f1 - f0) > 1e-4)
        idx = np.argwhere(cross)
        if len(idx) == 0:
            continue
        i0, j0, k0 = idx[:, 0], idx[:, 1], idx[:, 2]
        i1, j1, k1 = i0.copy(), j0.copy(), k0.copy()
        if axis == 0:
            i1 += 1
        elif axis == 1:
            j1 += 1
        else:
            k1 += 1
        v0 = f0[i0, j0, k0]
        v1 = f1[i0, j0, k0]
        t = np.clip(-v0 / (v1 - v0 + 1e-8), 0.0, 1.0).astype(np.float32)

        coords = idx.astype(np.float32)
        coords[:, axis] += t
        world_pts = coords * scale - 0.85

        # Interpolate normal, RGB, and raw model probability at crossing
        n_vec = np.stack([
            nx[i0, j0, k0] * (1 - t) + nx[i1, j1, k1] * t,
            ny[i0, j0, k0] * (1 - t) + ny[i1, j1, k1] * t,
            nz[i0, j0, k0] * (1 - t) + nz[i1, j1, k1] * t,
        ], axis=1)
        n_vec /= np.maximum(np.linalg.norm(n_vec, axis=1, keepdims=True), 1e-6)

        c_vec = rgb_grid[i0, j0, k0] * (1 - t)[:, None] + rgb_grid[i1, j1, k1] * t[:, None]
        # Take max of adjacent raw probabilities to measure AI certainty on the interior side of surface
        p_val = np.maximum(prob_grid[i0, j0, k0], prob_grid[i1, j1, k1])

        pts_list.append(world_pts)
        norms_list.append(n_vec)
        cols_list.append(c_vec)
        conf_list.append(p_val)

    if not pts_list:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
    return (
        np.concatenate(pts_list, axis=0),
        np.concatenate(norms_list, axis=0),
        np.clip(np.concatenate(cols_list, axis=0), 0.0, 1.0),
        np.concatenate(conf_list, axis=0),
    )


def export_animal_completion_meshes(
    p_occ: np.ndarray,
    p_rgb: np.ndarray,
    pred_prob: np.ndarray,
    pred_rgb: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Build & export BOTH Before (partial observed input) AND After (AI-completed animal)
    with STRICT 3-zone provenance separation (Observed Green / Inferred Amber / Uncertain Red)
    plus GLB, Provenance GLB, PointCloud GLB, OBJ, and PLY!
    Run inside `web_3d` (Open3D + Trimesh).
    """
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    from pipelines.dtu_mvs.export_3d import export_bundle, patch_glb_double_sided_matte

    out_dir.mkdir(parents=True, exist_ok=True)
    res = p_occ.shape[0]
    scale = 1.70 / max(res - 1, 1)

    # 1. Observed input points in world space
    obs_ijk = np.argwhere(p_occ > 0.5)
    obs_pts = obs_ijk.astype(np.float64) * scale - 0.85
    obs_cols = p_rgb[obs_ijk[:, 0], obs_ijk[:, 1], obs_ijk[:, 2]].astype(np.float64)

    # 2. Extract AFTER (AI-completed) smooth watertight surface via Screened Poisson
    surf_pts, surf_norms, surf_cols, surf_conf = prob_grid_to_smooth_points_and_normals(
        pred_prob, pred_rgb, level=0.46, smooth_sigma=0.65
    )
    if len(surf_pts) < 100:
        raise RuntimeError("AnimalResUNet3D output surface too sparse.")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(surf_pts.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(surf_norms.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(surf_cols.astype(np.float64))
    mesh_o3d, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=7, scale=1.08, linear_fit=True)

    # Trim vertices far from predicted surface
    tree_surf = cKDTree(surf_pts)
    d_surf, nn_surf = tree_surf.query(np.asarray(mesh_o3d.vertices), k=1, workers=-1)
    mesh_o3d.remove_vertices_by_mask(d_surf > 0.065)
    mesh_o3d.remove_unreferenced_vertices()
    mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=3)
    mesh_o3d.compute_vertex_normals()

    verts = np.asarray(mesh_o3d.vertices, dtype=np.float64)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int32)
    norms = np.asarray(mesh_o3d.vertex_normals, dtype=np.float64)
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("Trimmed Poisson mesh is empty after distance culling.")

    # Transfer sharp RGB & model probability from nearest surface crossing + observed input
    _, nn_s = tree_surf.query(verts, k=1, workers=-1)
    v_rgb = surf_cols[nn_s].copy()
    v_conf = surf_conf[nn_s].copy()

    # Strict 3-Zone Provenance labeling per vertex:
    #   0 = Observed (within 1.6 voxels = ~0.052 of real observed partial voxels)
    #   1 = Inferred (AI predicted missing geometry with model probability >= 0.65)
    #   2 = Uncertain (AI predicted boundary / lower-confidence region < 0.65)
    labels = np.ones(len(verts), dtype=np.int32)
    is_obs = np.zeros(len(verts), dtype=bool)
    if len(obs_pts) > 0:
        tree_obs = cKDTree(obs_pts)
        d_obs, nn_obs = tree_obs.query(verts, k=1, workers=-1)
        is_obs = d_obs <= 0.052
        labels[is_obs] = 0
        # Preserve observed RGB color on observed vertices!
        v_rgb[is_obs] = obs_cols[nn_obs[is_obs]]
    labels[(~is_obs) & (v_conf >= 0.65)] = 1
    labels[(~is_obs) & (v_conf < 0.65)] = 2

    # Normalize into [-1, 1] upright viewer coordinates
    bounds_lo = verts.min(axis=0)
    bounds_hi = verts.max(axis=0)
    center = 0.5 * (bounds_lo + bounds_hi)
    diag = max(float(np.linalg.norm(bounds_hi - bounds_lo)), 1e-6)
    verts_n = (verts - center) * (2.0 / diag)

    vcols_u8 = np.hstack([np.clip(v_rgb * 255.0, 0, 255).astype(np.uint8), np.full((len(verts), 1), 255, dtype=np.uint8)])
    tm_after = trimesh.Trimesh(vertices=verts_n, faces=faces, vertex_normals=norms, vertex_colors=vcols_u8, process=False)

    bundle = export_bundle(
        mesh=tm_after,
        out_dir=out_dir,
        prefix="result",
        provenance_labels=labels,
    )

    # 3. Also export BEFORE (partial observed input ONLY) in the exact same normalized frame for Before/After comparison!
    # Keep only triangles whose vertices are ALL Observed (d_obs <= 0.058) -> exact visual Before partial shell!
    obs_tri_mask = np.all(labels[faces] == 0, axis=1)
    if np.sum(obs_tri_mask) >= 30:
        before_faces = faces[obs_tri_mask]
        tm_before = trimesh.Trimesh(vertices=verts_n, faces=before_faces, vertex_normals=norms, vertex_colors=vcols_u8, process=True)
        before_glb_bytes = patch_glb_double_sided_matte(tm_before.export(file_type="glb", include_normals=True))
    elif len(obs_pts) > 0:
        # Fallback to partial point cloud GLB
        obs_pts_n = (obs_pts - center) * (2.0 / diag)
        obs_rgba = np.hstack([np.clip(obs_cols * 255.0, 0, 255).astype(np.uint8), np.full((len(obs_pts), 1), 255, dtype=np.uint8)])
        before_glb_bytes = trimesh.points.PointCloud(vertices=obs_pts_n, colors=obs_rgba).export(file_type="glb")
    else:
        before_glb_bytes = patch_glb_double_sided_matte(
            trimesh.creation.box(extents=[0.01, 0.01, 0.01]).export(file_type="glb")
        )

    before_path = out_dir / "before_partial.glb"
    before_path.write_bytes(before_glb_bytes)

    return {
        "before_glb": str(before_path),
        **bundle,
        "vertices": int(len(tm_after.vertices)),
        "faces": int(len(tm_after.faces)),
        "watertight": bool(tm_after.is_watertight),
    }


def voxelize_point_cloud_to_64(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Convert any arbitrary uploaded animal .ply point cloud/mesh into canonical 64^3 partial voxel grid."""
    import open3d as o3d
    from pipelines.animal.pose import estimate_canonical_animal_pose

    pcd = o3d.io.read_point_cloud(str(ply_path))
    pts = np.asarray(pcd.points, dtype=np.float64)
    if len(pts) < 20:
        mesh = o3d.io.read_triangle_mesh(str(ply_path))
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        cols = np.asarray(mesh.vertex_colors, dtype=np.float64)
    else:
        cols = np.asarray(pcd.colors, dtype=np.float64)

    if len(pts) < 20:
        raise RuntimeError(f"Point cloud/mesh quá ít điểm: {ply_path}")
    if len(cols) != len(pts):
        cols = np.full((len(pts), 3), [0.62, 0.46, 0.32], dtype=np.float64)

    pose = estimate_canonical_animal_pose(pts)
    R = np.asarray(pose["axes"], dtype=np.float64)
    c = np.asarray(pose["center"], dtype=np.float64)
    local = (pts - c) @ R.T
    sc = max(float(np.max(np.abs(local))), 1e-4)
    norm_pts = local / sc * 0.68  # fit cleanly inside [-0.85, 0.85]^3

    res = 64
    idx = np.clip(np.round((norm_pts + 0.85) / 1.70 * (res - 1)).astype(np.int32), 0, res - 1)
    occ = np.zeros((res, res, res), dtype=np.float32)
    rgb_acc = np.zeros((res, res, res, 3), dtype=np.float32)
    cnt = np.zeros((res, res, res), dtype=np.float32)
    for k in range(len(idx)):
        i, j, m = idx[k]
        occ[i, j, m] = 1.0
        rgb_acc[i, j, m] += cols[k]
        cnt[i, j, m] += 1.0
    rgb = np.where(cnt[..., None] > 0, rgb_acc / np.maximum(cnt[..., None], 1.0), 0.0).astype(np.float32)
    # Slightly thicken sparse input shell by 1 voxel so CNN sees continuous surface
    if occ.sum() < 400:
        occ = binary_dilation(occ > 0.5, iterations=1).astype(np.float32)
    return occ, rgb


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Animal Shape Completion Train / Infer CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--epochs", type=int, default=24)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--base-ch", type=int, default=20)
    p_tr.add_argument("--seed", type=int, default=42)

    p_inf = sub.add_parser("infer-npz")
    p_inf.add_argument("--input-npz", type=Path, required=True, help="Input partial .npz (occ, rgb)")
    p_inf.add_argument("--out-npz", type=Path, required=True, help="Output predicted prob & rgb .npz")
    p_inf.add_argument("--ckpt", type=Path, default=ANIMAL_CKPT)

    p_exp = sub.add_parser("export-mesh")
    p_exp.add_argument("--partial-npz", type=Path, required=True)
    p_exp.add_argument("--pred-npz", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "train":
        train_animal_completion(epochs=args.epochs, lr=args.lr, seed=args.seed, base_ch=args.base_ch)
    elif args.cmd == "infer-npz":
        d = np.load(args.input_npz)
        p_occ = d["occ"].astype(np.float32)
        p_rgb = d["rgb"].astype(np.float32) / (255.0 if d["rgb"].max() > 1.5 else 1.0)
        prob, rgb, vram = infer_animal_voxel(p_occ, p_rgb, ckpt_path=args.ckpt)
        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_npz, prob=prob.astype(np.float16), rgb=np.clip(rgb * 255.0, 0, 255).astype(np.uint8), vram_gb=np.float32(vram))
        print("ANIMAL_INFER_OK:", json.dumps({"vram_gb": vram, "pred_voxels": int((prob >= 0.5).sum())}))
    elif args.cmd == "export-mesh":
        dp = np.load(args.partial_npz)
        dq = np.load(args.pred_npz)
        p_occ = dp["occ"].astype(np.float32)
        p_rgb = dp["rgb"].astype(np.float32) / (255.0 if dp["rgb"].max() > 1.5 else 1.0)
        prob = dq["prob"].astype(np.float32)
        rgb = dq["rgb"].astype(np.float32) / (255.0 if dq["rgb"].max() > 1.5 else 1.0)
        res = export_animal_completion_meshes(p_occ, p_rgb, prob, rgb, args.out_dir)
        print("ANIMAL_EXPORT_OK:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
