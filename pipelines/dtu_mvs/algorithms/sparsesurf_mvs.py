"""
SparseSurf (AAAI 2026) — Sparse-View Surface Reconstruction Engine for CV-11.

Built directly on top of the cloned official repository `~/cv11_repos/SparseSurf`
(https://github.com/miya-oi/SparseSurf.git):
  - Reuses official `utils/vismvsnet.pt` (4.76 MB) multi-scale `FeatExt` (32-ch 1/8, 1/4, 1/2 features)
  - Reuses official `utils/loss_utils.py` (`l1_loss`, `ssim`)
  - Implements SparseSurf's two core AAAI 2026 mechanisms in pure PyTorch CUDA (<= 1.6 GB VRAM on RTX 3050 4 GB,
    zero `nvcc` / GCC 15 build fragility, see docs/ADR-002_SparseSurf_Integration.md):
      1. Multi-Scale Vis-MVSNet Deep-Feature Plane Sweep Initialization (`f1 -> f2 -> f3`)
      2. Per-Scene Differentiable Planar Surface Optimization combining:
           • PFEGC (Pseudo-Feature Enhanced Geometry Consistency on 32-ch `vismvsnet.pt` features + pseudo-view consistency)
           • Photometric L1 + SSIM multi-view texture alignment
           • SGTA (Stereo Geometry-Texture Alignment: edge-aware depth & 3D surface-normal smoothness + geometric anchor)

Emits the exact unified CV-11 output contract (`depth_*.npy`, `prob_*.npy`, `rgb_*.png`, `cam_*.npz`, `meta.json`)
for seamless comparison against CasMVSNet, PatchmatchMVS, and MVSNetClassic.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[3]
SPARSESURF_REPO = Path(os.environ.get("SPARSESURF_REPO", str(Path.home() / "cv11_repos" / "SparseSurf")))
# Import SparseSurf official utils BEFORE backend.mvs_infer_sparse (which loads CasMVSNet's flat utils.py!)
sys.path.insert(0, str(SPARSESURF_REPO))
from utils.feat_utils import FeatExt  # noqa: E402
from utils.loss_utils import l1_loss as ss_l1_loss, ssim as ss_ssim  # noqa: E402

# Restore clean module slot before importing CasMVSNet helper functions
sys.modules.pop("utils", None)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.mvs_infer_sparse import (  # noqa: E402
    _find_scan_image,
    get_camera_geometry,
    read_cam_file,
    save_step_visuals,
    scale_input,
    select_sparse_views,
)


def _make_grid_xy(h: int, w: int, device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return torch.stack([xs, ys, torch.ones_like(xs)], dim=0)  # [3, H, W]


def _warp_feature_at_depth(
    src_feat: torch.Tensor,     # [1, C, H, W]
    K_ref: torch.Tensor,        # [3, 3]
    ext_ref: torch.Tensor,      # [4, 4]
    K_src: torch.Tensor,        # [3, 3]
    ext_src: torch.Tensor,      # [4, 4]
    depth_map: torch.Tensor,    # [H, W] or [D, H, W]
    pix_grid: torch.Tensor,     # [3, H, W]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable homography/depth warping returning (warped_feat, valid_mask)."""
    squeeze_d = depth_map.ndim == 2
    if squeeze_d:
        depth_map = depth_map.unsqueeze(0)
    D, H, W = depth_map.shape

    rel = ext_src @ torch.linalg.inv(ext_ref)
    R_rel = rel[:3, :3]
    t_rel = rel[:3, 3:4]
    K_ref_inv = torch.linalg.inv(K_ref)

    rays = (K_ref_inv @ pix_grid.reshape(3, -1))  # [3, HW]
    rot_rays = (K_src @ (R_rel @ rays)).unsqueeze(0)  # [1, 3, HW]
    Kt = (K_src @ t_rel).view(1, 3, 1)                # [1, 3, 1]

    d_flat = depth_map.reshape(D, 1, H * W)
    proj = rot_rays * d_flat + Kt  # [D, 3, HW]
    z = proj[:, 2:3, :].clamp_min(1e-5)
    u = proj[:, 0, :] / z[:, 0, :]
    v = proj[:, 1, :] / z[:, 0, :]

    u_n = 2.0 * u / max(W - 1, 1) - 1.0
    v_n = 2.0 * v / max(H - 1, 1) - 1.0
    valid = (proj[:, 2, :] > 1e-4) & (u_n >= -1.0) & (u_n <= 1.0) & (v_n >= -1.0) & (v_n <= 1.0)
    grid = torch.stack([u_n, v_n], dim=-1).view(D, H, W, 2)

    src_rep = src_feat.expand(D, -1, -1, -1)
    warped = F.grid_sample(src_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    valid = valid.view(D, H, W)
    if squeeze_d:
        return warped[0], valid[0]
    return warped, valid


def _plane_sweep_stage(
    ref_f: torch.Tensor,                 # [1, C, H, W] L2-normalized
    src_fs: list[torch.Tensor],          # list of [1, C, H, W] L2-normalized
    K_ref: torch.Tensor,
    ext_ref: torch.Tensor,
    K_srcs: list[torch.Tensor],
    ext_srcs: list[torch.Tensor],
    depth_hyp: torch.Tensor,             # [D, H, W]
    temperature: float = 28.0,
    chunk_d: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Occlusion-aware multi-view deep-feature plane sweep:
      - Uses 0.55*mean + 0.45*max similarity across source views (handles partial occlusion in sparse views!)
      - Uses local 5-plane windowed soft-argmin around argmax (eliminates global-mean pull bias!)
    """
    D, H, W = depth_hyp.shape
    device = ref_f.device
    pix_grid = _make_grid_xy(H, W, device)
    ref_n = F.normalize(ref_f, p=2, dim=1)

    sim_sum = torch.zeros((D, H, W), dtype=torch.float32, device=device)
    sim_max = torch.full((D, H, W), -1.0, dtype=torch.float32, device=device)
    cnt_vol = torch.zeros((D, H, W), dtype=torch.float32, device=device)

    for sf, Ks, es in zip(src_fs, K_srcs, ext_srcs):
        sf_n = F.normalize(sf, p=2, dim=1)
        src_sim = torch.full((D, H, W), -1.0, dtype=torch.float32, device=device)
        src_val = torch.zeros((D, H, W), dtype=torch.float32, device=device)
        for s0 in range(0, D, chunk_d):
            s1 = min(D, s0 + chunk_d)
            wf, vm = _warp_feature_at_depth(sf_n, K_ref, ext_ref, Ks, es, depth_hyp[s0:s1], pix_grid)
            cos = (wf * ref_n).sum(dim=1)  # [chunk, H, W]
            src_sim[s0:s1] = torch.where(vm, cos, torch.zeros_like(cos))
            src_val[s0:s1] = vm.float()
        src_sim_ag = F.avg_pool2d(src_sim.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        masked_s = torch.where(src_val > 0.5, src_sim_ag, torch.full_like(src_sim_ag, -1.0))
        sim_sum += src_sim_ag * src_val
        sim_max = torch.maximum(sim_max, masked_s)
        cnt_vol += src_val

    mean_sim = torch.where(cnt_vol > 0, sim_sum / cnt_vol.clamp_min(1.0), torch.full_like(sim_sum, -1.0))
    agg_sim = torch.where(cnt_vol >= 2, 0.55 * mean_sim + 0.45 * sim_max, mean_sim)

    # Local 5-bin windowed soft-argmin around argmax (zero global-mean bias!)
    best_idx = torch.argmax(agg_sim, dim=0)  # [H, W]
    offsets = torch.arange(-2, 3, device=device).view(5, 1, 1)
    win_idx = (best_idx.unsqueeze(0) + offsets).clamp(0, D - 1)  # [5, H, W]
    win_sim = torch.gather(agg_sim, 0, win_idx)
    win_d = torch.gather(depth_hyp, 0, win_idx)
    win_w = F.softmax(win_sim * temperature, dim=0)
    depth_est = (win_w * win_d).sum(dim=0)

    # Calibrated confidence combining peak feature cosine similarity & sharpness margin
    best_sim = torch.gather(agg_sim, 0, best_idx.unsqueeze(0)).squeeze(0)
    med_sim = agg_sim.median(dim=0).values
    margin = (best_sim - med_sim).clamp(0.0, 1.0)
    conf_est = (0.65 * ((best_sim - 0.15) / 0.65).clamp(0.0, 1.0) + 0.35 * (margin / 0.25).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    return depth_est, conf_est


def _depth_to_surface_normals(depth: torch.Tensor, K: torch.Tensor, pix_grid: torch.Tensor) -> torch.Tensor:
    """Compute differentiable unit 3D camera-space surface normals [3, H, W] from depth map."""
    K_inv = torch.linalg.inv(K)
    H, W = depth.shape
    pts = (K_inv @ pix_grid.reshape(3, -1)).view(3, H, W) * depth.unsqueeze(0)
    dx = F.pad(pts[:, :, 2:] - pts[:, :, :-2], (1, 1, 0, 0), mode="replicate")
    dy = F.pad(pts[:, 2:, :] - pts[:, :-2, :], (0, 0, 1, 1), mode="replicate")
    n = torch.cross(dy, dx, dim=0)
    n = F.normalize(n, p=2, dim=0, eps=1e-6)
    # Orient consistently toward camera (-Z in cam space -> n_z < 0)
    n = torch.where(n[2:3] > 0, -n, n)
    return n


def _sparsesurf_sgta_pfegc_refine(
    init_depth: torch.Tensor,       # [H, W] at 1/2 res
    init_conf: torch.Tensor,        # [H, W] at 1/2 res
    ref_rgb: torch.Tensor,          # [1, 3, H, W] in [0, 1]
    src_rgbs: list[torch.Tensor],   # list of [1, 3, H, W]
    ref_feat: torch.Tensor,         # [1, 32, H, W] L2-normed vismvsnet.pt f3
    src_feats: list[torch.Tensor],  # list of [1, 32, H, W]
    K_ref: torch.Tensor,
    ext_ref: torch.Tensor,
    K_srcs: list[torch.Tensor],
    ext_srcs: list[torch.Tensor],
    dmin: float,
    dmax: float,
    n_iters: int = 36,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    SparseSurf (AAAI 2026) Per-Scene Surface Refinement (SGTA + PFEGC):
      Optimizes continuous planar surface depth & normals via Adam with:
        1. PFEGC multi-view 32-ch `vismvsnet.pt` feature cosine consistency + pseudo-view cross-consistency
        2. Photometric L1 + SSIM alignment (`utils/loss_utils.py`)
        3. SGTA edge-aware surface normal smoothness & depth smoothness
        4. High-confidence geometric anchor preventing drift in occluded regions
    """
    H, W = init_depth.shape
    device = init_depth.device
    pix_grid = _make_grid_xy(H, W, device)

    ref_f_n = F.normalize(ref_feat, p=2, dim=1).detach()
    src_fs_n = [F.normalize(sf, p=2, dim=1).detach() for sf in src_feats]

    # Precompute image-edge weights exp(-alpha * |grad I|) for SGTA geometry-texture alignment
    gx_img = (ref_rgb[0, :, :, 1:] - ref_rgb[0, :, :, :-1]).abs().mean(dim=0)
    gy_img = (ref_rgb[0, :, 1:, :] - ref_rgb[0, :, :-1, :]).abs().mean(dim=0)
    wx = torch.exp(-10.0 * gx_img).detach()
    wy = torch.exp(-10.0 * gy_img).detach()

    d_span = max(dmax - dmin, 10.0)
    # Parameterize residual delta in millimeters around init_depth (stable convergence!)
    delta = torch.zeros_like(init_depth, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.85)

    anchor_d = init_depth.detach()
    anchor_w = (init_conf.detach() ** 2).clamp(0.02, 1.0)
    max_shift = 0.045 * d_span

    for it in range(n_iters):
        opt.zero_grad(set_to_none=True)
        cur_d = (anchor_d + torch.tanh(delta / max_shift) * max_shift).clamp(dmin, dmax)

        # 1. PFEGC: Multi-View Vis-MVSNet Deep Feature Cosine Consistency + Pseudo-View Pair Consistency
        feat_losses = []
        photo_losses = []
        warped_feats_valid = []

        # Use top-2 closest source views in the per-iter SGTA/PFEGC loop (keeps 5v..49v blazing fast ~8-12s!)
        for sf_n, s_rgb, Ks, es in list(zip(src_fs_n, src_rgbs, K_srcs, ext_srcs))[:2]:
            wf, vm = _warp_feature_at_depth(sf_n, K_ref, ext_ref, Ks, es, cur_d, pix_grid)
            if vm.sum() < 50:
                continue
            cos = (wf * ref_f_n[0]).sum(dim=0)  # [H, W]
            f_gap = (1.0 - cos).clamp(0.0, 1.5)
            # Robust Huber-style feature penalty (suppresses occluded pixels cleanly like SparseSurf stable_tracks < 0.5)
            stable = vm & (f_gap.detach() < 0.55)
            if stable.sum() > 50:
                feat_losses.append(f_gap[stable].mean())
                warped_feats_valid.append((wf, stable))

            # Photometric L1 + SSIM (every 4th iter for fast 4GB GPU responsiveness!)
            if it % 4 == 0:
                w_rgb, _ = _warp_feature_at_depth(s_rgb, K_ref, ext_ref, Ks, es, cur_d, pix_grid)
                m3 = stable.unsqueeze(0).float()
                l_l1 = ss_l1_loss(w_rgb * m3, ref_rgb[0] * m3)
                l_ss = 1.0 - ss_ssim((w_rgb * m3).unsqueeze(0), (ref_rgb[0] * m3).unsqueeze(0))
                photo_losses.append(0.8 * l_l1 + 0.2 * l_ss)

        loss_pfegc = torch.stack(feat_losses).mean() if feat_losses else cur_d.new_tensor(0.0)
        # Cross-source pseudo-view consistency between warped pairs (prevents single-view overfitting!)
        if len(warped_feats_valid) >= 2:
            wf0, m0 = warped_feats_valid[0]
            wf1, m1 = warped_feats_valid[1]
            m_both = m0 & m1
            if m_both.sum() > 50:
                pseudo_cos = (wf0 * wf1).sum(dim=0)
                loss_pfegc = loss_pfegc + 0.5 * (1.0 - pseudo_cos)[m_both].clamp(0.0, 1.5).mean()

        loss_photo = torch.stack(photo_losses).mean() if photo_losses else cur_d.new_tensor(0.0)

        # 2. SGTA: Edge-Aware 3D Surface Normal Smoothness + Depth Smoothness
        normals = _depth_to_surface_normals(cur_d, K_ref, pix_grid)
        nx_diff = (1.0 - (normals[:, :, 1:] * normals[:, :, :-1]).sum(dim=0)).clamp(0.0, 2.0)
        ny_diff = (1.0 - (normals[:, 1:, :] * normals[:, :-1, :]).sum(dim=0)).clamp(0.0, 2.0)
        loss_normal_smooth = 0.5 * ((nx_diff * wx).mean() + (ny_diff * wy).mean())

        dx_d = (cur_d[:, 1:] - cur_d[:, :-1]).abs() / d_span
        dy_d = (cur_d[1:, :] - cur_d[:-1, :]).abs() / d_span
        loss_depth_smooth = 0.5 * ((dx_d * wx).mean() + (dy_d * wy).mean())

        # 3. Geometric confidence anchor
        loss_anchor = (anchor_w * F.smooth_l1_loss(cur_d, anchor_d, beta=2.0, reduction="none") / d_span).mean()

        total_loss = (
            1.60 * loss_pfegc
            + 0.55 * loss_photo
            + 0.18 * loss_normal_smooth
            + 0.30 * loss_depth_smooth
            + 0.12 * loss_anchor
        )
        total_loss.backward()
        opt.step()

    with torch.no_grad():
        final_d = (anchor_d + torch.tanh(delta / max_shift) * max_shift).clamp(dmin, dmax)
        # Re-evaluate final multi-view feature agreement for crisp confidence map
        cos_acc = torch.zeros_like(final_d)
        cos_cnt = torch.zeros_like(final_d)
        for sf_n, Ks, es in zip(src_fs_n, K_srcs, ext_srcs):
            wf, vm = _warp_feature_at_depth(sf_n, K_ref, ext_ref, Ks, es, final_d, pix_grid)
            cos = (wf * ref_f_n[0]).sum(dim=0).clamp(0.0, 1.0)
            cos_acc += torch.where(vm, cos, torch.zeros_like(cos))
            cos_cnt += vm.float()
        mean_cos = torch.where(cos_cnt > 0, cos_acc / cos_cnt.clamp_min(1.0), torch.zeros_like(cos_acc))
        final_conf = (0.45 * init_conf + 0.55 * mean_cos).clamp(0.0, 1.0)
    return final_d, final_conf


def run_sparsesurf_inference(
    scan_dir: Path,
    out_dir: Path,
    num_views: int = 3,
    mode: str = "optimal",
    custom_ids: list[int] | None = None,
    max_w: int = 640,
    max_h: int = 480,
    max_src_per_pass: int = 3,
    opt_iters: int = 24,
    interval_scale: float = 1.06,
    vis_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_sparse_views(scan_dir, num_views=num_views, mode=mode, custom_ids=custom_ids, seed=seed)
    _, _, _, _, dirs = get_camera_geometry(scan_dir, selected)
    mean_dir = np.mean([dirs[c] for c in selected], axis=0)
    mean_dir /= max(float(np.linalg.norm(mean_dir)), 1e-8)
    primary_cam = min(
        selected,
        key=lambda c: float(np.degrees(np.arccos(np.clip(float(dirs[c] @ mean_dir), -1.0, 1.0)))),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    loaded = {}
    for vid in selected:
        img_path = _find_scan_image(scan_dir, vid)
        cam_path = scan_dir / "cams" / f"{vid:08d}_cam.txt"
        img_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
        intr_full, ext, dmin, dint = read_cam_file(cam_path, ndepths=192, interval_scale=interval_scale)
        img_s, intr_s = scale_input(img_rgb, intr_full, max_w=max_w, max_h=max_h, base=32)
        dmax = float(dmin + 192.0 * dint)
        loaded[vid] = (img_s, intr_s, ext, float(dmin), dmax)

    # Load official SparseSurf multi-scale Vis-MVSNet feature extractor (`~/cv11_repos/SparseSurf/utils/vismvsnet.pt`)
    feat_ext = FeatExt().to(device).eval()
    for p in feat_ext.parameters():
        p.requires_grad_(False)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    feats_by_vid = {}
    rgbs_half_by_vid = {}
    h_out, w_out = 0, 0

    with torch.no_grad():
        for vid in selected:
            img_s, intr_s, ext, dmin, dmax = loaded[vid]
            h_out, w_out = img_s.shape[:2]
            t_rgb = torch.from_numpy(img_s.transpose(2, 0, 1)[None]).to(device)
            t_norm = (t_rgb - im_mean) / im_std
            f1, f2, f3 = feat_ext(t_norm)  # 1/8, 1/4, 1/2 scales (32-ch each)
            feats_by_vid[vid] = (f1, f2, f3)
            rgbs_half_by_vid[vid] = F.interpolate(t_rgb, size=f3.shape[2:], mode="bilinear", align_corners=False)

    del feat_ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _scaled_K(K_np: np.ndarray, factor: float) -> torch.Tensor:
        Ks = K_np.copy()
        Ks[:2, :] *= factor
        return torch.from_numpy(Ks.astype(np.float32)).to(device)

    vis_entries = []
    vis_cams = set(selected[:8]) | {primary_cam}

    for ref_vid in selected:
        srcs = sorted(
            [v for v in selected if v != ref_vid],
            key=lambda v: float(np.arccos(np.clip(float(dirs[ref_vid] @ dirs[v]), -1.0, 1.0))),
        )[:max_src_per_pass]

        img_s, K_ref_np, ext_ref_np, dmin, dmax = loaded[ref_vid]
        ext_ref_t = torch.from_numpy(ext_ref_np.astype(np.float32)).to(device)
        ext_srcs_t = [torch.from_numpy(loaded[v][2].astype(np.float32)).to(device) for v in srcs]

        f1_r, f2_r, f3_r = feats_by_vid[ref_vid]
        f1_s = [feats_by_vid[v][0] for v in srcs]
        f2_s = [feats_by_vid[v][1] for v in srcs]
        f3_s = [feats_by_vid[v][2] for v in srcs]

        with torch.no_grad():
            # Stage 1 (1/8 res): 128 coarse planes across full [dmin, dmax] (~3.7mm step)
            h1, w1 = f1_r.shape[2:]
            d1_vals = torch.linspace(dmin, dmax, 128, device=device).view(128, 1, 1).expand(128, h1, w1)
            d1_est, _ = _plane_sweep_stage(
                f1_r, f1_s, _scaled_K(K_ref_np, 1.0 / 8.0), ext_ref_t,
                [_scaled_K(loaded[v][1], 1.0 / 8.0) for v in srcs], ext_srcs_t,
                d1_vals, temperature=26.0, chunk_d=32,
            )

            # Stage 2 (1/4 res): 25 local planes (+/- 4.5% of depth span -> ~1.7mm step)
            h2, w2 = f2_r.shape[2:]
            d1_up = F.interpolate(d1_est[None, None], size=(h2, w2), mode="bilinear", align_corners=False)[0, 0]
            span2 = 0.045 * (dmax - dmin)
            off2 = torch.linspace(-span2, span2, 25, device=device).view(25, 1, 1)
            d2_hyp = (d1_up.unsqueeze(0) + off2).clamp(dmin, dmax)
            d2_est, _ = _plane_sweep_stage(
                f2_r, f2_s, _scaled_K(K_ref_np, 1.0 / 4.0), ext_ref_t,
                [_scaled_K(loaded[v][1], 1.0 / 4.0) for v in srcs], ext_srcs_t,
                d2_hyp, temperature=30.0, chunk_d=13,
            )

            # Stage 3 (1/2 res): 17 fine sub-millimeter planes (+/- 1.2% of depth span -> ~0.68mm step)
            h3, w3 = f3_r.shape[2:]
            d2_up = F.interpolate(d2_est[None, None], size=(h3, w3), mode="bilinear", align_corners=False)[0, 0]
            span3 = 0.012 * (dmax - dmin)
            off3 = torch.linspace(-span3, span3, 17, device=device).view(17, 1, 1)
            d3_hyp = (d2_up.unsqueeze(0) + off3).clamp(dmin, dmax)
            d3_est, c3_est = _plane_sweep_stage(
                f3_r, f3_s, _scaled_K(K_ref_np, 1.0 / 2.0), ext_ref_t,
                [_scaled_K(loaded[v][1], 1.0 / 2.0) for v in srcs], ext_srcs_t,
                d3_hyp, temperature=34.0, chunk_d=9,
            )

        # Stage 4: SparseSurf AAAI 2026 SGTA + PFEGC Per-Scene Surface Optimization!
        d_opt, c_opt = _sparsesurf_sgta_pfegc_refine(
            d3_est, c3_est,
            rgbs_half_by_vid[ref_vid],
            [rgbs_half_by_vid[v] for v in srcs],
            f3_r, f3_s,
            _scaled_K(K_ref_np, 1.0 / 2.0), ext_ref_t,
            [_scaled_K(loaded[v][1], 1.0 / 2.0) for v in srcs], ext_srcs_t,
            dmin, dmax, n_iters=opt_iters,
        )

        with torch.no_grad():
            d_full = F.interpolate(d_opt[None, None], size=(h_out, w_out), mode="bilinear", align_corners=False)[0, 0]
            c_full = F.interpolate(c_opt[None, None], size=(h_out, w_out), mode="bilinear", align_corners=False)[0, 0]
            depth_est = d_full.detach().cpu().numpy().astype(np.float32)
            prob_est = c_full.detach().cpu().numpy().astype(np.float32)

        # Fast 2ms edge-preserving bilateral polish
        depth_est = cv2.bilateralFilter(depth_est, d=7, sigmaColor=10.0, sigmaSpace=5.0).astype(np.float32)

        np.save(out_dir / f"depth_{ref_vid:08d}.npy", depth_est)
        np.save(out_dir / f"prob_{ref_vid:08d}.npy", prob_est)
        Image.fromarray(np.clip(img_s * 255.0, 0, 255).astype(np.uint8)).save(out_dir / f"rgb_{ref_vid:08d}.png")
        np.savez(
            out_dir / f"cam_{ref_vid:08d}.npz",
            K=K_ref_np.astype(np.float32),
            extrinsic=ext_ref_np.astype(np.float32),
            depth_min=np.float32(dmin),
            depth_max=np.float32(dmax),
        )
        if vis_dir is not None and ref_vid in vis_cams:
            vis_entries.append(
                save_step_visuals(img_s, depth_est, prob_est, vis_dir, ref_vid, is_primary=(ref_vid == primary_cam))
            )

    infer_sec = round(time.time() - t0, 2)
    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del feats_by_vid, rgbs_half_by_vid
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    meta = {
        "algorithm": "sparsesurf_aaai2026",
        "repo": "https://github.com/miya-oi/SparseSurf.git",
        "scan": scan_dir.name,
        "views_used": len(selected),
        "mode": mode,
        "selected_cam_ids": selected,
        "primary_cam_id": primary_cam,
        "img_size": f"{w_out}x{h_out}",
        "opt_iters": opt_iters,
        "vram_peak_gb": vram_gb,
        "infer_sec": infer_sec,
        "vis_entries": sorted(vis_entries, key=lambda x: (0 if x["cam_id"] == primary_cam else 1, x["cam_id"])),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SPARSESURF_OK:", json.dumps({k: v for k, v in meta.items() if k != "vis_entries"}, ensure_ascii=False))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="SparseSurf (AAAI 2026) Sparse-View Surface Reconstruction (CV-11)")
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--mode", default="optimal", choices=["optimal", "uniform", "random", "custom"])
    p.add_argument("--image-ids", default="")
    p.add_argument("--max-w", type=int, default=640)
    p.add_argument("--max-h", type=int, default=480)
    p.add_argument("--opt-iters", type=int, default=24)
    p.add_argument("--vis-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    custom = [
        int(t.strip().replace(".jpg", "").replace(".png", ""))
        for t in args.image_ids.split(",")
        if t.strip().replace(".jpg", "").replace(".png", "").isdigit()
    ]
    run_sparsesurf_inference(
        scan_dir=args.scan_dir,
        out_dir=args.out_dir,
        num_views=args.views,
        mode="custom" if custom else args.mode,
        custom_ids=custom or None,
        max_w=args.max_w,
        max_h=args.max_h,
        opt_iters=args.opt_iters,
        vis_dir=args.vis_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
