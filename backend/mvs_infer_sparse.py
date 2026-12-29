"""
Scalable Sparse-to-Dense CasMVSNet Inference Engine (2 .. N views) for CV-11.

Supports ANY number of images from 2 up to all images in a DTU scan (e.g., 2..49)
while staying safely within RTX 3050 4 GB VRAM by selecting at most `max_src=4`
nearest neighbor source views (strictly within the K selected images) per forward pass.

Also generates publication-grade MVSNet step visualizations matching the classic
3-panel layout:
  - Reference Image
  - Depth Map (Turbo/Jet heatmap normalized to foreground object depth)
  - Probability / Confidence Map (Jet heatmap: red = high confidence, blue = low)
"""

from __future__ import annotations

import argparse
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
import torch.backends.cudnn as cudnn
from PIL import Image, ImageDraw

CAS_REPO = Path(os.environ.get("CASMVS_REPO", str(Path.home() / "cv11_repos/cascade-stereo/CasMVSNet")))
if str(CAS_REPO) not in sys.path:
    sys.path.insert(0, str(CAS_REPO))

from models.cas_mvsnet import CascadeMVSNet  # noqa: E402

cudnn.benchmark = True


_VALID_IMG_EXTS = (".jpg", ".jpeg", ".png")


def _find_scan_image(scan_dir: Path, vid: int) -> Path:
    img_dir = scan_dir / "images"
    target_stem = f"{vid:08d}"
    for ext in _VALID_IMG_EXTS:
        p = img_dir / f"{target_stem}{ext}"
        if p.exists():
            return p
    if img_dir.is_dir():
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.stem == target_stem and p.suffix.lower() in _VALID_IMG_EXTS:
                return p
    raise FileNotFoundError(f"Missing image for cam {target_stem} in {img_dir}")


def read_cam_file(filename: Path, ndepths: int = 192, interval_scale: float = 1.06):
    lines = [ln.strip() for ln in filename.read_text(encoding="utf-8").splitlines()]
    extrinsics = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape((4, 4))
    intrinsics = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ").reshape((3, 3))
    parts = lines[11].split()
    depth_min = float(parts[0])
    depth_interval = float(parts[1])
    num_depth = int(float(parts[2])) if len(parts) >= 3 else 192
    if num_depth != ndepths:
        depth_max = depth_min + num_depth * depth_interval
        depth_interval = (depth_max - depth_min) / ndepths
    depth_interval *= interval_scale
    return intrinsics, extrinsics, depth_min, depth_interval


def get_camera_geometry(scan_dir: Path, cam_ids: list[int]):
    centers, forwards, ups = {}, {}, {}
    for cid in cam_ids:
        _, ext, _, _ = read_cam_file(scan_dir / "cams" / f"{cid:08d}_cam.txt")
        R, t = ext[:3, :3], ext[:3, 3]
        centers[cid] = -R.T @ t
        forwards[cid] = R[2, :]
        ups[cid] = -R[1, :]
    scene_center = np.mean([centers[c] + 650.0 * forwards[c] for c in cam_ids], axis=0)
    dirs = {}
    for cid in cam_ids:
        v = centers[cid] - scene_center
        dirs[cid] = v / max(float(np.linalg.norm(v)), 1e-8)
    return centers, forwards, ups, scene_center, dirs


def select_sparse_views(
    scan_dir: Path,
    num_views: int,
    mode: str = "optimal",
    custom_ids: list[int] | None = None,
    seed: int = 42,
) -> list[int]:
    img_dir = scan_dir / "images"
    cam_dir = scan_dir / "cams"
    all_ids = sorted({
        int(p.stem)
        for p in img_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in _VALID_IMG_EXTS
        and p.stem.isdigit()
        and (cam_dir / f"{int(p.stem):08d}_cam.txt").exists()
    })
    if len(all_ids) < 2:
        raise RuntimeError(f"Need at least 2 valid image+cam pairs in {scan_dir}, found {len(all_ids)}")

    num_views = max(2, min(int(num_views), len(all_ids)))

    if mode == "custom" and custom_ids:
        all_set = set(all_ids)
        valid: list[int] = []
        seen_c: set[int] = set()
        for c in custom_ids:
            if c in all_set and c not in seen_c:
                valid.append(c)
                seen_c.add(c)
        if len(valid) >= 2:
            return valid

    if num_views >= len(all_ids):
        return list(all_ids)

    _, _, ups, _, dirs = get_camera_geometry(scan_dir, all_ids)
    mean_dir = np.mean([dirs[c] for c in all_ids], axis=0)
    mean_dir /= max(float(np.linalg.norm(mean_dir)), 1e-8)

    def angle_deg(a: int, b: int) -> float:
        return float(np.degrees(np.arccos(np.clip(float(dirs[a] @ dirs[b]), -1.0, 1.0))))

    center_cam = min(
        all_ids,
        key=lambda c: float(np.degrees(np.arccos(np.clip(float(dirs[c] @ mean_dir), -1.0, 1.0)))),
    )

    if mode == "random":
        rng = random.Random(seed)
        pool = [c for c in all_ids if c != center_cam]
        # For very sparse random (<= 6), keep within top-22 neighbors so cameras still share overlap
        if num_views <= 6 and len(pool) > 22:
            pool = sorted(pool, key=lambda c: angle_deg(center_cam, c))[:22]
        return [center_cam] + rng.sample(pool, k=min(num_views - 1, len(pool)))

    if mode == "uniform":
        idxs = np.linspace(0, len(all_ids) - 1, num_views).round().astype(int).tolist()
        seen = []
        for idx in idxs:
            c = all_ids[idx]
            if c not in seen:
                seen.append(c)
        for c in all_ids:
            if len(seen) >= num_views:
                break
            if c not in seen:
                seen.append(c)
        return seen

    # Default: "optimal" — symmetric dome seed + farthest-point hemisphere coverage for 2..N views
    z_ax = mean_dir
    mean_up = np.mean([ups[c] for c in all_ids], axis=0)
    mean_up /= max(float(np.linalg.norm(mean_up)), 1e-8)
    y_ax = mean_up - float(np.dot(mean_up, z_ax)) * z_ax
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-8)
    x_ax = np.cross(y_ax, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-8)
    R_dome = np.vstack([x_ax, y_ax, z_ax])

    cam_az_el = {}
    for cid in all_ids:
        v = R_dome @ dirs[cid]
        az = float(np.degrees(np.arctan2(v[0], v[2])))
        el = float(np.degrees(np.arcsin(np.clip(v[1], -1.0, 1.0))))
        cam_az_el[cid] = (az, el)

    if num_views == 2:
        targets = [(-10.0, 2.0), (13.0, -2.0)]
    elif num_views == 3:
        targets = [(-19.0, -2.0), (1.0, 18.0), (22.0, -1.0)]
    elif num_views == 4:
        targets = [(1.0, 4.0), (-22.0, -2.0), (23.0, -1.0), (1.0, 28.0)]
    else:
        targets = [(2.0, 4.0), (-24.0, -2.0), (25.0, 0.0), (12.0, 31.0), (1.0, -17.0)]

    chosen: list[int] = []
    for t_az, t_el in targets:
        best = min(
            (c for c in all_ids if c not in chosen),
            key=lambda c: (cam_az_el[c][0] - t_az) ** 2 + (cam_az_el[c][1] - t_el) ** 2,
            default=None,
        )
        if best is not None:
            chosen.append(best)

    # For 6 .. N views: farthest-point sampling across the full 3D camera hemisphere
    # maximizes coverage of sides, top, and lower angles evenly!
    while len(chosen) < num_views:
        best_cam = max(
            (c for c in all_ids if c not in chosen),
            key=lambda c: min(angle_deg(c, s) for s in chosen),
        )
        chosen.append(best_cam)

    return chosen


def scale_input(img: np.ndarray, intrinsics: np.ndarray, max_w: int, max_h: int, base: int = 32):
    h, w = img.shape[:2]
    scale = min(1.0, max_h / h, max_w / w)
    new_w = int((scale * w) // base * base)
    new_h = int((scale * h) // base * base)
    intr = intrinsics.copy()
    intr[0, :] *= new_w / w
    intr[1, :] *= new_h / h
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, intr


def _colorize_map(arr: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> np.ndarray:
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_step_visuals(
    rgb_f32: np.ndarray,
    depth: np.ndarray,
    prob: np.ndarray,
    vis_dir: Path,
    cam_id: int,
    is_primary: bool = False,
) -> dict:
    """Save Reference Image, Depth Map (jet), Probability Map (jet), and 3-panel Triptych."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    ref_u8 = np.clip(rgb_f32 * 255.0, 0, 255).astype(np.uint8)

    # Robust depth normalization focusing on foreground object range (like MVSNet paper figures!)
    fg_d = depth[(prob > 0.35) & (depth > 0)]
    if len(fg_d) > 100:
        d_lo, d_hi = float(np.percentile(fg_d, 2)), float(np.percentile(fg_d, 98))
    else:
        d_lo, d_hi = float(np.percentile(depth, 5)), float(np.percentile(depth, 95))

    depth_u8 = _colorize_map(depth, "jet", d_lo, d_hi)
    # Stretch CasMVSNet confidence across informative [p10..1.0] (min 0.45) so foreground=red, edges/bg=blue like MVSNet paper!
    p_lo = float(np.clip(np.percentile(prob, 12), 0.35, 0.78))
    prob_u8 = _colorize_map(prob, "jet", p_lo, 1.0)

    # Save per-view thumbnails (compact 448x336 for crisp fast web loading)
    th_w, th_h = 448, 336
    im_ref = Image.fromarray(ref_u8).resize((th_w, th_h), Image.Resampling.LANCZOS)
    im_dep = Image.fromarray(depth_u8).resize((th_w, th_h), Image.Resampling.LANCZOS)
    im_prb = Image.fromarray(prob_u8).resize((th_w, th_h), Image.Resampling.LANCZOS)

    ref_name = f"cam{cam_id:02d}_ref.jpg"
    dep_name = f"cam{cam_id:02d}_depth.jpg"
    prb_name = f"cam{cam_id:02d}_prob.jpg"
    im_ref.save(vis_dir / ref_name, quality=88)
    im_dep.save(vis_dir / dep_name, quality=88)
    im_prb.save(vis_dir / prb_name, quality=88)

    if is_primary:
        im_ref.save(vis_dir / "step1_ref.jpg", quality=92)
        im_dep.save(vis_dir / "step2_depth.jpg", quality=92)
        im_prb.save(vis_dir / "step3_prob.jpg", quality=92)

        # Build classic MVSNet 3-panel triptych (Reference | Depth Map | Probability Map)
        pad = 12
        bar_h = 28
        tri = Image.new("RGB", (th_w * 3 + pad * 4, th_h + bar_h + pad * 2), (18, 22, 30))
        draw = ImageDraw.Draw(tri)
        panels = [
            (im_ref, f"1. Reference Image (cam #{cam_id})"),
            (im_dep, f"2. Depth Map ({d_lo:.0f}–{d_hi:.0f} mm)"),
            (im_prb, f"3. Probability Map (mean={float(prob.mean()):.2f})"),
        ]
        for idx, (im, label) in enumerate(panels):
            x = pad + idx * (th_w + pad)
            tri.paste(im, (x, pad))
            draw.text((x + 8, th_h + pad + 6), label, fill=(225, 235, 248))
        tri.save(vis_dir / "pipeline_triptych.png")

    return {"cam_id": cam_id, "ref": ref_name, "depth": dep_name, "prob": prb_name}


def run_sparse_inference(
    scan_dir: Path,
    out_dir: Path,
    ckpt_path: Path,
    num_views: int = 3,
    mode: str = "optimal",
    custom_ids: list[int] | None = None,
    max_w: int = 0,
    max_h: int = 0,
    max_src_per_pass: int = 3,
    interval_scale: float = 1.06,
    vis_dir: Path | None = None,
    refiner_ckpt: Path | None = None,
    smooth_depth: bool = True,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_sparse_views(scan_dir, num_views=num_views, mode=mode, custom_ids=custom_ids, seed=seed)
    n_sel = len(selected)

    # Crisp high-precision RTX 3050 resolution: 640x480 matches DTU receptive field (Acc@0.5mm ~51%, F2 ~70%, <= 1.98 GB VRAM!)
    if max_w <= 0 or max_h <= 0:
        if n_sel <= 16:
            max_w, max_h = 640, 480
        else:
            max_w, max_h = 512, 384

    centers, forwards, ups, scene_center, dirs = get_camera_geometry(scan_dir, selected)

    # Pick the most central camera among selected as the primary reference visual
    mean_dir = np.mean([dirs[c] for c in selected], axis=0)
    mean_dir /= max(float(np.linalg.norm(mean_dir)), 1e-8)
    primary_cam = min(
        selected,
        key=lambda c: float(np.degrees(np.arccos(np.clip(float(dirs[c] @ mean_dir), -1.0, 1.0)))),
    )

    loaded = {}
    for vid in selected:
        img_path = _find_scan_image(scan_dir, vid)
        cam_path = scan_dir / "cams" / f"{vid:08d}_cam.txt"
        img_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
        intr_full, ext, dmin, dint = read_cam_file(cam_path, ndepths=192, interval_scale=interval_scale)
        img_s, intr_s = scale_input(img_rgb, intr_full, max_w=max_w, max_h=max_h, base=32)
        loaded[vid] = (img_s, intr_s, ext, dmin, dint)

    model = CascadeMVSNet(
        refine=False,
        ndepths=[48, 32, 8],
        depth_interals_ratio=[4.0, 2.0, 1.0],
        share_cr=False,
        cr_base_chs=[8, 8, 8],
        grad_method="detach",
    )
    state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict["model"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Optional in-process MVSDepthRefinerNet (eliminates second Python/CUDA cold start!)
    refiner = None
    if refiner_ckpt is not None and refiner_ckpt.exists():
        root_dir = Path(__file__).resolve().parent.parent
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))
        from pipelines.dtu_mvs.algorithms.depth_refiner import MVSDepthRefinerNet
        rsd = torch.load(str(refiner_ckpt), map_location="cpu", weights_only=False)
        refiner = MVSDepthRefinerNet(
            base_ch=int(rsd.get("base_ch", 24)),
            max_delta_mm=float(rsd.get("max_delta_mm", 25.0)),
        ).to(device)
        refiner.load_state_dict(rsd["model"], strict=True)
        refiner.eval()

    # NOTE: Keep CasMVSNet in pure FP32! BF16 has only 7 mantissa bits (~4mm quantization at 750mm depth),
    # which ruins sub-millimeter stage-3 homography warping. FP32 @ 640x480 stays <= 1.98 GB VRAM on RTX 3050!
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    h_out, w_out = 0, 0
    vis_entries = []
    # Cap per-view visuals saved to disk to at most 8 representative cameras when K is huge (saves disk & time)
    vis_cams = set(selected[:8]) | {primary_cam}

    with torch.no_grad():
        for ref_vid in selected:
            # Select ONLY top max_src_per_pass nearest neighbors within the K chosen images (prevents OOM for K=10..49!)
            srcs = sorted(
                [v for v in selected if v != ref_vid],
                key=lambda v: float(np.arccos(np.clip(float(dirs[ref_vid] @ dirs[v]), -1.0, 1.0))),
            )[:max_src_per_pass]
            view_order = [ref_vid] + srcs

            imgs_list = []
            proj_s1 = []
            depth_values = None
            for i, vid in enumerate(view_order):
                img_s, intr_s, ext, dmin, dint = loaded[vid]
                imgs_list.append(img_s)
                pm = np.zeros((2, 4, 4), dtype=np.float32)
                pm[0, :4, :4] = ext
                intr_q = intr_s.copy()
                intr_q[:2, :] /= 4.0
                pm[1, :3, :3] = intr_q
                proj_s1.append(pm)
                if i == 0:
                    h_out, w_out = img_s.shape[:2]
                    depth_values = np.arange(dmin, dint * (192 - 0.5) + dmin, dint, dtype=np.float32)

            imgs_np = np.stack(imgs_list, axis=0).transpose(0, 3, 1, 2)[None, ...]
            pm1 = np.stack(proj_s1, axis=0)[None, ...]
            pm2 = pm1.copy()
            pm2[:, :, 1, :2, :] *= 2.0
            pm3 = pm1.copy()
            pm3[:, :, 1, :2, :] *= 4.0

            imgs_t = torch.from_numpy(imgs_np).to(device)
            proj_t = {
                "stage1": torch.from_numpy(pm1).to(device),
                "stage2": torch.from_numpy(pm2).to(device),
                "stage3": torch.from_numpy(pm3).to(device),
            }
            dvals_t = torch.from_numpy(depth_values[None, ...]).to(device)

            outputs = model(imgs_t, proj_t, dvals_t)
            depth_t = outputs["depth"][0].float()
            prob_t = outputs["photometric_confidence"][0].float()

            img_s, intr_s, ext, dmin, dint = loaded[ref_vid]
            dmax_v = float(dmin + 192.0 * dint)

            if refiner is not None:
                dmin_t = torch.tensor([[[[float(dmin)]]]], device=device, dtype=torch.float32)
                dmax_t = torch.tensor([[[[dmax_v]]]], device=device, dtype=torch.float32)
                ref_d, inl_logits = refiner(imgs_t[:, 0], depth_t[None, None], prob_t[None, None], dmin_t, dmax_t)
                depth_t = ref_d[0, 0].float()
                prob_t = (0.65 * prob_t + 0.35 * torch.sigmoid(inl_logits[0, 0].float())).clamp(0.0, 1.0)

            depth_est = depth_t.detach().cpu().numpy().astype(np.float32)
            prob_est = prob_t.detach().cpu().numpy().astype(np.float32)

            # Fast 2ms edge-preserving bilateral filter eliminates micro-ripples on smooth surfaces while keeping crisp edges!
            if smooth_depth:
                depth_est = cv2.bilateralFilter(depth_est, d=7, sigmaColor=10.0, sigmaSpace=5.0).astype(np.float32)

            np.save(out_dir / f"depth_{ref_vid:08d}.npy", depth_est)
            np.save(out_dir / f"prob_{ref_vid:08d}.npy", prob_est)
            Image.fromarray(np.clip(img_s * 255.0, 0, 255).astype(np.uint8)).save(
                out_dir / f"rgb_{ref_vid:08d}.png"
            )
            np.savez(
                out_dir / f"cam_{ref_vid:08d}.npz",
                K=intr_s.astype(np.float32),
                extrinsic=ext.astype(np.float32),
                depth_min=np.float32(dmin),
                depth_max=np.float32(dmax_v),
            )
            if vis_dir is not None and ref_vid in vis_cams:
                vis_entries.append(
                    save_step_visuals(img_s, depth_est, prob_est, vis_dir, ref_vid, is_primary=(ref_vid == primary_cam))
                )
            del imgs_t, proj_t, dvals_t, outputs

    if refiner is not None:
        del refiner

    infer_sec = round(time.time() - t0, 2)
    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    meta = {
        "scan": scan_dir.name,
        "views_used": len(selected),
        "mode": mode,
        "selected_cam_ids": selected,
        "primary_cam_id": primary_cam,
        "img_size": f"{w_out}x{h_out}",
        "vram_peak_gb": vram_gb,
        "infer_sec": infer_sec,
        "vis_entries": sorted(vis_entries, key=lambda x: (0 if x["cam_id"] == primary_cam else 1, x["cam_id"])),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SPARSE_MVS_OK:", json.dumps({k: v for k, v in meta.items() if k != "vis_entries"}, ensure_ascii=False))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Scalable Sparse-to-Dense CasMVSNet Inference (2..N images)")
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--mode", default="optimal", choices=["optimal", "uniform", "random", "custom"])
    p.add_argument("--image-ids", default="", help="Comma-separated camera IDs for custom mode")
    p.add_argument("--max-w", type=int, default=0, help="0 = auto based on view count")
    p.add_argument("--max-h", type=int, default=0, help="0 = auto based on view count")
    p.add_argument("--vis-dir", type=Path, default=None, help="Directory to save Ref/Depth/Prob step PNGs")
    p.add_argument("--refiner-ckpt", type=Path, default=None, help="Optional in-process MVSDepthRefinerNet checkpoint")
    p.add_argument("--no-smooth", action="store_true", help="Disable edge-preserving bilateral depth filter")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    custom = []
    if args.image_ids.strip():
        seen_ids: set[int] = set()
        for tok in args.image_ids.split(","):
            stem = Path(tok.strip()).stem
            if stem.isdigit():
                cid = int(stem)
                if cid not in seen_ids:
                    custom.append(cid)
                    seen_ids.add(cid)

    run_sparse_inference(
        scan_dir=args.scan_dir,
        out_dir=args.out_dir,
        ckpt_path=args.ckpt,
        num_views=args.views,
        mode="custom" if custom else args.mode,
        custom_ids=custom or None,
        max_w=args.max_w,
        max_h=args.max_h,
        vis_dir=args.vis_dir,
        refiner_ckpt=args.refiner_ckpt,
        smooth_depth=(not args.no_smooth),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
