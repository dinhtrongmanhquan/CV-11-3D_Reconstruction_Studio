"""
Sparse-View Inference Runner for MVSNetClassic (ECCV 2018 3D-CNN, trained on local DTU train split).
Emits identical `depth_*.npy`, `prob_*.npy`, `rgb_*.png`, `cam_*.npz`, `meta.json` contract
as `backend/mvs_infer_sparse.py` and `patchmatch_mvs.py` for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[3]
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
from backend.mvsnet_classic import MVSNetClassic  # noqa: E402


def run_mvsnet_classic_inference(
    scan_dir: Path,
    out_dir: Path,
    ckpt_path: Path,
    num_views: int = 3,
    mode: str = "optimal",
    custom_ids: list[int] | None = None,
    max_w: int = 512,
    max_h: int = 384,
    max_src_per_pass: int = 4,
    ndepths: int = 64,
    interval_scale: float = 1.0,
    vis_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_sparse_views(scan_dir, num_views=num_views, mode=mode, custom_ids=custom_ids, seed=seed)
    if len(selected) < 2:
        raise ValueError(f"MVSNetClassic requires at least 2 valid views in {scan_dir}, got {len(selected)}")
    _, _, _, _, dirs = get_camera_geometry(scan_dir, selected)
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
        intr_full, ext, dmin, dint = read_cam_file(cam_path, ndepths=ndepths, interval_scale=interval_scale)
        img_s, intr_s = scale_input(img_rgb, intr_full, max_w=max_w, max_h=max_h, base=32)
        loaded[vid] = (img_s, intr_s, ext, dmin, dint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MVSNetClassic(ndepths=ndepths).to(device)
    if ckpt_path.exists():
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"] if "model" in sd else sd, strict=True)
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    h_out, w_out = 0, 0
    vis_entries = []
    vis_cams = set(selected[:8]) | {primary_cam}

    with torch.no_grad():
        for ref_vid in selected:
            srcs = sorted(
                [v for v in selected if v != ref_vid],
                key=lambda v: float(np.arccos(np.clip(float(dirs[ref_vid] @ dirs[v]), -1.0, 1.0))),
            )[:max_src_per_pass]
            view_order = [ref_vid] + srcs

            imgs_list = []
            projs_q = []
            depth_vals = None
            for i, vid in enumerate(view_order):
                img_s, intr_s, ext, dmin, dint = loaded[vid]
                if i == 0:
                    h_out, w_out = img_s.shape[:2]
                    depth_vals = dmin + np.arange(ndepths, dtype=np.float32) * dint
                elif img_s.shape[:2] != (h_out, w_out):
                    sh, sw = img_s.shape[:2]
                    img_s = np.asarray(
                        Image.fromarray(np.clip(img_s * 255.0, 0, 255).astype(np.uint8)).resize((w_out, h_out), Image.BILINEAR),
                        dtype=np.float32,
                    ) / 255.0
                    intr_s = intr_s.copy()
                    intr_s[0, :] *= float(w_out) / max(sw, 1)
                    intr_s[1, :] *= float(h_out) / max(sh, 1)
                imgs_list.append(img_s)
                intr_q = intr_s.copy()
                intr_q[:2, :] /= 4.0
                P = np.eye(4, dtype=np.float32)
                P[:3, :4] = intr_q @ ext[:3, :4]
                projs_q.append(P)

            imgs_t = torch.from_numpy(np.stack(imgs_list, axis=0).transpose(0, 3, 1, 2)[None]).to(device)
            projs_t = torch.from_numpy(np.stack(projs_q, axis=0)[None]).to(device)
            dvals_t = torch.from_numpy(depth_vals[None]).to(device)

            # Pure FP32 cost volume (matches training — avoids FP16 variance underflow/NaN, only ~0.76 GB VRAM)
            out = model(imgs_t, projs_t, dvals_t)

            depth_est = out["depth"][0].detach().float().cpu().numpy().astype(np.float32)
            prob_est = out["photometric_confidence"][0].detach().float().cpu().numpy().astype(np.float32)

            img_s, intr_s, ext, dmin, dint = loaded[ref_vid]
            np.save(out_dir / f"depth_{ref_vid:08d}.npy", depth_est)
            np.save(out_dir / f"prob_{ref_vid:08d}.npy", prob_est)
            Image.fromarray(np.clip(img_s * 255.0, 0, 255).astype(np.uint8)).save(out_dir / f"rgb_{ref_vid:08d}.png")
            np.savez(
                out_dir / f"cam_{ref_vid:08d}.npz",
                K=intr_s.astype(np.float32),
                extrinsic=ext.astype(np.float32),
                depth_min=np.float32(dmin),
                depth_max=np.float32(dmin + ndepths * dint),
            )
            if vis_dir is not None and ref_vid in vis_cams:
                vis_entries.append(
                    save_step_visuals(img_s, depth_est, prob_est, vis_dir, ref_vid, is_primary=(ref_vid == primary_cam))
                )
            del imgs_t, projs_t, dvals_t, out

    infer_sec = round(time.time() - t0, 2)
    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    meta = {
        "algorithm": "mvsnet_classic",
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
    print("MVSNET_CLASSIC_OK:", json.dumps({k: v for k, v in meta.items() if k != "vis_entries"}, ensure_ascii=False))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="MVSNetClassic Sparse-View Inference (CV-11)")
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--mode", default="optimal", choices=["optimal", "uniform", "random", "custom"])
    p.add_argument("--image-ids", default="")
    p.add_argument("--max-w", type=int, default=512)
    p.add_argument("--max-h", type=int, default=384)
    p.add_argument("--vis-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    custom = [int(Path(t.strip()).stem) for t in args.image_ids.split(",") if t.strip() and Path(t.strip()).stem.isdigit()]
    run_mvsnet_classic_inference(
        scan_dir=args.scan_dir,
        out_dir=args.out_dir,
        ckpt_path=args.ckpt,
        num_views=args.views,
        mode="custom" if custom else args.mode,
        custom_ids=custom or None,
        max_w=args.max_w,
        max_h=args.max_h,
        vis_dir=args.vis_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
