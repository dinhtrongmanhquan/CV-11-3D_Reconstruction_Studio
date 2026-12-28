"""
Standard DTU 3D Geometry Evaluation Script for CV-11.

Computes:
  - Accuracy (mm): mean distance from predicted point cloud -> GT surface (<= max_dist)
  - Completeness (mm): mean distance from GT surface -> predicted point cloud (<= max_dist)
  - Overall / Chamfer (mm): (Accuracy + Completeness) / 2.0 (standard DTU Overall metric)
  - Chamfer Sum (mm): Accuracy + Completeness

Matches the official DTU evaluation convention (voxel downsampling 0.2 mm + 20 mm outlier cap,
plus optional ObsMask filtering when the DTU ObsMask .mat file is provided).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def _load_points(ply_path: Path, voxel_size: float = 0.2) -> np.ndarray:
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(ply_path))
    if pcd.is_empty():
        raise RuntimeError(f"Point cloud rỗng: {ply_path}")
    pcd = pcd.remove_non_finite_points()
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if len(pts) == 0:
        raise RuntimeError(f"Không còn điểm hợp lệ sau voxel downsample: {ply_path}")
    return pts


def _apply_dtu_obsmask(pts: np.ndarray, obsmask_mat: Path, plane_mat: Path | None) -> np.ndarray:
    from scipy.io import loadmat

    mask_data = loadmat(str(obsmask_mat))
    obs_mask = mask_data["ObsMask"]
    bb = mask_data["BB"]
    res = float(mask_data["Res"].item())

    # Keep points inside bounding box
    in_bb = np.all((pts >= bb[0]) & (pts <= bb[1]), axis=1)
    pts = pts[in_bb]
    if len(pts) == 0:
        return pts

    idx = np.round((pts - bb[0]) / res).astype(np.int64)
    valid_idx = (
        (idx[:, 0] >= 0) & (idx[:, 0] < obs_mask.shape[0]) &
        (idx[:, 1] >= 0) & (idx[:, 1] < obs_mask.shape[1]) &
        (idx[:, 2] >= 0) & (idx[:, 2] < obs_mask.shape[2])
    )
    pts = pts[valid_idx]
    idx = idx[valid_idx]
    in_obs = obs_mask[idx[:, 0], idx[:, 1], idx[:, 2]] > 0
    pts = pts[in_obs]

    if plane_mat is not None and plane_mat.exists():
        above_mask = loadmat(str(plane_mat))["AbovePlane"]
        idx = np.round((pts - bb[0]) / res).astype(np.int64)
        in_plane = above_mask[idx[:, 0], idx[:, 1], idx[:, 2]] > 0
        pts = pts[in_plane]

    return pts


def evaluate_dtu_pair(
    pred_ply: Path,
    gt_ply: Path,
    voxel_size: float = 0.2,
    max_dist: float = 20.0,
    obsmask_mat: Path | None = None,
    plane_mat: Path | None = None,
) -> dict:
    pred_pts = _load_points(pred_ply, voxel_size=voxel_size)
    gt_pts = _load_points(gt_ply, voxel_size=voxel_size)

    if obsmask_mat is not None and obsmask_mat.exists():
        pred_pts = _apply_dtu_obsmask(pred_pts, obsmask_mat, plane_mat)
        if len(pred_pts) == 0:
            raise RuntimeError("Không còn điểm dự đoán nào nằm trong ObsMask")

    tree_gt = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    d_p2g, _ = tree_gt.query(pred_pts, k=1, workers=-1)
    d_g2p, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    d_p2g_valid = d_p2g[d_p2g <= max_dist]
    d_g2p_valid = d_g2p[d_g2p <= max_dist]

    acc = float(np.mean(d_p2g_valid)) if len(d_p2g_valid) else float("nan")
    comp = float(np.mean(d_g2p_valid)) if len(d_g2p_valid) else float("nan")
    overall = (acc + comp) / 2.0

    return {
        "accuracy_mm": round(acc, 4),
        "completeness_mm": round(comp, 4),
        "overall_chamfer_mm": round(overall, 4),
        "chamfer_sum_mm": round(acc + comp, 4),
        "pred_points": int(len(pred_pts)),
        "gt_points": int(len(gt_pts)),
        "pred_inlier_pct": round(100.0 * len(d_p2g_valid) / max(len(d_p2g), 1), 2),
        "gt_inlier_pct": round(100.0 * len(d_g2p_valid) / max(len(d_g2p), 1), 2),
    }


def append_csv(csv_path: Path, row: dict) -> None:
    headers = [
        "scene", "model", "views", "sampling", "img_size",
        "accuracy_mm", "completeness_mm", "overall_chamfer_mm",
        "vram_peak_gb", "runtime_sec", "notes",
    ]
    write_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in headers})


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate predicted DTU .ply against GT STL .ply")
    p.add_argument("--pred", type=Path, required=True, help="Predicted fused.ply")
    p.add_argument("--gt", type=Path, required=True, help="DTU Ground Truth stlXXX_total.ply")
    p.add_argument("--voxel-size", type=float, default=0.2, help="Voxel downsample size in mm (DTU default: 0.2)")
    p.add_argument("--max-dist", type=float, default=20.0, help="Outlier cap in mm (DTU default: 20.0)")
    p.add_argument("--obsmask", type=Path, default=None, help="Optional DTU ObsMaskXXX_10.mat")
    p.add_argument("--plane", type=Path, default=None, help="Optional DTU PlaneXXX_total.mat")
    p.add_argument("--append-csv", type=Path, default=None, help="Append results to dtu_subset_logs.csv")
    p.add_argument("--scene", default="scan9")
    p.add_argument("--model", default="casmvsnet")
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--sampling", default="uniform", choices=["uniform", "random"])
    p.add_argument("--img-size", default="1152x864")
    p.add_argument("--vram-gb", type=float, default=0.0)
    p.add_argument("--runtime-sec", type=float, default=0.0)
    p.add_argument("--notes", default="")
    args = p.parse_args()

    res = evaluate_dtu_pair(
        pred_ply=args.pred,
        gt_ply=args.gt,
        voxel_size=args.voxel_size,
        max_dist=args.max_dist,
        obsmask_mat=args.obsmask,
        plane_mat=args.plane,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))

    if args.append_csv is not None:
        append_csv(
            args.append_csv,
            {
                "scene": args.scene,
                "model": args.model,
                "views": args.views,
                "sampling": args.sampling,
                "img_size": args.img_size,
                "accuracy_mm": res["accuracy_mm"],
                "completeness_mm": res["completeness_mm"],
                "overall_chamfer_mm": res["overall_chamfer_mm"],
                "vram_peak_gb": round(args.vram_gb, 2),
                "runtime_sec": round(args.runtime_sec, 1),
                "notes": args.notes,
            },
        )
        print(f"Appended row to {args.append_csv}")


if __name__ == "__main__":
    main()
