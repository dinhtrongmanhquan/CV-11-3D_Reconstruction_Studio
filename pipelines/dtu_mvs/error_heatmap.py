"""
3D Geometric Error Heatmap, Camera Frustum Exporter & Mesh Diagnostics (CV-11).

Provides 3 laboratory-grade Computer Vision inspection outputs:
  1. `result_error_heatmap.glb` — per-vertex Euclidean distance error to GT (mm) colored
     smoothly from Teal/Green (0 mm) -> Amber (2 mm) -> Crimson (>= 5 mm), plus error CDF (%).
  2. `cameras_3d.json` — normalized 3D camera frustum vertices & polar angular coverage histogram
     for rendering camera pyramids around the object inside Three.js!
  3. `mesh_diagnostics.json` — exact boundary loops (hole count), surface area, volume, bounding box.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from pipelines.dtu_mvs.export_3d import patch_glb_double_sided_matte


def _error_colormap(err_mm: np.ndarray, max_err_mm: float = 5.0) -> np.ndarray:
    """Map error in [0, max_err_mm] -> RGBA uint8 (Teal #14b8a6 -> Green -> Amber -> Red #ef4444)."""
    t = np.clip(err_mm / max(max_err_mm, 1e-4), 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.55, 1.0], dtype=np.float64)
    cols = np.array([
        [20, 184, 166],   # 0.00 -> Teal (sub-mm precision)
        [42, 215, 118],   # 0.25 -> Green (~1.25 mm)
        [245, 166, 35],   # 0.55 -> Amber (~2.75 mm)
        [239, 68, 68],    # 1.00 -> Red (>= 5.0 mm)
    ], dtype=np.float64)
    rgb = np.zeros((len(t), 3), dtype=np.float64)
    for c in range(3):
        rgb[:, c] = np.interp(t, stops, cols[:, c])
    alpha = np.full((len(t), 1), 255, dtype=np.uint8)
    return np.hstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha])


def compute_error_heatmap_glb(
    verts_world: np.ndarray,
    verts_norm: np.ndarray,
    faces: np.ndarray,
    norms_norm: np.ndarray,
    gt_ply_path: Path,
    out_glb: Path,
    max_err_mm: float = 5.0,
) -> dict[str, Any]:
    """Build per-vertex error heatmap GLB + CDF error statistics (%) against a GT point cloud."""
    import hashlib
    import os
    import tempfile
    import open3d as o3d
    from core.config import CACHE_DIR

    gt_cache_dir = CACHE_DIR / "gt_pts"
    gt_cache_dir.mkdir(parents=True, exist_ok=True)
    st_gt = gt_ply_path.stat()
    cache_sig = hashlib.blake2b(
        f"{gt_ply_path.resolve()}|{st_gt.st_size}|{st_gt.st_mtime_ns}".encode("utf-8"),
        digest_size=6,
    ).hexdigest()
    gt_cache_file = gt_cache_dir / f"{gt_ply_path.stem}_{cache_sig}_90k.npy"
    if gt_cache_file.exists():
        gt_pts = np.load(gt_cache_file).astype(np.float64)
    else:
        gt_pcd = o3d.io.read_point_cloud(str(gt_ply_path))
        gt_pcd = gt_pcd.remove_non_finite_points()
        gt_pcd = gt_pcd.voxel_down_sample(voxel_size=1.2)
        gt_pts = np.asarray(gt_pcd.points, dtype=np.float64)
        if len(gt_pts) > 90000:
            gt_pts = gt_pts[:: max(1, len(gt_pts) // 90000)]
        if len(gt_pts) < 50:
            raise RuntimeError(f"Empty GT point cloud: {gt_ply_path}")
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=str(gt_cache_dir), prefix=".gt_", suffix=".npy", delete=False) as tf:
                np.save(tf, gt_pts.astype(np.float32))
                tmp_name = tf.name
            os.replace(tmp_name, gt_cache_file)
        except Exception:
            if tmp_name:
                Path(tmp_name).unlink(missing_ok=True)
            raise
    if len(gt_pts) < 50:
        raise RuntimeError(f"Empty GT point cloud: {gt_ply_path}")

    tree_gt = cKDTree(gt_pts)
    d_p2g, _ = tree_gt.query(verts_world, k=1, workers=-1)
    tree_pred = cKDTree(verts_world)
    d_g2p, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    vcols = _error_colormap(d_p2g, max_err_mm=max_err_mm)
    tm = trimesh.Trimesh(vertices=verts_norm, faces=faces, vertex_normals=norms_norm, vertex_colors=vcols, process=False)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(patch_glb_double_sided_matte(tm.export(file_type="glb", include_normals=True)))

    # Compute exact percentage metrics at standard thresholds (0.5, 1, 2, 3, 5 mm)
    thresholds = [0.5, 1.0, 2.0, 3.0, 5.0]
    acc_pct = {f"acc_at_{t}mm_pct": round(100.0 * float(np.mean(d_p2g <= t)), 2) for t in thresholds}
    comp_pct = {f"comp_at_{t}mm_pct": round(100.0 * float(np.mean(d_g2p <= t)), 2) for t in thresholds}

    # F-score @ 2mm (%)
    p2 = float(np.mean(d_p2g <= 2.0))
    r2 = float(np.mean(d_g2p <= 2.0))
    f2_pct = round(100.0 * (2.0 * p2 * r2 / max(p2 + r2, 1e-8)), 2)

    # Error histogram bins for Chart.js [0..5+ mm]
    bins = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
    hist_counts, _ = np.histogram(np.clip(d_p2g, 0.0, 19.99), bins=bins)
    hist_pct = [round(100.0 * float(c) / max(len(d_p2g), 1), 2) for c in hist_counts]

    valid_p = d_p2g[d_p2g <= 20.0]
    valid_g = d_g2p[d_g2p <= 20.0]
    mean_acc = float(np.mean(valid_p)) if len(valid_p) else 0.0
    mean_comp = float(np.mean(valid_g)) if len(valid_g) else 0.0

    return {
        "heatmap_glb": out_glb.name,
        "max_err_scale_mm": max_err_mm,
        "accuracy_mm": round(mean_acc, 4),
        "completeness_mm": round(mean_comp, 4),
        "overall_chamfer_mm": round(0.5 * (mean_acc + mean_comp), 4),
        "f_score_2mm_pct": f2_pct,
        **acc_pct,
        **comp_pct,
        "histogram_bins_mm": ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5-10", "10-20"],
        "histogram_pct": hist_pct,
    }


def export_camera_frustums_json(
    views: list[dict[str, Any]],
    R_upright: np.ndarray,
    norm_center: np.ndarray,
    norm_scale: float,
    out_json: Path,
) -> dict[str, Any]:
    """
    Export normalized 3D camera frustums (positions + 4 near-plane corners) & 12-sector
    polar angular coverage stats so Three.js can render exact camera viewpoints around the object!
    """
    cams_out = []
    azimuths = []
    elevations = []

    for v in views:
        ext = v["ext"]
        R, t = ext[:3, :3], ext[:3, 3]
        c_world = -R.T @ t
        fwd_w = R[2, :]
        right_w = R[0, :]
        up_w = -R[1, :]

        # Transform into the exact same upright normalized space as result.glb!
        c_n = ((c_world @ R_upright.T) - norm_center) * norm_scale
        fwd_n = fwd_w @ R_upright.T
        right_n = right_w @ R_upright.T
        up_n = up_w @ R_upright.T
        fwd_n /= max(float(np.linalg.norm(fwd_n)), 1e-8)
        right_n /= max(float(np.linalg.norm(right_n)), 1e-8)
        up_n /= max(float(np.linalg.norm(up_n)), 1e-8)

        # Pull very distant cameras softly onto a clean 1.6..2.4 viewing shell so frustums stay legible in viewport
        c_dist = float(np.linalg.norm(c_n))
        c_vis = c_n * (min(c_dist, 2.2) / max(c_dist, 1e-4))
        f_len = 0.24
        fw, fh = 0.16, 0.12
        fc = c_vis + fwd_n * f_len
        corners = [
            (fc - right_n * fw + up_n * fh).tolist(),
            (fc + right_n * fw + up_n * fh).tolist(),
            (fc + right_n * fw - up_n * fh).tolist(),
            (fc - right_n * fw - up_n * fh).tolist(),
        ]

        az = float(np.degrees(np.arctan2(c_n[0], c_n[2]))) % 360.0
        el = float(np.degrees(np.arcsin(np.clip(c_n[1] / max(c_dist, 1e-6), -1.0, 1.0))))
        azimuths.append(az)
        elevations.append(el)

        cams_out.append({
            "cam_id": int(v["vid"]),
            "pos": [round(float(x), 4) for x in c_vis],
            "fwd": [round(float(x), 4) for x in fwd_n],
            "corners": [[round(float(x), 4) for x in pt] for pt in corners],
            "azimuth_deg": round(az, 1),
            "elevation_deg": round(el, 1),
        })

    # 12 angular sectors of 30 deg each -> coverage %
    sectors = [0] * 12
    for az in azimuths:
        sectors[int(az // 30.0) % 12] += 1
    covered_sectors = sum(1 for c in sectors if c > 0)
    coverage_pct = round(100.0 * covered_sectors / 12.0, 1)

    payload = {
        "num_cameras": len(cams_out),
        "azimuth_coverage_360_pct": coverage_pct,
        "covered_sectors_12": covered_sectors,
        "sector_counts": sectors,
        "sector_labels": [f"{i*30}°" for i in range(12)],
        "cameras": cams_out,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def compute_mesh_diagnostics(tm: trimesh.Trimesh, scale_factor_to_mm: float = 1.0) -> dict[str, Any]:
    """Compute exact geometric diagnostics: boundary edges, exact hole loops, area, bbox, watertight."""
    edges = np.sort(np.vstack([tm.faces[:, [0, 1]], tm.faces[:, [1, 2]], tm.faces[:, [2, 0]]]), axis=1)
    uniq_edges, counts = np.unique(edges, axis=0, return_counts=True)
    bnd_edges = uniq_edges[counts == 1]

    # Count distinct connected boundary loops (= actual open holes!)
    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in bnd_edges:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))
    visited = set()
    hole_loops = 0
    for node in adj:
        if node in visited:
            continue
        hole_loops += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    stack.append(nb)

    extents = tm.extents.tolist()
    real_extents_mm = [round(float(x * scale_factor_to_mm), 2) for x in extents]
    area_mm2 = round(float(tm.area * (scale_factor_to_mm ** 2)), 2)
    vol_mm3 = round(float(abs(tm.volume) * (scale_factor_to_mm ** 3)), 2) if tm.is_watertight else None

    return {
        "vertices": int(len(tm.vertices)),
        "faces": int(len(tm.faces)),
        "boundary_edges": int(len(bnd_edges)),
        "hole_loops": int(hole_loops),
        "watertight": bool(tm.is_watertight),
        "extents_norm": [round(float(x), 4) for x in extents],
        "extents_mm": real_extents_mm,
        "surface_area_mm2": area_mm2,
        "volume_mm3": vol_mm3,
        "scale_unit_to_mm": round(float(scale_factor_to_mm), 3),
    }
