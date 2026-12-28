"""
Animal 3D Canonical Pose Estimation & Bilateral Symmetry Alignment (CV-11).
Aligns partial animal 3D point clouds into canonical orientation (X=body length, Y=up, Z=width)
using PCA principal axes and measures left-right symmetry confidence before shape completion.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def estimate_canonical_animal_pose(points: np.ndarray) -> dict[str, Any]:
    """
    Estimate canonical bounding box, principal body axes, scale, and bilateral symmetry score
    from a 3D partial animal point cloud.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 10:
        return {
            "center": [0.0, 0.0, 0.0],
            "scale": 1.0,
            "axes": np.eye(3).tolist(),
            "extents": [1.0, 1.0, 1.0],
            "symmetry_score": 0.0,
        }

    center = np.mean(pts, axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending: axis 0 = longest (body X), axis 1 = vertical (Y), axis 2 = lateral width (Z)
    order = np.argsort(eigvals)[::-1]
    R = eigvecs[:, order].T  # rows = principal axes
    if np.linalg.det(R) < 0:
        R[2] *= -1.0

    local = centered @ R.T
    lo, hi = np.percentile(local, [2, 98], axis=0)
    extents = np.maximum(hi - lo, 1e-4)
    scale = float(np.max(extents))

    # Bilateral symmetry check across Z=0 plane
    pos_z = np.sum(local[:, 2] >= 0)
    neg_z = np.sum(local[:, 2] < 0)
    balance = min(pos_z, neg_z) / max(pos_z, neg_z, 1)

    return {
        "center": [round(float(x), 4) for x in center],
        "scale": round(scale, 4),
        "axes": [[round(float(v), 5) for v in row] for row in R],
        "extents": [round(float(x), 4) for x in extents],
        "symmetry_balance": round(float(balance), 3),
        "num_points": int(len(pts)),
    }
