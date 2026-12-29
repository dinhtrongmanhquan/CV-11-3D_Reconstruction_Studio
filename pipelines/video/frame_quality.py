"""
Smart Frame Quality Scoring for Video-to-3D (CV-11).
Scores every segmented frame on:
  1. Object-region sharpness (Laplacian variance -> detects motion blur!)
  2. Perceptual dHash (detects near-duplicate frames!)
  3. Object size / area ratio & border clipping penalty
  4. Occlusion / tracking confidence score
  5. Compact ORB / color viewpoint descriptor for viewpoint novelty ranking
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _dhash_64(gray_u8: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray_u8, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def _orb_descriptor(gray_u8: np.ndarray, mask: np.ndarray | None = None):
    orb = cv2.ORB_create(nfeatures=400)
    kps, desc = orb.detectAndCompute(gray_u8, mask)
    return kps, desc


def score_candidate_frames(
    frames_meta: list[dict[str, Any]],
    seg_result: dict[str, Any],
    blur_threshold: float = 35.0,
) -> list[dict[str, Any]]:
    """Compute per-frame quality metrics & descriptors without dropping metadata."""
    scored: list[dict[str, Any]] = []
    seg_by_idx = {int(r["frame_idx"]): r for r in seg_result["frames"]}

    for fm in frames_meta:
        fidx = int(fm["frame_idx"])
        srec = seg_by_idx.get(fidx)
        if not srec or not srec.get("object_mask_path"):
            scored.append({
                "frame_idx": fidx,
                "timestamp_sec": fm["timestamp_sec"],
                "filename": fm["filename"],
                "usable": False,
                "reject_reason": "tracking_lost",
                "quality_score": 0.0,
                "sharpness": 0.0,
                "area_ratio": 0.0,
                "occluded": True,
            })
            continue

        img = cv2.imread(fm["path"])
        mask = cv2.imread(srec["object_mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            scored.append({
                "frame_idx": fidx,
                "timestamp_sec": fm["timestamp_sec"],
                "filename": fm["filename"],
                "usable": False,
                "reject_reason": "unreadable_frame",
                "quality_score": 0.0,
                "sharpness": 0.0,
                "area_ratio": 0.0,
                "occluded": True,
            })
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Sharpness evaluated specifically inside the object bbox (ignores intentional background bokeh!)
        x1, y1, x2, y2 = srec["bbox_px"]
        bx1, by1, bx2, by2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        crop_gray = gray[by1:by2, bx1:bx2]
        if crop_gray.size < 64:
            crop_gray = gray
        lap_var = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
        is_blurry = lap_var < blur_threshold

        # Border truncation check
        border_touch = int(x1 <= 3) + int(y1 <= 3) + int(x2 >= w - 4) + int(y2 >= h - 4)
        area_ratio = float(srec["area_ratio"])
        too_small = area_ratio < 0.015

        # Composite intrinsic quality score [0..100]
        sharp_norm = min(1.0, lap_var / 220.0)
        size_norm = float(np.clip((area_ratio - 0.015) / 0.25, 0.0, 1.0))
        conf_norm = float(np.clip(srec.get("confidence", 0.5), 0.0, 1.0))
        occ_pen = 0.65 if srec["status"] == "occluded" else 1.0
        border_pen = max(0.55, 1.0 - 0.14 * border_touch)
        q_score = round(100.0 * (0.45 * sharp_norm + 0.25 * size_norm + 0.30 * conf_norm) * occ_pen * border_pen, 1)

        dhash = _dhash_64(crop_gray)
        # Compact viewpoint feature vector (normalized 16x16 masked RGB)
        crop_bgr = img[by1:by2, bx1:bx2]
        if crop_bgr.size == 0:
            crop_bgr = img
        vfeat = cv2.resize(crop_bgr, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        vfeat /= max(float(np.linalg.norm(vfeat)), 1e-6)

        kps, orb_desc = _orb_descriptor(gray, mask)

        reject_reason = None
        if is_blurry:
            reject_reason = "blurry"
        elif too_small:
            reject_reason = "object_too_small"

        scored.append({
            "frame_idx": fidx,
            "timestamp_sec": fm["timestamp_sec"],
            "filename": fm["filename"],
            "path": fm["path"],
            "object_mask_path": srec["object_mask_path"],
            "isolated_rgb_path": srec["isolated_rgb_path"],
            "usable": reject_reason is None,
            "reject_reason": reject_reason,
            "is_blurry": bool(is_blurry),
            "sharpness": round(lap_var, 1),
            "area_ratio": round(area_ratio, 4),
            "confidence": float(srec.get("confidence", 0.0)),
            "border_touch_sides": border_touch,
            "occluded": srec["status"] == "occluded",
            "orb_keypoints": len(kps) if kps is not None else 0,
            "quality_score": q_score,
            "_dhash": dhash,
            "_vfeat": vfeat,
            "_orb_desc": orb_desc,
        })

    return scored
