"""
Object Segmentation & Edge-Preserving Mask Generation for Video-to-3D (CV-11).

Generates per-frame:
  - object_mask (binary PNG: 255 = foreground object, 0 = background, edge-preserved with gentle margin)
  - background_mask (inverse binary PNG: 255 = static background, 0 = foreground object)
  - masked_rgb (object isolated cleanly for visual review)
  - per-frame confidence, bbox, track_id, area_ratio, boundary_sharpness
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def refine_and_export_masks(
    frames_meta: list[dict[str, Any]],
    tracking_result: dict[str, Any],
    out_dir: Path,
    edge_margin_px: int = 4,
) -> dict[str, Any]:
    obj_dir = out_dir / "object_masks"
    bg_dir = out_dir / "background_masks"
    iso_dir = out_dir / "isolated_rgb"
    for d in (obj_dir, bg_dir, iso_dir):
        d.mkdir(parents=True, exist_ok=True)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_margin_px + 1, 2 * edge_margin_px + 1))

    seg_records = []
    preview_tiles = []

    for rec in tracking_result["frames"]:
        fidx = int(rec["frame_idx"])
        raw_p = rec.get("raw_mask_path")
        if rec["status"] == "lost" or not raw_p or not Path(raw_p).exists():
            seg_records.append({
                "frame_idx": fidx,
                "status": "lost",
                "track_id": rec["track_id"],
                "confidence": 0.0,
                "bbox_px": None,
                "object_mask_path": None,
                "background_mask_path": None,
                "isolated_rgb_path": None,
                "area_ratio": 0.0,
                "edge_score": 0.0,
            })
            continue

        img_bgr = cv2.imread(frames_meta[fidx]["path"])
        raw_m = cv2.imread(raw_p, cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or raw_m is None:
            seg_records.append({
                "frame_idx": fidx,
                "status": "lost",
                "track_id": rec["track_id"],
                "confidence": 0.0,
                "bbox_px": None,
                "object_mask_path": None,
                "background_mask_path": None,
                "isolated_rgb_path": None,
                "area_ratio": 0.0,
                "edge_score": 0.0,
            })
            continue
        h, w = img_bgr.shape[:2]
        if raw_m.shape[:2] != (h, w):
            raw_m = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_NEAREST)

        # Edge-preserving mask cleanup: close interior holes, keep largest connected component, add 4px geometric safety margin
        m = ((raw_m > 127).astype(np.uint8)) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel_close)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(areas.max())
            keep = np.zeros_like(m)
            for lid in range(1, num_labels):
                if stats[lid, cv2.CC_STAT_AREA] >= max(120, int(0.15 * max_area)):
                    keep[labels == lid] = 255
            if not np.any(keep):
                keep[labels == (1 + int(np.argmax(areas)))] = 255
            m = keep
        if edge_margin_px > 0:
            m = cv2.dilate(m, kernel_dilate, iterations=1)

        bg_m = cv2.bitwise_not(m)

        # Measure edge alignment score (Sobel gradient magnitude along mask boundary)
        bnd = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        edge_score = float(np.mean(gmag[bnd])) if np.any(bnd) else 0.0

        # Isolated object RGB preview against clean charcoal backdrop
        iso = np.full_like(img_bgr, (24, 28, 36))
        iso[m > 0] = img_bgr[m > 0]

        obj_path = obj_dir / f"obj_{fidx:04d}.png"
        bg_path = bg_dir / f"bg_{fidx:04d}.png"
        iso_path = iso_dir / f"iso_{fidx:04d}.jpg"
        cv2.imwrite(str(obj_path), m)
        cv2.imwrite(str(bg_path), bg_m)
        cv2.imwrite(str(iso_path), iso, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        ys, xs = np.where(m > 0)
        bbox = [int(xs.min()), int(ys.min()), min(w, int(xs.max()) + 1), min(h, int(ys.max()) + 1)] if len(xs) > 0 else rec["bbox_px"]

        seg_records.append({
            "frame_idx": fidx,
            "timestamp_sec": rec["timestamp_sec"],
            "frame_file": rec["frame_file"],
            "status": rec["status"],
            "track_id": rec["track_id"],
            "confidence": rec["confidence"],
            "bbox_px": bbox,
            "object_mask_path": str(obj_path),
            "background_mask_path": str(bg_path),
            "isolated_rgb_path": str(iso_path),
            "area_ratio": round(float(np.mean(m > 0)), 4),
            "edge_score": round(edge_score, 2),
        })
        if len(preview_tiles) < 8:
            t = cv2.resize(iso, (320, 220))
            cv2.putText(t, f"Seg F{fidx} ({100*np.mean(m>0):.1f}%)", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (118, 215, 42), 2, cv2.LINE_AA)
            preview_tiles.append(t)

    seg_preview = out_dir / "segmentation_preview.jpg"
    if preview_tiles:
        while len(preview_tiles) < 8:
            preview_tiles.append(np.zeros((220, 320, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(preview_tiles[:4]), np.hstack(preview_tiles[4:8])])
        cv2.imwrite(str(seg_preview), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    valid_segs = [r for r in seg_records if r["object_mask_path"] is not None]
    mean_edge = round(float(np.mean([r["edge_score"] for r in valid_segs])), 2) if valid_segs else 0.0
    mean_area = round(float(np.mean([r["area_ratio"] for r in valid_segs])), 4) if valid_segs else 0.0

    summary = {
        "valid_segmented_frames": len(valid_segs),
        "total_frames": len(seg_records),
        "mean_object_area_ratio": mean_area,
        "mean_boundary_edge_score": mean_edge,
        "segmentation_preview": seg_preview.name if preview_tiles else None,
        "frames": seg_records,
    }
    (out_dir / "segmentation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
