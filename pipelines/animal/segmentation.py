"""
Animal Detection & Segmentation Module (CV-11).
Filters YOLOv8n-seg detections for COCO animal classes (dog, cat, horse, sheep, cow,
elephant, bear, zebra, giraffe, bird) with salient fallback for custom animal figurines/photos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipelines.video.object_detection import detect_objects_in_frame

ANIMAL_COCO_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "teddy bear"
}


def segment_animal_image(image_path: Path, out_dir: Path, preferred_species: str | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    det = detect_objects_in_frame(image_path, out_dir=out_dir, conf_thres=0.18, include_salient_fallback=True)
    dets = det.get("detections", [])

    animal_dets = [d for d in dets if d["class_name"].lower() in ANIMAL_COCO_CLASSES]
    chosen = None
    if preferred_species and preferred_species.lower() != "auto":
        pref = preferred_species.lower()
        for d in animal_dets:
            if pref in d["class_name"].lower():
                chosen = d
                break
    if chosen is None and animal_dets:
        chosen = max(animal_dets, key=lambda d: d["confidence"] * (0.5 + d["area_ratio"]))
    if chosen is None and dets:
        chosen = max(dets, key=lambda d: d["confidence"] * (0.5 + d["area_ratio"]))

    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if chosen is not None and chosen.get("mask_file"):
        mp = out_dir / "detect_masks" / chosen["mask_file"]
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if np.sum(mask > 0) < 50:
        mask[h // 6: 5 * h // 6, w // 6: 5 * w // 6] = 255

    iso = np.full_like(img, (18, 22, 32))
    iso[mask > 0] = img[mask > 0]
    mask_out = out_dir / "animal_mask.png"
    iso_out = out_dir / "animal_segmented.jpg"
    cv2.imwrite(str(mask_out), mask)
    cv2.imwrite(str(iso_out), iso, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    res = {
        "detected_species": chosen["class_name"] if chosen else (preferred_species or "unknown_animal"),
        "confidence": chosen["confidence"] if chosen else 0.5,
        "area_ratio": round(float(np.mean(mask > 0)), 4),
        "mask_file": mask_out.name,
        "segmented_file": iso_out.name,
        "overlay_file": det.get("overlay_file"),
    }
    (out_dir / "animal_seg.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res
