"""
Multi-Object Detection & Instance Segmentation on Video Frames (CV-11).

Primary detector: YOLOv8n-seg (PyTorch CUDA, ~6.7 MB weights, ~0.25 GB VRAM on RTX 3050).
Auxiliary salient-object detector: Contour / GrabCut foreground region proposals so
custom non-COCO objects (e.g. DTU tabletop statues, mechanical parts) are ALSO selectable!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import YOLO_SEG_WEIGHTS, ensure_directories  # noqa: E402

_YOLO_MODEL = None

#Distinct readable BGR colors for overlay drawing
PALETTE_BGR = [
    (118, 215, 42),
    (246, 130, 59),
    (35, 166, 245),
    (180, 90, 235),
    (80, 210, 230),
    (95, 110, 245),
    (160, 220, 70),
    (220, 140, 240),
]


def _load_yolo():
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    ensure_directories()
    try:
        from ultralytics import YOLO
        weights_path = YOLO_SEG_WEIGHTS
        if weights_path.exists() and weights_path.stat().st_size > 1_000_000:
            _YOLO_MODEL = YOLO(str(weights_path))
        else:
            # Download into D:\...\models\video\yolov8n-seg.pt cleanly
            model = YOLO("yolov8n-seg.pt")
            src = Path("yolov8n-seg.pt")
            if src.exists() and not weights_path.exists():
                weights_path.parent.mkdir(parents=True, exist_ok=True)
                src.replace(weights_path)
                model = YOLO(str(weights_path))
            _YOLO_MODEL = model
        return _YOLO_MODEL
    except Exception:
        return None


def _salient_fallback_detections(img_bgr: np.ndarray, existing_boxes: list[list[int]]) -> list[dict[str, Any]]:
    """
    Detect distinct salient foreground objects via adaptive thresholding + contour clustering.
    Ensures non-COCO custom objects (statues, toys, boxes, DTU scans) are still detectable & clickable!
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Combine edge magnitude + color contrast against border background estimate
    border = np.concatenate([
        img_bgr[0, :, :], img_bgr[-1, :, :], img_bgr[:, 0, :], img_bgr[:, -1, :]
    ], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    dist_bg = np.linalg.norm(img_bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
    thr = max(28.0, float(np.percentile(dist_bg, 68)))
    fg = (dist_bg > thr).astype(np.uint8) * 255

    edges = cv2.Canny(blur, 45, 130)
    fg = cv2.bitwise_or(fg, cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    proposals = []
    min_area = 0.015 * h * w
    max_area = 0.88 * h * w
    for cnt in contours[:6]:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        x1, y1, x2, y2 = x, y, x + bw, y + bh
        # Skip if heavily overlapping an existing YOLO box
        dup = False
        for eb in existing_boxes:
            ix1, iy1 = max(x1, eb[0]), max(y1, eb[1])
            ix2, iy2 = min(x2, eb[2]), min(y2, eb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = bw * bh + (eb[2] - eb[0]) * (eb[3] - eb[1]) - inter
            if union > 0 and inter / union > 0.55:
                dup = True
                break
        if dup:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
        proposals.append({
            "class_id": -1,
            "class_name": "salient_object",
            "confidence": round(min(0.82, 0.45 + float(area / (h * w))), 3),
            "bbox_px": [int(x1), int(y1), int(x2), int(y2)],
            "bbox_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            "area_ratio": round(float(np.mean(mask > 0)), 4),
            "source": "salient_proposal",
            "_mask": mask,
        })
    return proposals


def detect_objects_in_frame(
    image_path: Path,
    out_dir: Path | None = None,
    conf_thres: float = 0.22,
    include_salient_fallback: bool = True,
) -> dict[str, Any]:
    """
    Detect all objects in a single video frame and optionally save annotated preview + masks.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Không đọc được frame: {image_path}")
    h, w = img_bgr.shape[:2]

    detections: list[dict[str, Any]] = []
    existing_boxes: list[list[int]] = []
    engine = "salient_fallback"

    model = _load_yolo()
    if model is not None:
        engine = "yolov8n-seg"
        results = model.predict(img_bgr, conf=conf_thres, imgsz=640, verbose=False)
        if results and len(results) > 0:
            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            masks = res.masks
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                mask_data = masks.data.cpu().numpy() if masks is not None else None

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w - 1, x2), min(h - 1, y2)
                    if mask_data is not None and i < len(mask_data):
                        m = cv2.resize(mask_data[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                        mask_u8 = (m >= 0.45).astype(np.uint8) * 255
                    else:
                        mask_u8 = np.zeros((h, w), dtype=np.uint8)
                        mask_u8[y1:y2, x1:x2] = 255

                    existing_boxes.append([x1, y1, x2, y2])
                    detections.append({
                        "class_id": int(clss[i]),
                        "class_name": str(names.get(int(clss[i]), f"class_{clss[i]}")),
                        "confidence": round(float(confs[i]), 3),
                        "bbox_px": [x1, y1, x2, y2],
                        "bbox_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                        "area_ratio": round(float(np.mean(mask_u8 > 0)), 4),
                        "source": "yolov8n-seg",
                        "_mask": mask_u8,
                    })

    if include_salient_fallback and len(detections) < 3:
        detections.extend(_salient_fallback_detections(img_bgr, existing_boxes))

    # Assign sequential det_id and save masks + overlay visualization
    overlay = img_bgr.copy()
    mask_dir = (out_dir / "detect_masks") if out_dir is not None else None
    if mask_dir is not None:
        mask_dir.mkdir(parents=True, exist_ok=True)

    clean_dets = []
    for idx, det in enumerate(detections):
        mask_u8 = det.pop("_mask")
        det["det_id"] = idx
        color = PALETTE_BGR[idx % len(PALETTE_BGR)]
        det["color_hex"] = f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}"

        # Blend mask on overlay
        m_bool = mask_u8 > 0
        if np.any(m_bool):
            overlay[m_bool] = (overlay[m_bool].astype(np.float32) * 0.62 + np.array(color, dtype=np.float32) * 0.38).astype(np.uint8)
            cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, color, 2)

        x1, y1, x2, y2 = det["bbox_px"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f"#{idx} {det['class_name']} ({det['confidence']:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(overlay, (x1, max(0, y1 - th - 8)), (min(w, x1 + tw + 8), y1), color, -1)
        cv2.putText(overlay, label, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 18, 25), 2, cv2.LINE_AA)

        if mask_dir is not None:
            mpath = mask_dir / f"det_{idx:02d}.png"
            cv2.imwrite(str(mpath), mask_u8)
            det["mask_file"] = mpath.name

        clean_dets.append(det)

    overlay_path = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = out_dir / "detect_overlay.jpg"
        cv2.imwrite(str(overlay_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    result = {
        "engine": engine,
        "image": image_path.name,
        "width": w,
        "height": h,
        "num_detections": len(clean_dets),
        "overlay_file": overlay_path.name if overlay_path else None,
        "detections": clean_dets,
    }
    if out_dir is not None:
        (out_dir / "detections.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 Video Frame Multi-Object Detector")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.22)
    args = p.parse_args()
    res = detect_objects_in_frame(args.image, args.out_dir, conf_thres=args.conf)
    print("DETECT_OK:", json.dumps({k: v for k, v in res.items() if k != "detections"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
