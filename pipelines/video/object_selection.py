"""
Interactive Object Selection by Click (x, y), Detection ID, or Text Description (CV-11).
Supports Vietnamese + English object name aliases and GrabCut click fallback when user clicks
a custom object outside COCO classes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Bilingual class alias map for text-based selection
TEXT_ALIASES: dict[str, list[str]] = {
    "chair": ["chair", "ghe", "ghế", "armchair", "stool"],
    "car": ["car", "xe", "oto", "ô tô", "vehicle", "truck", "bus"],
    "dog": ["dog", "cho", "chó", "puppy", "cún"],
    "cat": ["cat", "meo", "mèo", "kitten"],
    "horse": ["horse", "ngua", "ngựa"],
    "cow": ["cow", "bo", "bò"],
    "sheep": ["sheep", "cuu", "cừu"],
    "bear": ["bear", "gau", "gấu"],
    "elephant": ["elephant", "voi"],
    "bird": ["bird", "chim"],
    "bottle": ["bottle", "chai", "lọ"],
    "cup": ["cup", "coc", "cốc", "ly", "mug"],
    "dining table": ["table", "ban", "bàn", "desk"],
    "potted plant": ["plant", "cay", "cây", "chậu cây"],
    "person": ["person", "nguoi", "người", "human"],
    "backpack": ["backpack", "balo", "túi"],
    "vase": ["vase", "binh", "bình"],
    "teddy bear": ["teddy", "gấu bông", "thú bông"],
    "book": ["book", "sach", "sách"],
    "laptop": ["laptop", "may tinh", "máy tính"],
    "salient_object": ["object", "vat the", "vật thể", "statue", "tượng", "model"],
}


def _match_text_class(class_name: str, query: str) -> bool:
    q = query.strip().lower()
    cn = class_name.strip().lower()
    if not q:
        return False
    if q in cn or cn in q:
        return True
    for canon, aliases in TEXT_ALIASES.items():
        if cn == canon or cn in aliases:
            if any(q in a or a in q for a in aliases):
                return True
    return False


def _grabcut_from_click(img_bgr: np.ndarray, norm_x: float, norm_y: float) -> tuple[list[int], np.ndarray]:
    """Generate a clean object bbox + mask around a user click via OpenCV GrabCut."""
    h, w = img_bgr.shape[:2]
    cx = int(np.clip(round(norm_x * w), 1, w - 2))
    cy = int(np.clip(round(norm_y * h), 1, h - 2))

    half_w = max(28, int(w * 0.18))
    half_h = max(28, int(h * 0.22))
    x1 = max(2, cx - half_w)
    y1 = max(2, cy - half_h)
    x2 = min(w - 3, cx + half_w)
    y2 = min(h - 3, cy + half_h)

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, mask, (x1, y1, max(10, x2 - x1), max(10, y2 - y1)), bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if np.sum(fg > 0) < 0.005 * h * w:
            raise RuntimeError("GrabCut empty")
    except Exception:
        fg = np.zeros((h, w), np.uint8)
        cv2.ellipse(fg, (cx, cy), (half_w // 2, half_h // 2), 0, 0, 360, 255, -1)

    ys, xs = np.where(fg > 0)
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return [bx1, by1, bx2, by2], fg


def select_target_object(
    image_path: Path,
    detections_result: dict[str, Any],
    detect_dir: Path,
    det_id: int | None = None,
    click_xy: tuple[float, float] | None = None,
    text_query: str | None = None,
) -> dict[str, Any]:
    """
    Resolve the user's target object selection into a canonical selection dict:
      {selection_mode, det_id, class_name, confidence, bbox_px, bbox_norm, mask_path}
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh {image_path}")
    h, w = img_bgr.shape[:2]
    dets = detections_result.get("detections", [])
    mask_dir = detect_dir / "detect_masks"

    chosen = None
    mode = "none"

    # 1. Explicit detection ID
    if det_id is not None:
        for d in dets:
            if int(d["det_id"]) == int(det_id):
                chosen = d
                mode = "det_id"
                break

    # 2. Direct click (norm_x, norm_y) on video frame
    if chosen is None and click_xy is not None:
        nx, ny = float(click_xy[0]), float(click_xy[1])
        px, py = int(round(nx * w)), int(round(ny * h))
        candidates = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox_px"]
            inside_box = (x1 <= px <= x2) and (y1 <= py <= y2)
            mfile = d.get("mask_file")
            inside_mask = False
            if mfile and (mask_dir / mfile).exists():
                m = cv2.imread(str(mask_dir / mfile), cv2.IMREAD_GRAYSCALE)
                if m is not None and 0 <= py < m.shape[0] and 0 <= px < m.shape[1]:
                    inside_mask = bool(m[py, px] > 0)
            if inside_mask or inside_box:
                # Prefer mask hit and smaller (more specific) enclosing box
                area = max(1, (x2 - x1) * (y2 - y1))
                candidates.append((0 if inside_mask else 1, area, d))
        if candidates:
            candidates.sort(key=lambda t: (t[0], t[1]))
            chosen = candidates[0][2]
            mode = "click_hit"
        else:
            # Click fell outside YOLO boxes -> create interactive GrabCut target!
            bbox_px, fg_mask = _grabcut_from_click(img_bgr, nx, ny)
            mask_dir.mkdir(parents=True, exist_ok=True)
            custom_mask_path = mask_dir / "selected_click_grabcut.png"
            cv2.imwrite(str(custom_mask_path), fg_mask)
            x1, y1, x2, y2 = bbox_px
            return {
                "selection_mode": "click_grabcut",
                "det_id": -1,
                "class_name": "custom_clicked_object",
                "confidence": 0.80,
                "bbox_px": bbox_px,
                "bbox_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                "mask_path": str(custom_mask_path),
            }

    # 3. Text description query (Vietnamese / English)
    if chosen is None and text_query and text_query.strip():
        matches = [d for d in dets if _match_text_class(d["class_name"], text_query)]
        if matches:
            matches.sort(key=lambda d: d["confidence"], reverse=True)
            chosen = matches[0]
            mode = "text_query"
        else:
            raise ValueError(f"Không tìm thấy vật thể khớp mô tả '{text_query}' trong frame hiện tại.")

    # Fallback: pick highest-confidence largest central object
    if chosen is None:
        if not dets:
            raise ValueError("Không phát hiện vật thể nào trong frame; vui lòng click trực tiếp lên vật thể.")
        chosen = max(dets, key=lambda d: d["confidence"] * (0.5 + d.get("area_ratio", 0.1)))
        mode = "auto_top"

    mpath = (mask_dir / chosen["mask_file"]) if chosen.get("mask_file") else None
    if mpath is None or not mpath.exists():
        mask_dir.mkdir(parents=True, exist_ok=True)
        mpath = mask_dir / f"selected_det_{chosen['det_id']}.png"
        m = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = chosen["bbox_px"]
        m[y1:y2, x1:x2] = 255
        cv2.imwrite(str(mpath), m)

    return {
        "selection_mode": mode,
        "det_id": int(chosen["det_id"]),
        "class_name": str(chosen["class_name"]),
        "confidence": float(chosen["confidence"]),
        "bbox_px": list(chosen["bbox_px"]),
        "bbox_norm": list(chosen["bbox_norm"]),
        "mask_path": str(mpath),
    }
