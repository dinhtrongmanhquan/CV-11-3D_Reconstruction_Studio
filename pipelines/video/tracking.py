"""
Persistent-ID Object Tracking & Re-Association across Video Frames (CV-11).

Tracks the ONE user-selected target object across all working frames (both forward & backward
from the selection anchor frame!) using:
  1. YOLOv8n-seg detections per frame + IoU + HSV color-histogram appearance matching + velocity prediction
  2. Automatic occlusion & exit/re-entry detection (`status`: tracked | occluded | lost)
  3. Non-COCO fallback via appearance template matching + GrabCut mask refinement
  4. User re-selection hook (`anchor_frame_idx`) if tracking is ever lost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipelines.video.object_detection import _load_yolo  # noqa: E402


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(area_a + area_b - inter, 1))


def _hsv_histogram(img_bgr: np.ndarray, bbox: list[int], mask: np.ndarray | None = None) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, bbox[0]), max(0, bbox[1])
    x2, y2 = min(w, bbox[2]), min(h, bbox[3])
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return np.zeros((24 * 16,), dtype=np.float32)
    crop = img_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m_crop = mask[y1:y2, x1:x2] if (mask is not None and mask.shape[:2] == (h, w)) else None
    hist = cv2.calcHist([hsv], [0, 1], m_crop, [24, 16], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
    s = float(hist.sum())
    return hist / max(s, 1e-6)


def _hist_sim(h1: np.ndarray, h2: np.ndarray) -> float:
    if h1.sum() <= 0 or h2.sum() <= 0:
        return 0.0
    # Bhattacharyya similarity (1.0 = identical, 0.0 = completely different)
    bc = float(np.sum(np.sqrt(np.maximum(h1 * h2, 0.0))))
    return float(np.clip(bc, 0.0, 1.0))


def _grabcut_refine_bbox(img_bgr: np.ndarray, bbox: list[int]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1 = max(1, bbox[0]), max(1, bbox[1])
    x2, y2 = min(w - 2, bbox[2]), min(h - 2, bbox[3])
    if x2 - x1 < 8 or y2 - y1 < 8:
        m = np.zeros((h, w), dtype=np.uint8)
        m[y1:y2, x1:x2] = 255
        return m
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if np.sum(fg > 0) > 0.08 * (x2 - x1) * (y2 - y1):
            return fg
    except Exception:
        pass
    m = np.zeros((h, w), dtype=np.uint8)
    m[y1:y2, x1:x2] = 255
    return m


def _template_track_bbox(
    prev_bgr: np.ndarray,
    prev_bbox: list[int],
    curr_bgr: np.ndarray,
    ref_hist: np.ndarray,
) -> tuple[list[int] | None, float]:
    """Appearance + local window normalized correlation fallback for non-COCO custom objects."""
    h, w = curr_bgr.shape[:2]
    px1, py1, px2, py2 = prev_bbox
    bw, bh = max(8, px2 - px1), max(8, py2 - py1)
    if bw >= w - 4 or bh >= h - 4:
        return prev_bbox, 0.72

    tpl = prev_bgr[max(0, py1):min(h, py2), max(0, px1):min(w, px2)]
    if tpl.size == 0 or tpl.shape[0] < 6 or tpl.shape[1] < 6:
        return None, 0.0

    # Search window +/- 35% of object size around previous position
    pad_x, pad_y = max(32, int(bw * 0.45)), max(32, int(bh * 0.45))
    sx1, sy1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
    sx2, sy2 = min(w, px2 + pad_x), min(h, py2 + pad_y)
    roi = curr_bgr[sy1:sy2, sx1:sx2]
    if roi.shape[0] <= tpl.shape[0] or roi.shape[1] <= tpl.shape[1]:
        return prev_bbox, 0.65

    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    nx1 = sx1 + max_loc[0]
    ny1 = sy1 + max_loc[1]
    cand_box = [nx1, ny1, min(w - 1, nx1 + tpl.shape[1]), min(h - 1, ny1 + tpl.shape[0])]
    hsim = _hist_sim(_hsv_histogram(curr_bgr, cand_box), ref_hist)
    score = 0.55 * max(0.0, float(max_val)) + 0.45 * hsim
    if score < 0.35:
        return None, round(score, 3)
    return cand_box, round(min(0.95, score), 3)


def track_selected_object(
    frames_meta: list[dict[str, Any]],
    selection: dict[str, Any],
    anchor_frame_idx: int,
    out_dir: Path,
    track_id: int = 1,
) -> dict[str, Any]:
    """
    Track selected object across all working frames (bidirectionally from anchor_frame_idx).
    Writes raw masks into `out_dir/track_masks/` and returns full tracking manifest + stability stats.
    """
    n = len(frames_meta)
    anchor_idx = max(0, min(int(anchor_frame_idx), n - 1))
    target_cls = selection["class_name"]
    is_coco_target = target_cls not in ("salient_object", "custom_clicked_object")

    anchor_img = cv2.imread(frames_meta[anchor_idx]["path"])
    if anchor_img is None:
        raise FileNotFoundError(f"Unreadable anchor frame: {frames_meta[anchor_idx]['path']}")
    h, w = anchor_img.shape[:2]
    anchor_mask = cv2.imread(selection["mask_path"], cv2.IMREAD_GRAYSCALE)
    if anchor_mask is None or anchor_mask.shape[:2] != (h, w):
        anchor_mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = selection["bbox_px"]
        anchor_mask[y1:y2, x1:x2] = 255

    anchor_bbox = list(selection["bbox_px"])
    anchor_hist = _hsv_histogram(anchor_img, anchor_bbox, anchor_mask)
    anchor_area = max(1.0, float(np.sum(anchor_mask > 0)))

    # Pre-run YOLOv8n-seg once per frame if target is a COCO class (batched/fast: ~20ms/frame on RTX 3050!)
    yolo_per_frame: dict[int, list[dict[str, Any]]] = {}
    model = _load_yolo() if is_coco_target else None
    if model is not None:
        for f in frames_meta:
            fidx = int(f["frame_idx"])
            im = cv2.imread(f["path"])
            if im is None:
                yolo_per_frame[fidx] = []
                continue
            preds = model.predict(im, conf=0.18, imgsz=640, verbose=False)
            cand_list = []
            if preds and len(preds) > 0 and preds[0].boxes is not None:
                res = preds[0]
                names = res.names or {}
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                mdata = res.masks.data.cpu().numpy() if res.masks is not None else None
                for k in range(len(xyxy)):
                    cname = str(names.get(int(clss[k]), ""))
                    bx = [max(0, int(round(xyxy[k][0]))), max(0, int(round(xyxy[k][1]))),
                          min(w - 1, int(round(xyxy[k][2]))), min(h - 1, int(round(xyxy[k][3])))]
                    if mdata is not None and k < len(mdata):
                        mk = (cv2.resize(mdata[k].astype(np.float32), (w, h)) >= 0.45).astype(np.uint8) * 255
                    else:
                        mk = np.zeros((h, w), dtype=np.uint8)
                        mk[bx[1]:bx[3], bx[0]:bx[2]] = 255
                    cand_list.append({
                        "class_name": cname,
                        "conf": float(confs[k]),
                        "bbox": bx,
                        "mask": mk,
                        "hist": _hsv_histogram(im, bx, mk),
                    })
            yolo_per_frame[fidx] = cand_list

    track_masks_dir = out_dir / "track_masks"
    track_masks_dir.mkdir(parents=True, exist_ok=True)
    results_by_idx: dict[int, dict[str, Any]] = {}

    # Helper to step from prev state -> next frame
    def _step_track(indices: list[int]) -> None:
        prev_bbox = list(anchor_bbox)
        prev_vel = [0.0, 0.0]
        prev_img = anchor_img
        running_hist = anchor_hist.copy()
        lost_streak = 0

        for fidx in indices:
            im = cv2.imread(frames_meta[fidx]["path"])
            if im is None:
                lost_streak += 1
                results_by_idx[fidx] = {
                    "frame_idx": fidx,
                    "timestamp_sec": frames_meta[fidx]["timestamp_sec"],
                    "frame_file": frames_meta[fidx]["filename"],
                    "track_id": track_id,
                    "status": "lost",
                    "confidence": 0.0,
                    "bbox_px": None,
                    "bbox_norm": None,
                    "area_ratio": 0.0,
                    "occluded": True,
                    "source": "unreadable_frame",
                    "raw_mask_path": None,
                }
                continue
            pred_box = [
                int(np.clip(prev_bbox[0] + prev_vel[0], 0, w - 2)),
                int(np.clip(prev_bbox[1] + prev_vel[1], 0, h - 2)),
                int(np.clip(prev_bbox[2] + prev_vel[0], 1, w - 1)),
                int(np.clip(prev_bbox[3] + prev_vel[1], 1, h - 1)),
            ]

            best_box = None
            best_mask = None
            best_score = 0.0
            match_src = "lost"

            if is_coco_target and fidx in yolo_per_frame:
                for cand in yolo_per_frame[fidx]:
                    cls_bonus = 0.25 if cand["class_name"] == target_cls else -0.20
                    iou = _bbox_iou(pred_box, cand["bbox"])
                    hsim = _hist_sim(cand["hist"], running_hist)
                    # Allow re-entry after lost_streak even if IoU is 0, relying on class + strong color histogram!
                    if lost_streak >= 2:
                        score = cls_bonus + 0.55 * hsim + 0.25 * cand["conf"] + 0.15 * iou
                    else:
                        score = cls_bonus + 0.40 * iou + 0.35 * hsim + 0.20 * cand["conf"]
                    if score > best_score:
                        best_score = score
                        best_box = cand["bbox"]
                        best_mask = cand["mask"]
                        match_src = "yolo_bytetrack_reid"

                if best_score < 0.42:
                    best_box, best_mask = None, None

            # Fallback to appearance template + GrabCut when non-COCO or temporary YOLO miss
            if best_box is None:
                tbox, tscore = _template_track_bbox(prev_img, prev_bbox, im, running_hist)
                if tbox is not None and tscore >= 0.44:
                    best_box = tbox
                    best_mask = _grabcut_refine_bbox(im, tbox)
                    best_score = tscore
                    match_src = "appearance_grabcut"

            if best_box is not None and best_mask is not None:
                area_now = float(np.sum(best_mask > 0))
                area_ratio = area_now / (h * w)
                occluded = (area_now < 0.35 * anchor_area) or (
                    best_box[0] <= 2 or best_box[1] <= 2 or best_box[2] >= w - 3 or best_box[3] >= h - 3
                )
                status = "occluded" if occluded else "tracked"

                # Update velocity & appearance smoothly
                cx_prev = 0.5 * (prev_bbox[0] + prev_bbox[2])
                cy_prev = 0.5 * (prev_bbox[1] + prev_bbox[3])
                cx_now = 0.5 * (best_box[0] + best_box[2])
                cy_now = 0.5 * (best_box[1] + best_box[3])
                prev_vel = [0.5 * prev_vel[0] + 0.5 * (cx_now - cx_prev), 0.5 * prev_vel[1] + 0.5 * (cy_now - cy_prev)]
                prev_bbox = best_box
                prev_img = im
                if status == "tracked":
                    new_hist = _hsv_histogram(im, best_box, best_mask)
                    running_hist = 0.85 * running_hist + 0.15 * new_hist
                lost_streak = 0

                mpath = track_masks_dir / f"mask_{fidx:04d}.png"
                cv2.imwrite(str(mpath), best_mask)
                results_by_idx[fidx] = {
                    "frame_idx": fidx,
                    "timestamp_sec": frames_meta[fidx]["timestamp_sec"],
                    "frame_file": frames_meta[fidx]["filename"],
                    "track_id": track_id,
                    "status": status,
                    "confidence": round(min(0.99, best_score), 3),
                    "bbox_px": best_box,
                    "bbox_norm": [round(best_box[0] / w, 4), round(best_box[1] / h, 4), round(best_box[2] / w, 4), round(best_box[3] / h, 4)],
                    "area_ratio": round(area_ratio, 4),
                    "occluded": bool(occluded),
                    "source": match_src,
                    "raw_mask_path": str(mpath),
                }
            else:
                lost_streak += 1
                results_by_idx[fidx] = {
                    "frame_idx": fidx,
                    "timestamp_sec": frames_meta[fidx]["timestamp_sec"],
                    "frame_file": frames_meta[fidx]["filename"],
                    "track_id": track_id,
                    "status": "lost",
                    "confidence": 0.0,
                    "bbox_px": None,
                    "bbox_norm": None,
                    "area_ratio": 0.0,
                    "occluded": True,
                    "source": "lost",
                    "raw_mask_path": None,
                }

    # Record anchor frame first
    anchor_mpath = track_masks_dir / f"mask_{anchor_idx:04d}.png"
    cv2.imwrite(str(anchor_mpath), anchor_mask)
    results_by_idx[anchor_idx] = {
        "frame_idx": anchor_idx,
        "timestamp_sec": frames_meta[anchor_idx]["timestamp_sec"],
        "frame_file": frames_meta[anchor_idx]["filename"],
        "track_id": track_id,
        "status": "tracked",
        "confidence": round(float(selection["confidence"]), 3),
        "bbox_px": anchor_bbox,
        "bbox_norm": list(selection["bbox_norm"]),
        "area_ratio": round(float(anchor_area / (h * w)), 4),
        "occluded": False,
        "source": f"anchor_{selection['selection_mode']}",
        "raw_mask_path": str(anchor_mpath),
    }

    # Propagate forward (anchor+1 .. n-1) and backward (anchor-1 .. 0)
    _step_track(list(range(anchor_idx + 1, n)))
    _step_track(list(range(anchor_idx - 1, -1, -1)))

    ordered = [results_by_idx[i] for i in range(n)]
    n_tracked = sum(1 for r in ordered if r["status"] == "tracked")
    n_occ = sum(1 for r in ordered if r["status"] == "occluded")
    n_lost = sum(1 for r in ordered if r["status"] == "lost")
    stability_pct = round(100.0 * (n_tracked + 0.5 * n_occ) / max(n, 1), 1)

    # Render a compact 4x2 tracking contact sheet for web inspection
    sheet_path = out_dir / "tracking_preview.jpg"
    sample_idxs = np.linspace(0, n - 1, min(8, n)).round().astype(int).tolist()
    tiles = []
    for i in sample_idxs:
        im = cv2.imread(frames_meta[i]["path"])
        if im is None:
            im = np.zeros((220, 320, 3), dtype=np.uint8)
        rec = ordered[i]
        if rec["bbox_px"] is not None:
            col = (80, 225, 110) if rec["status"] == "tracked" else (35, 170, 245)
            x1, y1, x2, y2 = rec["bbox_px"]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 3)
            cv2.putText(im, f"F{i} ID#{track_id} {rec['status']}", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
        else:
            cv2.putText(im, f"F{i} LOST", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (68, 68, 239), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(im, (320, 220)))
    while len(tiles) < 8:
        tiles.append(np.zeros((220, 320, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
    cv2.imwrite(str(sheet_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    out_payload = {
        "track_id": track_id,
        "target_class": target_cls,
        "anchor_frame_idx": anchor_idx,
        "total_frames": n,
        "tracked_frames": n_tracked,
        "occluded_frames": n_occ,
        "lost_frames": n_lost,
        "tracking_stability_pct": stability_pct,
        "needs_reselect": n_lost > max(3, int(0.4 * n)),
        "tracking_preview": sheet_path.name,
        "frames": ordered,
    }
    (out_dir / "tracking.json").write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_payload
