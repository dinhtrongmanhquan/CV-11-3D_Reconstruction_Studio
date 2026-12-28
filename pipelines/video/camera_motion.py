"""
Camera Motion vs Object Motion & Pose-Stability Analyzer (CV-11).

Implements Master Prompt Part IV §6 & §8:
  - Separates background optical flow (camera ego-motion) from foreground object flow
    and object silhouette/aspect-ratio deformation.
  - Classifies scene motion:
      • static_object_moving_camera  (ideal for MVS!)
      • moving_or_deforming_object   (extracts longest pose-stable contiguous window so
                                      different poses are NEVER blindly mixed!)
      • insufficient_camera_parallax (explicitly warns user!)
  - Estimates approximate viewpoint sweep coverage & emits honest limitation warnings when
    coverage is too narrow, occlusion is heavy, or too few valid frames remain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def analyze_camera_and_object_motion(
    frames_meta: list[dict[str, Any]],
    seg_result: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    seg_by_idx = {int(r["frame_idx"]): r for r in seg_result["frames"]}
    valid_idxs = [int(f["frame_idx"]) for f in frames_meta if seg_by_idx.get(int(f["frame_idx"]), {}).get("object_mask_path")]

    warnings: list[str] = []
    if len(valid_idxs) < 3:
        warnings.append("Số frame hợp lệ sau tracking quá ít (< 3) — không đủ góc nhìn để tái tạo 3D chính xác.")
        res = {
            "motion_type": "insufficient_frames",
            "estimated_sweep_deg": 0.0,
            "mean_bg_flow_px": 0.0,
            "mean_rel_obj_motion_px": 0.0,
            "pose_change_ratio": 0.0,
            "stable_window": [valid_idxs[0], valid_idxs[-1]] if valid_idxs else None,
            "use_background_for_sfm": False,
            "warnings": warnings,
        }
        (out_dir / "camera_motion.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    bg_flows: list[float] = []
    fg_flows: list[float] = []
    rel_obj_motions: list[float] = []
    aspect_ratios: list[float] = []
    pair_stable: list[tuple[int, bool]] = []

    prev_gray = None
    prev_ar = None
    w_ref = 640

    for fidx in valid_idxs:
        im = cv2.imread(frames_meta[fidx]["path"])
        srec = seg_by_idx[fidx]
        mask = cv2.imread(srec["object_mask_path"], cv2.IMREAD_GRAYSCALE)
        h, w = im.shape[:2]
        w_ref = w
        # Downscale for fast optical flow (~5ms/pair on CPU!)
        sw, sh = 320, max(120, int(round(h * 320 / max(w, 1))))
        gray_s = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (sw, sh))
        mask_s = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127

        x1, y1, x2, y2 = srec["bbox_px"]
        ar = (x2 - x1) / max(float(y2 - y1), 1.0)
        aspect_ratios.append(ar)

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray_s, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            bg_mask = ~mask_s
            if np.sum(bg_mask) > 100 and np.sum(mask_s) > 40:
                bg_vec = np.median(flow[bg_mask], axis=0)
                fg_vec = np.median(flow[mask_s], axis=0)
                bg_mag = float(np.linalg.norm(bg_vec))
                fg_mag = float(np.linalg.norm(fg_vec))
                # Residual object motion beyond global camera shift (normalized to original image scale)
                scale_back = w / float(sw)
                rel_mag = float(np.linalg.norm(fg_vec - bg_vec)) * scale_back
                bg_flows.append(bg_mag * scale_back)
                fg_flows.append(fg_mag * scale_back)
                rel_obj_motions.append(rel_mag)

                ar_delta = abs(ar - prev_ar) / max(prev_ar, 0.2) if prev_ar else 0.0
                # Frame pair is pose-stable if object shape aspect ratio didn't abruptly deform
                is_stable = (ar_delta < 0.14) and (rel_mag < 0.09 * w)
                pair_stable.append((fidx, is_stable))
            else:
                pair_stable.append((fidx, True))
        else:
            pair_stable.append((fidx, True))

        prev_gray = gray_s
        prev_ar = ar

    mean_bg = float(np.mean(bg_flows)) if bg_flows else 0.0
    mean_fg = float(np.mean(fg_flows)) if fg_flows else 0.0
    mean_rel = float(np.mean(rel_obj_motions)) if rel_obj_motions else 0.0
    total_parallax_px = float(np.sum(bg_flows)) + 0.5 * float(np.sum(fg_flows))

    # Rough camera angular sweep estimate assuming ~60 deg horizontal FOV
    est_sweep_deg = round(float(np.clip((total_parallax_px / max(w_ref, 320)) * 45.0, 0.0, 360.0)), 1)
    ar_std = float(np.std(aspect_ratios) / max(float(np.mean(aspect_ratios)), 1e-4)) if aspect_ratios else 0.0

    # Find longest contiguous pose-stable window
    best_start, best_end = valid_idxs[0], valid_idxs[-1]
    cur_start = None
    best_len = 0
    for idx_val, ok in pair_stable:
        if ok:
            if cur_start is None:
                cur_start = idx_val
            cur_len = idx_val - cur_start + 1
            if cur_len > best_len:
                best_len = cur_len
                best_start, best_end = cur_start, idx_val
        else:
            cur_start = None

    # Classification logic
    use_bg_sfm = True
    if est_sweep_deg < 12.0 and mean_bg < 2.0 and mean_fg < 2.0:
        motion_type = "insufficient_camera_parallax"
        warnings.append(
            f"Góc xoay camera trong video quá nhỏ (~{est_sweep_deg}°). Cần quay vòng quanh vật thể tối thiểu 30–180° để ước lượng chiều sâu 3D chính xác."
        )
    elif (mean_rel > max(18.0, 1.35 * mean_bg)) and (ar_std > 0.16):
        motion_type = "moving_or_deforming_object"
        use_bg_sfm = False
        warnings.append(
            f"Phát hiện vật thể đang di chuyển/thay đổi tư thế (biến thiên hình dáng {ar_std*100:.0f}%). Hệ thống tự động khóa khoảng frame ổn định tư thế [{best_start}..{best_end}] để tránh trộn tư thế sai lệch."
        )
    else:
        motion_type = "static_object_moving_camera"
        if est_sweep_deg < 28.0:
            warnings.append(
                f"Độ phủ góc nhìn còn hẹp (~{est_sweep_deg}°): mặt sau/vùng khuất sẽ dựa vào thuật toán hoàn thiện thay vì quan sát trực tiếp."
            )

    occ_ratio = sum(1 for r in seg_result["frames"] if r.get("status") in ("occluded", "lost")) / max(len(seg_result["frames"]), 1)
    if occ_ratio > 0.35:
        warnings.append(
            f"Vật thể bị che khuất hoặc mất dấu trong {occ_ratio*100:.0f}% số frame — kết quả 3D có thể thiếu chi tiết cục bộ."
        )

    result = {
        "motion_type": motion_type,
        "estimated_sweep_deg": est_sweep_deg,
        "mean_bg_flow_px": round(mean_bg, 2),
        "mean_fg_flow_px": round(mean_fg, 2),
        "mean_rel_obj_motion_px": round(mean_rel, 2),
        "aspect_ratio_cv": round(ar_std, 4),
        "occlusion_or_lost_pct": round(occ_ratio * 100.0, 1),
        "stable_window": [int(best_start), int(best_end)],
        "use_background_for_sfm": bool(use_bg_sfm),
        "warnings": warnings,
    }
    (out_dir / "camera_motion.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
