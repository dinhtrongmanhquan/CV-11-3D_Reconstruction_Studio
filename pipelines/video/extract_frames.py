"""
Smart Keyframe Selection & Interactive Manual Override Manager (CV-11).

Selects `target_count` diverse, sharp, non-duplicate, un-occluded frames distributed across the
video timeline using greedy max-novelty + quality + temporal spread optimization!
Also supports user manual override (remove/add specific frames or change count & re-run).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _hamming(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.sum(h1 != h2))


def select_smart_keyframes(
    scored_frames: list[dict[str, Any]],
    out_dir: Path,
    target_count: int = 12,
    min_dhash_bits: int = 7,
    stable_window: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    Greedy viewpoint-novelty + sharpness + temporal-spread keyframe selector.
    """
    target_count = max(2, min(int(target_count), 36))
    n_total = len(scored_frames)

    pool = [f for f in scored_frames if f.get("usable", False)]
    if stable_window is not None:
        w0, w1 = stable_window
        in_win = [f for f in pool if w0 <= f["frame_idx"] <= w1]
        if len(in_win) >= 3:
            pool = in_win

    # Relax blur filter slightly if fewer than 3 frames passed strict blur threshold
    if len(pool) < 3:
        pool = [f for f in scored_frames if f.get("object_mask_path") is not None]
        pool.sort(key=lambda x: x.get("quality_score", 0.0), reverse=True)

    selected: list[dict[str, Any]] = []
    rejected_dups: list[int] = []

    if pool:
        # 1. Start with the sharpest un-occluded frame
        first = max(pool, key=lambda f: f["quality_score"] * (0.7 if f.get("occluded") else 1.0))
        selected.append(first)

        # 2. Iteratively pick frame maximizing: Quality * (Viewpoint Novelty + Temporal Spread)
        #    while strictly rejecting near-duplicates (dHash Hamming < min_dhash_bits)
        while len(selected) < target_count:
            best_cand = None
            best_val = -1.0
            for cand in pool:
                if cand in selected:
                    continue
                min_h = min(_hamming(cand["_dhash"], s["_dhash"]) for s in selected)
                if min_h < min_dhash_bits:
                    if cand["frame_idx"] not in rejected_dups:
                        rejected_dups.append(cand["frame_idx"])
                    continue
                # Visual viewpoint novelty (cosine distance of cropped object feature)
                min_vdiff = min(1.0 - float(np.clip(np.dot(cand["_vfeat"], s["_vfeat"]), -1.0, 1.0)) for s in selected)
                # Temporal spread across the clip
                min_tdiff = min(abs(cand["frame_idx"] - s["frame_idx"]) for s in selected) / max(n_total, 1)
                novelty = 0.60 * min(1.0, min_vdiff * 4.0) + 0.40 * min(1.0, min_tdiff * 4.0)
                val = (cand["quality_score"] / 100.0) * (0.35 + 0.65 * novelty)
                if val > best_val:
                    best_val = val
                    best_cand = cand
            if best_cand is None:
                break
            selected.append(best_cand)

        # If duplicate threshold was too strict for a slow video, relax gently to fill at least 4 frames
        if len(selected) < min(4, len(pool)):
            rem = [c for c in pool if c not in selected]
            rem.sort(key=lambda c: min(abs(c["frame_idx"] - s["frame_idx"]) for s in selected), reverse=True)
            for c in rem:
                if len(selected) >= min(target_count, len(pool)):
                    break
                selected.append(c)

    selected.sort(key=lambda f: f["frame_idx"])
    sel_ids = [int(f["frame_idx"]) for f in selected]
    sel_set = set(sel_ids)

    # Strip heavy private numpy arrays before JSON serialization
    clean_all = []
    for f in scored_frames:
        c = {k: v for k, v in f.items() if not k.startswith("_")}
        c["selected"] = int(f["frame_idx"]) in sel_set
        if int(f["frame_idx"]) in rejected_dups and not c["selected"] and not c.get("reject_reason"):
            c["reject_reason"] = "near_duplicate"
        clean_all.append(c)

    mean_sharp = round(float(np.mean([f["sharpness"] for f in selected])), 1) if selected else 0.0
    mean_q = round(float(np.mean([f["quality_score"] for f in selected])), 1) if selected else 0.0

    manifest = {
        "target_count": target_count,
        "selected_count": len(sel_ids),
        "selected_frame_indices": sel_ids,
        "blurry_rejected_count": sum(1 for f in clean_all if f.get("reject_reason") == "blurry"),
        "duplicate_rejected_count": len(rejected_dups),
        "mean_selected_sharpness": mean_sharp,
        "mean_selected_quality": mean_q,
        "stable_window_applied": list(stable_window) if stable_window else None,
        "frames": clean_all,
    }
    (out_dir / "selected_frames.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def update_manual_selection(
    out_dir: Path,
    selected_indices: list[int],
) -> dict[str, Any]:
    """Allow the user to manually add/remove frames and persist updated manifest."""
    path = out_dir / "selected_frames.json"
    if not path.exists():
        raise FileNotFoundError("Chưa chạy smart frame selection.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    valid_ids = {f["frame_idx"] for f in manifest["frames"] if f.get("object_mask_path")}
    clean_sel = sorted({int(i) for i in selected_indices if int(i) in valid_ids})
    if len(clean_sel) < 2:
        raise ValueError("Cần chọn ít nhất 2 frame có mask hợp lệ để dựng 3D.")

    sel_set = set(clean_sel)
    for f in manifest["frames"]:
        f["selected"] = int(f["frame_idx"]) in sel_set
    manifest["selected_frame_indices"] = clean_sel
    manifest["selected_count"] = len(clean_sel)
    manifest["manual_override"] = True
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
