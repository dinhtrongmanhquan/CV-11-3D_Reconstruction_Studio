"""
Pre-flight Multi-Image Quality, Duplicate & Viewpoint Diversity Inspector (CV-11).
Runs purely on CPU using NumPy + PIL + SciPy (works in both web_3d and casmvs_pt).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import laplace


def _dhash(gray_u8: np.ndarray, hash_size: int = 8) -> np.ndarray:
    im = Image.fromarray(gray_u8).resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    return (arr[:, 1:] > arr[:, :-1]).reshape(-1)


def _view_descriptor(rgb_u8: np.ndarray) -> np.ndarray:
    """Compact 8x8 spatial RGB + edge descriptor for viewpoint diversity estimation."""
    small = np.asarray(Image.fromarray(rgb_u8).resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    feat = np.concatenate([small.reshape(-1), gx.reshape(-1), gy.reshape(-1)])
    norm = float(np.linalg.norm(feat))
    return feat / max(norm, 1e-8)


def inspect_image_set(image_paths: list[Path]) -> dict[str, Any]:
    """
    Analyze a set of uploaded images for:
      - Resolution & validity
      - Sharpness / motion blur (Laplacian variance)
      - Exposure (under/over-exposed)
      - Near-duplicate pairs (64-bit dHash Hamming distance <= 6)
      - Viewpoint diversity score (0..100)
    """
    per_image: list[dict[str, Any]] = []
    hashes: list[np.ndarray] = []
    descs: list[np.ndarray] = []
    warnings: list[str] = []

    for idx, path in enumerate(image_paths):
        try:
            with Image.open(path) as im:
                rgb_im = im.convert("RGB")
                w, h = rgb_im.size
                # Resize to fixed working width for scale-invariant Laplacian sharpness comparison
                work_w = 512
                work_h = max(64, int(round(h * work_w / max(w, 1))))
                rgb_work = np.asarray(rgb_im.resize((work_w, work_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        except Exception as exc:
            per_image.append({
                "index": idx,
                "name": path.name,
                "valid": False,
                "error": str(exc),
            })
            warnings.append(f"Ảnh {path.name} lỗi định dạng hoặc không đọc được.")
            continue

        gray = (0.299 * rgb_work[..., 0] + 0.587 * rgb_work[..., 1] + 0.114 * rgb_work[..., 2]).astype(np.float32)
        lap = laplace(gray)
        sharpness = float(np.var(lap))
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        is_blurry = sharpness < 40.0
        is_dark = brightness < 35.0
        is_overexposed = brightness > 230.0
        low_res = min(w, h) < 256

        flags = []
        if is_blurry:
            flags.append("blurry")
        if is_dark:
            flags.append("underexposed")
        if is_overexposed:
            flags.append("overexposed")
        if low_res:
            flags.append("low_resolution")

        per_image.append({
            "index": idx,
            "name": path.name,
            "valid": True,
            "width": w,
            "height": h,
            "sharpness": round(sharpness, 1),
            "brightness": round(brightness, 1),
            "contrast": round(contrast, 1),
            "flags": flags,
        })
        hashes.append(_dhash(gray.astype(np.uint8)))
        descs.append(_view_descriptor(rgb_work))

    valid_imgs = [x for x in per_image if x.get("valid")]
    n_valid = len(valid_imgs)

    duplicate_pairs: list[dict[str, Any]] = []
    pairwise_dists: list[float] = []
    for i in range(n_valid):
        for j in range(i + 1, n_valid):
            hamming = int(np.sum(hashes[i] != hashes[j]))
            if hamming <= 6:
                duplicate_pairs.append({
                    "a": valid_imgs[i]["name"],
                    "b": valid_imgs[j]["name"],
                    "hamming_bits": hamming,
                })
            cos_sim = float(np.clip(np.dot(descs[i], descs[j]), -1.0, 1.0))
            pairwise_dists.append(1.0 - cos_sim)

    diversity_score = 0.0
    if pairwise_dists:
        mean_diff = float(np.mean(pairwise_dists))
        # Map typical multi-view angular dissimilarity [0.02 .. 0.35] -> [0 .. 100]
        diversity_score = round(float(np.clip((mean_diff - 0.01) / 0.25 * 100.0, 0.0, 100.0)), 1)

    blurry_cnt = sum(1 for x in valid_imgs if "blurry" in x["flags"])
    if n_valid < 2:
        warnings.append("Cần tối thiểu 2 ảnh hợp lệ để tái tạo 3D đa góc nhìn.")
    if duplicate_pairs:
        warnings.append(f"Phát hiện {len(duplicate_pairs)} cặp ảnh gần như trùng lặp — nên chụp góc xoay khác nhau 15–30°.")
    if blurry_cnt > 0:
        warnings.append(f"Có {blurry_cnt}/{n_valid} ảnh bị mờ (Laplacian < 40), có thể làm giảm độ sắc nét hình học.")
    if n_valid >= 2 and diversity_score < 20.0:
        warnings.append("Độ đa dạng góc nhìn thấp — camera thay đổi góc ít, độ sâu 3D có thể phẳng hoặc thiếu mặt sau.")

    readiness = "good"
    if n_valid < 2:
        readiness = "insufficient"
    elif warnings:
        readiness = "warn"

    return {
        "total_images": len(image_paths),
        "valid_images": n_valid,
        "blurry_count": blurry_cnt,
        "duplicate_pairs": duplicate_pairs,
        "view_diversity_score": diversity_score,
        "readiness": readiness,
        "warnings": warnings,
        "images": per_image,
    }
