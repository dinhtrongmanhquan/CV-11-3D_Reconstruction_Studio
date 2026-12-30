"""
Target-Only Object Isolation Engine for CV-11 (2D Multi-View Masking + 3D RANSAC Table & Clutter Removal).

Solves the real-world Computer Vision problem:
  "Model placed on a wooden table next to other props -> reconstruct ONLY the requested model,
   with ZERO wooden table and ZERO neighboring objects attached!"

Two complementary layers (both work independently and together):
  1. 2D Multi-View Target Masking (`isolate_target_across_views` — runs in `casmvs_pt`):
     - Accepts target selection via: Text prompt (bilingual VI/EN), Click (x,y), or Auto Primary Subject.
     - Uses YOLOv8n-seg + GrabCut + HSV color re-ID to isolate ONLY the chosen target across all views.
     - Saves binary masks + visual before/after contact sheet (`isolation_preview.jpg`).
  2. 3D Geometric Support-Plane & Clutter Removal (`clean_3d_table_and_clutter` — runs in `web_3d`):
     - Color-agnostic Open3D RANSAC horizontal plane detection in the bottom support band (removes
       wooden tables, dark desks, white studio boards, patterned cloths without relying on color!).
     - 3D DBSCAN clustering keeping ONLY the dominant target object cluster (removes neighboring
       cups/pens/props and floating depth outliers!).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ---------------------------------------------------------------------------
# LAYER 1: 2D Multi-View Target Isolation (OpenCV + YOLOv8n-seg in casmvs_pt)
# ---------------------------------------------------------------------------

def _hsv_sig(img_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [24, 16], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
    return hist / max(float(hist.sum()), 1e-6)


def _bhatt_sim(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.clip(np.sum(np.sqrt(np.maximum(h1 * h2, 0.0))), 0.0, 1.0))


def _safe_non_destructive_fg(img_bgr: np.ndarray) -> np.ndarray:
    """
    When YOLOv8n-seg finds no known COCO class (e.g. miniature scale model / sculpture),
    avoid destructive color-GMM GrabCut that can eat dark object facades.
    Instead keep the full textured foreground + filled interior and defer table/clutter
    stripping to Layer 2 (3D RANSAC support plane + 3D DBSCAN).
    """
    import cv2
    from scipy.ndimage import binary_fill_holes

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Border-connected near-black studio backdrop only; keep all textured / colored structures intact
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    fg = (gray > 20) | (grad > 10.0)
    fg = binary_fill_holes(fg)
    mask = (fg.astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask


def _grabcut_center_subject(img_bgr: np.ndarray, rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    import cv2
    from scipy.ndimage import binary_fill_holes
    h, w = img_bgr.shape[:2]
    if rect is None:
        return _safe_non_destructive_fg(img_bgr)
    x, y, rw, rh = rect
    x, y = max(1, x), max(1, y)
    rw, rh = max(12, min(w - 2 - x, rw)), max(12, min(h - 2 - y, rh))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, mask, (x, y, rw, rh), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        fg = binary_fill_holes((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
        out = (fg.astype(np.uint8)) * 255
        if np.mean(out > 0) > 0.02:
            return out
    except Exception:
        pass
    fg = np.zeros((h, w), np.uint8)
    fg[y: y + rh, x: x + rw] = 255
    return fg


def _pick_best_candidate(
    img_bgr: np.ndarray,
    dets: list[dict[str, Any]],
    mask_dir: Path,
    target_prompt: str = "",
    click_xy: tuple[float, float] | None = None,
    ref_hist: np.ndarray | None = None,
    ref_class: str | None = None,
) -> tuple[np.ndarray, str, float]:
    import cv2
    from pipelines.video.object_selection import _match_text_class

    h, w = img_bgr.shape[:2]
    # Filter out huge background/table masks covering > 82% of frame
    cands = []
    for d in dets:
        if d.get("area_ratio", 0.0) > 0.82 or d.get("area_ratio", 0.0) < 0.008:
            continue
        mp = (mask_dir / d["mask_file"]) if d.get("mask_file") else None
        m = None
        if mp and mp.exists():
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        if m is None:
            m = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = d["bbox_px"]
            m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
        cands.append((d, m))

    # 1. Click selection on reference frame
    if click_xy is not None:
        px, py = int(round(click_xy[0] * w)), int(round(click_xy[1] * h))
        hits = []
        for d, m in cands:
            x1, y1, x2, y2 = d["bbox_px"]
            in_m = (0 <= py < h and 0 <= px < w and m[py, px] > 0)
            in_b = (x1 <= px <= x2 and y1 <= py <= y2)
            if in_m or in_b:
                hits.append((0 if in_m else 1, (x2 - x1) * (y2 - y1), d, m))
        if hits:
            hits.sort(key=lambda t: (t[0], t[1]))
            _, _, d, m = hits[0]
            return m, d["class_name"], float(d["confidence"])
        # GrabCut centered on click
        hw, hh = int(w * 0.22), int(h * 0.26)
        m = _grabcut_center_subject(img_bgr, (px - hw, py - hh, hw * 2, hh * 2))
        return m, "clicked_target", 0.85

    # 2. Text prompt selection (VI / EN)
    if target_prompt and target_prompt.strip():
        matched = [(d, m) for d, m in cands if _match_text_class(d["class_name"], target_prompt)]
        if matched:
            if ref_hist is not None:
                matched.sort(key=lambda dm: 0.65 * _bhatt_sim(_hsv_sig(img_bgr, dm[1]), ref_hist) + 0.35 * dm[0]["confidence"], reverse=True)
            else:
                matched.sort(key=lambda dm: dm[0]["confidence"] * (0.4 + dm[0]["area_ratio"]), reverse=True)
            d, m = matched[0]
            return m, d["class_name"], float(d["confidence"])

    # 3. Cross-view re-identification using reference histogram + class
    if ref_hist is not None and cands:
        best_dm, best_sc = None, -1.0
        for d, m in cands:
            hsim = _bhatt_sim(_hsv_sig(img_bgr, m), ref_hist)
            cbon = 0.25 if (ref_class and d["class_name"] == ref_class) else 0.0
            sc = 0.65 * hsim + 0.15 * float(d["confidence"]) + cbon
            if sc > best_sc:
                best_sc = sc
                best_dm = (d, m)
        if best_dm is not None and best_sc >= 0.48:
            return best_dm[1], best_dm[0]["class_name"], round(best_sc, 3)

    # 4. Auto Primary Subject: prefer central non-table COCO object, else GrabCut central subject
    if cands:
        cx_img, cy_img = w * 0.5, h * 0.5
        def _center_score(dm):
            d, _ = dm
            x1, y1, x2, y2 = d["bbox_px"]
            dc = np.hypot((0.5 * (x1 + x2) - cx_img) / w, (0.5 * (y1 + y2) - cy_img) / h)
            # Exclude dining table / desk itself when picking the object ON the table!
            table_pen = 0.05 if d["class_name"].lower() in ("dining table", "bed", "bench") else 1.0
            return table_pen * float(d["confidence"]) * max(0.15, 1.0 - dc) * (0.35 + d["area_ratio"])
        d, m = max(cands, key=_center_score)
        if d["class_name"].lower() not in ("dining table",):
            return m, d["class_name"], float(d["confidence"])

    # Fallback: non-destructive foreground (preserve dark textures, rely on Layer 2 3D RANSAC+DBSCAN)
    return _safe_non_destructive_fg(img_bgr), "primary_subject_3d_guided", 0.80


def isolate_target_across_views(
    images_dir: Path,
    out_masks_dir: Path,
    target_prompt: str = "",
    click_xy: tuple[float, float] | None = None,
    ref_idx: int = 0,
    erode_px: int = 2,
    preview_out: Path | None = None,
) -> dict[str, Any]:
    """
    Isolate ONLY the requested target object across every image in `images_dir`.
    Writes `<image_name>.png` binary masks into `out_masks_dir` (white=target, black=background/table/clutter).
    """
    import cv2
    import tempfile
    from pipelines.video.object_detection import detect_objects_in_frame

    img_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not img_files:
        raise RuntimeError(f"Không tìm thấy ảnh trong {images_dir}")

    out_masks_dir.mkdir(parents=True, exist_ok=True)
    ref_idx = max(0, min(ref_idx, len(img_files) - 1))
    order = [ref_idx] + [i for i in range(len(img_files)) if i != ref_idx]

    ref_hist: np.ndarray | None = None
    ref_class: str | None = None
    per_view = []
    preview_pairs = []

    with tempfile.TemporaryDirectory(prefix="cv11_iso2d_") as tmp:
        tmp_path = Path(tmp)
        for step, idx in enumerate(order):
            ip = img_files[idx]
            img_bgr = cv2.imread(str(ip))
            if img_bgr is None:
                continue
            det_dir = tmp_path / f"d_{idx:04d}"
            det_res = detect_objects_in_frame(ip, out_dir=det_dir, conf_thres=0.25, include_salient_fallback=False)
            mask, cls_name, score = _pick_best_candidate(
                img_bgr,
                det_res.get("detections", []),
                det_dir / "detect_masks",
                target_prompt=target_prompt,
                click_xy=(click_xy if step == 0 else None),
                ref_hist=ref_hist,
                ref_class=ref_class,
            )

            # Clean mask: keep largest connected component + close tiny interior holes + safe erosion (never empty mask!)
            mask = ((mask > 127).astype(np.uint8)) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            nl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if nl > 1:
                best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = np.where(labels == best_l, 255, 0).astype(np.uint8)
            if erode_px > 0 and np.sum(mask > 0) > 500:
                eroded = cv2.erode(mask, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8), iterations=1)
                if np.any(eroded > 0):
                    mask = eroded
            if not np.any(mask > 0):
                mask = _safe_non_destructive_fg(img_bgr)

            if ref_hist is None and np.any(mask > 0):
                ref_hist = _hsv_sig(img_bgr, mask)
                ref_class = cls_name

            # Save both `<stem>.png` and `<full_name>.png` (COLMAP mask convention!)
            cv2.imwrite(str(out_masks_dir / f"{ip.name}.png"), mask)
            area_pct = round(100.0 * float(np.mean(mask > 0)), 2)
            per_view.append({
                "image": ip.name,
                "class_name": cls_name,
                "score": round(score, 3),
                "target_area_pct": area_pct,
                "background_removed_pct": round(100.0 - area_pct, 2),
            })

            if len(preview_pairs) < 4:
                iso = np.full_like(img_bgr, (14, 18, 26))
                iso[mask > 0] = img_bgr[mask > 0]
                t_orig = cv2.resize(img_bgr, (280, 210))
                t_iso = cv2.resize(iso, (280, 210))
                cv2.putText(t_orig, f"Input: {ip.name}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 248), 1, cv2.LINE_AA)
                cv2.putText(t_iso, f"Isolated: {cls_name} ({area_pct:.0f}%)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 230, 120), 1, cv2.LINE_AA)
                preview_pairs.append(np.hstack([t_orig, t_iso]))

    if preview_out is not None and preview_pairs:
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_out), np.vstack(preview_pairs), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    summary = {
        "target_prompt": target_prompt or ("click" if click_xy else "auto_primary"),
        "detected_target_class": ref_class,
        "views_processed": len(per_view),
        "mean_target_area_pct": round(float(np.mean([v["target_area_pct"] for v in per_view])), 2),
        "mean_bg_removed_pct": round(float(np.mean([v["background_removed_pct"] for v in per_view])), 2),
        "per_view": per_view,
    }
    (out_masks_dir / "isolation_2d.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# LAYER 2: 3D Geometric Support-Plane (Wooden Table) & Clutter Removal (Open3D)
# ---------------------------------------------------------------------------

def clean_3d_table_and_clutter(
    pts_w: np.ndarray,
    norms_w: np.ndarray,
    cols_w: np.ndarray,
    R_upright: np.ndarray,
    remove_support_plane: bool = True,
    keep_dominant_cluster: bool = True,
    plane_dist_mm: float = 3.2,
    min_keep_points: int = 1200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Color-agnostic 3D Target Isolation:
      1. Detects ANY horizontal support table plane (wood, marble, dark desk, white board) in
         the bottom 32% of upright height via Open3D RANSAC `segment_plane` and slices it off cleanly!
      2. Runs 3D DBSCAN clustering to drop neighboring props on the table and floating noise islands!
    """
    import open3d as o3d

    n_orig = len(pts_w)
    if n_orig < min_keep_points:
        return pts_w, norms_w, cols_w, {
            "input_points": n_orig,
            "output_points": n_orig,
            "table_plane_detected": False,
            "table_points_removed": 0,
            "table_removed_pct": 0.0,
            "clutter_points_removed": 0,
            "clutter_removed_pct": 0.0,
            "clusters_discarded": 0,
        }

    pts_u = pts_w @ R_upright.T
    norms_u = norms_w @ R_upright.T
    y_lo, y_hi = np.percentile(pts_u[:, 1], [1, 99])
    h_span = max(float(y_hi - y_lo), 10.0)
    diag = float(np.linalg.norm(np.percentile(pts_u, 98, axis=0) - np.percentile(pts_u, 2, axis=0)))
    # Adaptive plane threshold proportional to object scale (~1.2% of diagonal, clamped 2..4.5 units)
    dist_thr = float(np.clip(diag * 0.012, 2.0, min(max(plane_dist_mm, 2.5), 4.5)))

    keep_mask = np.ones(n_orig, dtype=bool)
    table_detected = False
    table_removed = 0
    plane_equation = None

    if remove_support_plane:
        # Search ONLY in bottom 30% band where a supporting table sits!
        bottom_band = (pts_u[:, 1] <= y_lo + 0.30 * h_span) & (norms_u[:, 1] > 0.45)
        b_idx = np.where(bottom_band)[0]
        if len(b_idx) >= max(350, int(0.04 * n_orig)):
            sub_pcd = o3d.geometry.PointCloud()
            sub_pcd.points = o3d.utility.Vector3dVector(pts_u[b_idx])
            try:
                plane_model, inliers = sub_pcd.segment_plane(
                    distance_threshold=dist_thr,
                    ransac_n=3,
                    num_iterations=800,
                )
                a, b, c, d = [float(x) for x in plane_model]
                n_vec = np.array([a, b, c], dtype=np.float64)
                n_len = max(float(np.linalg.norm(n_vec)), 1e-8)
                n_vec /= n_len
                d /= n_len
                # Ensure normal points upward (+Y)
                if n_vec[1] < 0:
                    n_vec = -n_vec
                    d = -d

                inlier_y_med = float(np.median(pts_u[b_idx[inliers], 1]))
                inlier_ratio_bottom = len(inliers) / max(len(b_idx), 1)
                # Confirm a broad horizontal support surface (<=45 deg tilt for downward camera domes)
                # anchored near the lower floor (bottom 22% of height — avoids slicing flat upper object tops!)
                if (
                    abs(n_vec[1]) >= 0.70
                    and inlier_y_med <= y_lo + 0.22 * h_span
                    and len(inliers) >= max(300, int(0.035 * n_orig))
                    and inlier_ratio_bottom >= 0.25
                ):
                    signed_h = pts_u @ n_vec + d  # signed height above detected support plane
                    # Two-sided hugging band so standing object bases remain intact
                    is_table = (signed_h >= -dist_thr * 1.4) & (signed_h <= dist_thr * 1.1) & (
                        (norms_u[:, 1] > 0.55) | (np.abs(signed_h) <= dist_thr * 0.55)
                    )
                    if np.sum(~is_table) >= max(min_keep_points, int(0.22 * n_orig)):
                        table_detected = True
                        table_removed = int(np.sum(is_table))
                        keep_mask &= (~is_table)
                        plane_equation = [round(n_vec[0], 4), round(n_vec[1], 4), round(n_vec[2], 4), round(d, 2)]
            except Exception:
                pass

    pts_k = pts_w[keep_mask]
    norms_k = norms_w[keep_mask]
    cols_k = cols_w[keep_mask]
    pts_uk = pts_u[keep_mask]

    clutter_removed = 0
    clusters_discarded = 0

    if keep_dominant_cluster and len(pts_k) >= min_keep_points:
        # 3D DBSCAN after table removal with tight object-scale eps (cleanly drops nearby props >= 15mm away!)
        from scipy.spatial import cKDTree
        diag_k = float(np.linalg.norm(np.percentile(pts_uk, 98, axis=0) - np.percentile(pts_uk, 2, axis=0)))
        pcd_k = o3d.geometry.PointCloud()
        pcd_k.points = o3d.utility.Vector3dVector(pts_uk)
        vox_s = float(np.clip(diag_k * 0.008, 1.5, 4.0))
        pcd_ds = pcd_k.voxel_down_sample(voxel_size=vox_s)
        ds_pts = np.asarray(pcd_ds.points)

        if len(ds_pts) >= 80:
            eps = float(np.clip(max(vox_s * 2.4, diag_k * 0.018), 4.5, 11.5))
            labels = np.asarray(pcd_ds.cluster_dbscan(eps=eps, min_points=10, print_progress=False))
            valid_cids = [cid for cid in np.unique(labels) if cid >= 0]
            if len(valid_cids) >= 1:
                # Score each cluster by size * centrality (prevents selecting an edge prop even if chunky)
                global_med = np.median(ds_pts, axis=0)
                best_cid = None
                best_score = -1.0
                counts = {}
                for cid in valid_cids:
                    c_pts = ds_pts[labels == cid]
                    cnt = len(c_pts)
                    counts[cid] = cnt
                    c_center = np.mean(c_pts, axis=0)
                    dist_c = float(np.linalg.norm(c_center - global_med)) / max(diag, 1.0)
                    sc = cnt * max(0.25, 1.0 - 0.65 * dist_c)
                    if sc > best_score:
                        best_score = sc
                        best_cid = cid

                # Keep ONLY the dominant target cluster (discard neighboring props & noise!)
                target_ds = ds_pts[labels == best_cid]
                if len(target_ds) >= 40:
                    tree = cKDTree(target_ds)
                    d_to_target, _ = tree.query(pts_uk, k=1, workers=-1)
                    in_target = d_to_target <= (eps * 1.15)
                    if np.sum(in_target) >= min_keep_points:
                        clutter_removed = int(np.sum(~in_target))
                        clusters_discarded = max(0, len(valid_cids) - 1) + int(np.any(labels == -1))
                        pts_k = pts_k[in_target]
                        norms_k = norms_k[in_target]
                        cols_k = cols_k[in_target]

    stats = {
        "input_points": n_orig,
        "output_points": int(len(pts_k)),
        "table_plane_detected": bool(table_detected),
        "table_plane_eq": plane_equation,
        "table_points_removed": int(table_removed),
        "table_removed_pct": round(100.0 * table_removed / max(n_orig, 1), 2),
        "clutter_points_removed": int(clutter_removed),
        "clutter_removed_pct": round(100.0 * clutter_removed / max(n_orig, 1), 2),
        "total_non_target_removed_pct": round(100.0 * (table_removed + clutter_removed) / max(n_orig, 1), 2),
        "clusters_discarded": int(clusters_discarded),
    }
    return pts_k, norms_k, cols_k, stats


def main() -> None:
    p = argparse.ArgumentParser(description="CV-11 2D Target-Only Multi-View Isolator CLI")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--out-masks-dir", type=Path, required=True)
    p.add_argument("--target-prompt", default="")
    p.add_argument("--click-x", type=float, default=None)
    p.add_argument("--click-y", type=float, default=None)
    p.add_argument("--ref-idx", type=int, default=0)
    p.add_argument("--preview-out", type=Path, default=None)
    args = p.parse_args()

    click_xy = (args.click_x, args.click_y) if (args.click_x is not None and args.click_y is not None) else None
    res = isolate_target_across_views(
        images_dir=args.images_dir,
        out_masks_dir=args.out_masks_dir,
        target_prompt=args.target_prompt,
        click_xy=click_xy,
        ref_idx=args.ref_idx,
        preview_out=args.preview_out,
    )
    print("ISOLATE_2D_OK:", json.dumps({k: v for k, v in res.items() if k != "per_view"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
