"""
Quantitative 6-Metric Evaluation Suite for Animal Shape Completion (CV-11).

Evaluates BOTH:
  1. Geometric Baseline (Partial Observation + Bilateral/Morphological Fill — NO neural prior)
  2. Trained `AnimalResUNet3D` (PyTorch 3D Shape Prior trained strictly on Train split)

Strictly on the 6 HELD-OUT Test individuals (12 unseen partial scans — ZERO leakage!),
computing ALL 6 Master Prompt Part X metrics:
  1. Chamfer Distance (symmetric mean Euclidean distance in canonical units)
  2. F-score @ threshold = 0.055
  3. 3D IoU (64^3 volumetric Intersection-over-Union)
  4. Point-to-Surface Distance (pred -> GT surface mean distance)
  5. Missing-Region Accuracy (Recall / F1 specifically on unobserved missing GT voxels!)
  6. Observed-Region Preservation (Recall specifically on real observed input voxels!)

Also renders:
  - experiments/animal_benchmark_logs.csv
  - experiments/charts/animal_completion_benchmark.png
  - experiments/charts/animal_before_after_provenance.png (Visual Before / AI Completed / 3-Zone Provenance / GT!)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import ANIMAL_CKPT, DATASETS_DIR, EXPERIMENTS_DIR  # noqa: E402
from core.experiment_manager import log_experiment  # noqa: E402
from pipelines.animal.completion import infer_animal_voxel  # noqa: E402


def _surface_points(occ_bool: np.ndarray) -> np.ndarray:
    res = occ_bool.shape[0]
    surf = occ_bool & (~binary_erosion(occ_bool))
    ijk = np.argwhere(surf)
    if len(ijk) == 0:
        ijk = np.argwhere(occ_bool)
    if len(ijk) == 0:
        return np.zeros((1, 3), dtype=np.float64)
    return ijk.astype(np.float64) * (1.70 / max(res - 1, 1)) - 0.85


def compute_6_animal_metrics(
    pred_occ: np.ndarray,
    gt_occ: np.ndarray,
    partial_occ: np.ndarray,
    f_threshold: float = 0.055,
) -> dict[str, float]:
    pred_b = pred_occ >= 0.5
    gt_b = gt_occ >= 0.5
    obs_b = partial_occ >= 0.5

    # 1. 3D IoU
    inter = int((pred_b & gt_b).sum())
    union = int((pred_b | gt_b).sum())
    iou_3d = float(inter / max(union, 1))

    # 2. Missing-Region Accuracy (Recall on truly unobserved GT voxels: GT & ~Observed)
    miss_gt = gt_b & (~obs_b)
    miss_acc = float((pred_b & miss_gt).sum() / max(int(miss_gt.sum()), 1))

    # 3. Observed-Region Preservation (Recall on observed input voxels)
    obs_pres = float((pred_b & obs_b).sum() / max(int(obs_b.sum()), 1))

    # Surface distances (Chamfer, Point-to-Surface, F-score)
    p_pts = _surface_points(pred_b)
    g_pts = _surface_points(gt_b)
    tree_g = cKDTree(g_pts)
    tree_p = cKDTree(p_pts)

    d_p2g, _ = tree_g.query(p_pts, k=1, workers=-1)
    d_g2p, _ = tree_p.query(g_pts, k=1, workers=-1)

    p2s_dist = float(np.mean(d_p2g))
    g2p_dist = float(np.mean(d_g2p))
    chamfer = 0.5 * (p2s_dist + g2p_dist)

    prec = float(np.mean(d_p2g <= f_threshold))
    rec = float(np.mean(d_g2p <= f_threshold))
    f_score = (2.0 * prec * rec / max(prec + rec, 1e-8))

    return {
        "chamfer_dist": round(chamfer, 5),
        "f_score": round(f_score, 4),
        "iou_3d": round(iou_3d, 4),
        "point_to_surface_dist": round(p2s_dist, 5),
        "missing_region_acc": round(miss_acc, 4),
        "observed_preservation": round(obs_pres, 4),
    }


def _geometric_baseline_complete(partial_occ: np.ndarray) -> np.ndarray:
    """Non-AI geometric baseline: morphological closing + hole fill (NO learned shape prior)."""
    closed = binary_closing(partial_occ >= 0.5, structure=np.ones((5, 5, 5), dtype=bool))
    filled = binary_fill_holes(closed)
    return (filled | (partial_occ >= 0.5)).astype(np.float32)


def _render_ortho_view(occ: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    res = occ.shape[0]
    img = np.full((res, res, 3), [0.08, 0.11, 0.17], dtype=np.float32)
    for k in range(res):
        sl = occ[:, :, k] > 0.5
        if np.any(sl):
            shade = 0.58 + 0.42 * (k / max(res - 1, 1))
            img[sl] = np.clip(rgb[:, :, k][sl] * shade, 0.0, 1.0)
    return np.transpose(img, (1, 0, 2))[::-1, :, :]


def _render_provenance_view(prob: np.ndarray, obs: np.ndarray) -> np.ndarray:
    res = prob.shape[0]
    # Color strictly: Green = Observed, Amber = Inferred (prob >= 0.65), Red = Uncertain (0.42 <= prob < 0.65)
    occ = (prob >= 0.42) | (obs > 0.5)
    rgb = np.zeros((res, res, res, 3), dtype=np.float32)
    is_obs = obs > 0.5
    is_inf = (~is_obs) & (prob >= 0.65)
    is_unc = (~is_obs) & (prob >= 0.42) & (prob < 0.65)
    rgb[is_obs] = [42 / 255.0, 215 / 255.0, 118 / 255.0]
    rgb[is_inf] = [245 / 255.0, 166 / 255.0, 35 / 255.0]
    rgb[is_unc] = [239 / 255.0, 68 / 255.0, 68 / 255.0]
    return _render_ortho_view(occ.astype(np.float32), rgb)


def evaluate_animal_branch() -> dict[str, Any]:
    root = DATASETS_DIR / "animals"
    manifest = json.loads((root / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    proc_dir = root / "processed"
    test_ids = set(manifest["splits"]["test"])

    rows = []
    visual_samples = []
    vram_peaks = []
    t0 = time.time()

    for rec in manifest["individuals"]:
        iid = rec["individual_id"]
        if iid not in test_ids:
            continue
        species = rec["species"]
        ind_dir = proc_dir / iid
        gt = np.load(ind_dir / "gt_voxel.npz")
        gt_occ = gt["occ"].astype(np.float32)
        gt_rgb = gt["rgb"].astype(np.float32) / 255.0

        for pinfo in rec["partials"]:
            p_idx = int(pinfo["partial_idx"])
            pt = np.load(ind_dir / f"partial_{p_idx}.npz")
            p_occ = pt["occ"].astype(np.float32)
            p_rgb = pt["rgb"].astype(np.float32) / 255.0

            # Method 1: Non-AI Geometric Baseline
            t_b = time.time()
            base_occ = _geometric_baseline_complete(p_occ)
            m_base = compute_6_animal_metrics(base_occ, gt_occ, p_occ)
            rows.append({
                "individual_id": iid, "species": species, "partial_idx": p_idx,
                "regime": pinfo["regime"], "method": "geometric_baseline",
                "runtime_sec": round(time.time() - t_b, 3), "vram_gb": 0.0, **m_base,
            })

            # Method 2: Trained AnimalResUNet3D
            t_a = time.time()
            pred_prob, pred_rgb, vram_gb = infer_animal_voxel(p_occ, p_rgb, ckpt_path=ANIMAL_CKPT)
            vram_peaks.append(vram_gb)
            m_ai = compute_6_animal_metrics(pred_prob, gt_occ, p_occ)
            rows.append({
                "individual_id": iid, "species": species, "partial_idx": p_idx,
                "regime": pinfo["regime"], "method": "AnimalResUNet3D",
                "runtime_sec": round(time.time() - t_a, 3), "vram_gb": vram_gb, **m_ai,
            })

            if p_idx == 0 and len(visual_samples) < 4:
                visual_samples.append((iid, species, p_occ, p_rgb, pred_prob, pred_rgb, gt_occ, gt_rgb, m_ai))

    # Write CSV
    csv_path = EXPERIMENTS_DIR / "animal_benchmark_logs.csv"
    headers = [
        "individual_id", "species", "partial_idx", "regime", "method",
        "chamfer_dist", "f_score", "iou_3d", "point_to_surface_dist",
        "missing_region_acc", "observed_preservation", "vram_gb", "runtime_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Aggregate summary per method
    summary: dict[str, dict[str, float]] = {}
    for meth in ("geometric_baseline", "AnimalResUNet3D"):
        sub = [r for r in rows if r["method"] == meth]
        summary[meth] = {
            "chamfer_dist": round(float(np.mean([r["chamfer_dist"] for r in sub])), 5),
            "f_score": round(float(np.mean([r["f_score"] for r in sub])), 4),
            "iou_3d": round(float(np.mean([r["iou_3d"] for r in sub])), 4),
            "point_to_surface_dist": round(float(np.mean([r["point_to_surface_dist"] for r in sub])), 5),
            "missing_region_acc": round(float(np.mean([r["missing_region_acc"] for r in sub])), 4),
            "observed_preservation": round(float(np.mean([r["observed_preservation"] for r in sub])), 4),
        }

    # Plot benchmark comparison chart
    chart_path = EXPERIMENTS_DIR / "charts" / "animal_completion_benchmark.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")

    # Left: Higher-is-better metrics (IoU, F-score, Missing-Region Acc, Observed Preservation)
    m_names = ["3D IoU", "F-score", "Missing-Region\nAccuracy", "Observed\nPreservation"]
    m_keys = ["iou_3d", "f_score", "missing_region_acc", "observed_preservation"]
    x = np.arange(len(m_names))
    bw = 0.34
    v_base = [summary["geometric_baseline"][k] for k in m_keys]
    v_ai = [summary["AnimalResUNet3D"][k] for k in m_keys]
    b1 = axes[0].bar(x - bw / 2, v_base, width=bw, label="Geometric Baseline (No AI)", color="#64748b")
    b2 = axes[0].bar(x + bw / 2, v_ai, width=bw, label="AnimalResUNet3D (Trained)", color="#10b981")
    for bar_set in (b1, b2):
        for bar in bar_set:
            h_v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h_v + 0.02, f"{h_v:.2f}", ha="center", color="#f8fafc", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_names)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("Held-Out Test Animals — Higher is Better")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    # Right: Lower-is-better geometric errors (Chamfer Distance & Point-to-Surface Distance)
    e_names = ["Chamfer Distance", "Point-to-Surface Dist"]
    e_keys = ["chamfer_dist", "point_to_surface_dist"]
    xe = np.arange(len(e_names))
    e_base = [summary["geometric_baseline"][k] for k in e_keys]
    e_ai = [summary["AnimalResUNet3D"][k] for k in e_keys]
    eb1 = axes[1].bar(xe - bw / 2, e_base, width=bw, label="Geometric Baseline", color="#f59e0b")
    eb2 = axes[1].bar(xe + bw / 2, e_ai, width=bw, label="AnimalResUNet3D", color="#38bdf8")
    for bar_set in (eb1, eb2):
        for bar in bar_set:
            h_v = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h_v + 0.002, f"{h_v:.4f}", ha="center", color="#f8fafc", fontsize=8)
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels(e_names)
    axes[1].set_ylim(0, max(e_base + e_ai) * 1.24)
    axes[1].set_title("Held-Out Test Animals — Geometric Error (Lower is Better)")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    fig.suptitle("CV-11 Animal Shape Completion Benchmark — 6 Unseen Held-Out Individuals (CV11-Animal3D-Synth-v1)", color="#f8fafc", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Plot visual Before / AI Completed / 3-Zone Provenance / GT grid
    vis_path = EXPERIMENTS_DIR / "charts" / "animal_before_after_provenance.png"
    if visual_samples:
        fig2, axes2 = plt.subplots(len(visual_samples), 4, figsize=(11, 2.8 * len(visual_samples)), dpi=150)
        fig2.patch.set_facecolor("#0f172a")
        if len(visual_samples) == 1:
            axes2 = np.expand_dims(axes2, axis=0)
        col_titles = [
            "1. Partial Input (Observed)",
            "2. AI Completed (True Color)",
            "3. 3-Zone Provenance",
            "4. Exact 3D Ground Truth",
        ]
        for r_i, (iid, sp, p_occ, p_rgb, pred_prob, pred_rgb, gt_occ, gt_rgb, m_ai) in enumerate(visual_samples):
            imgs = [
                _render_ortho_view(p_occ, p_rgb),
                _render_ortho_view((pred_prob >= 0.5).astype(np.float32), pred_rgb),
                _render_provenance_view(pred_prob, p_occ),
                _render_ortho_view(gt_occ, gt_rgb),
            ]
            for c_i, im in enumerate(imgs):
                ax = axes2[r_i, c_i]
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                for spn in ax.spines.values():
                    spn.set_color("#334155")
                if r_i == 0:
                    ax.set_title(col_titles[c_i], color="#f8fafc", fontsize=9, fontweight="bold")
                if c_i == 0:
                    ax.set_ylabel(f"{iid}\nIoU={m_ai['iou_3d']:.2f}", color="#e2e8f0", fontsize=9)
        fig2.suptitle("Held-Out Test Animals: Before -> AI Completion -> Strict 3-Zone Provenance vs GT", color="#f8fafc", fontsize=11, fontweight="bold")
        fig2.tight_layout()
        fig2.savefig(vis_path, dpi=150, facecolor=fig2.get_facecolor())
        plt.close(fig2)

    # Also plot training curves if train_log_animal_completion.csv exists
    tlog = EXPERIMENTS_DIR / "train_log_animal_completion.csv"
    if tlog.exists():
        ep_x, tr_l, va_l, tr_i, va_i = [], [], [], [], []
        with tlog.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ep_x.append(int(row["epoch"]))
                tr_l.append(float(row["train_loss"]))
                va_l.append(float(row["val_loss"]))
                tr_i.append(float(row["train_iou"]))
                va_i.append(float(row["val_iou"]))
        if ep_x:
            fig3, ax3 = plt.subplots(1, 2, figsize=(11, 4.0), dpi=160)
            fig3.patch.set_facecolor("#0f172a")
            for ax in ax3:
                ax.set_facecolor("#1e293b")
                ax.tick_params(colors="#cbd5e1")
                ax.xaxis.label.set_color("#e2e8f0")
                ax.yaxis.label.set_color("#e2e8f0")
                ax.title.set_color("#f8fafc")
                ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
            ax3[0].plot(ep_x, tr_l, label="Train Loss", color="#38bdf8", linewidth=2)
            ax3[0].plot(ep_x, va_l, label="Val Loss", color="#f59e0b", linewidth=2)
            ax3[0].set_title("AnimalResUNet3D Training & Validation Loss")
            ax3[0].set_xlabel("Epoch")
            ax3[0].legend(facecolor="#0f172a", labelcolor="#f8fafc")

            ax3[1].plot(ep_x, tr_i, label="Train 3D IoU", color="#38bdf8", linewidth=2)
            ax3[1].plot(ep_x, va_i, label="Val 3D IoU", color="#10b981", linewidth=2)
            ax3[1].set_title("AnimalResUNet3D 3D IoU Convergence")
            ax3[1].set_xlabel("Epoch")
            ax3[1].legend(facecolor="#0f172a", labelcolor="#f8fafc")
            fig3.tight_layout()
            fig3.savefig(EXPERIMENTS_DIR / "charts" / "animal_training_curves.png", dpi=160, facecolor=fig3.get_facecolor())
            plt.close(fig3)

    for meth in ("geometric_baseline", "AnimalResUNet3D"):
        log_experiment(
            branch="animal_completion_eval",
            model_name=meth,
            dataset="CV11-Animal3D-Synth-v1",
            split=f"held_out_test={sorted(test_ids)} (12 partial scans)",
            checkpoint=str(ANIMAL_CKPT if meth == "AnimalResUNet3D" else "none"),
            vram_peak_gb=max(vram_peaks) if (meth == "AnimalResUNet3D" and vram_peaks) else 0.0,
            runtime_sec=round(time.time() - t0, 2),
            metrics=summary[meth],
            notes="Strict per-individual held-out test evaluation across all 6 required metrics",
        )

    print("ANIMAL_EVAL_DONE:", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    evaluate_animal_branch()
