"""
Quantitative Multi-Algorithm MVS Benchmark on Held-Out DTU Test Scenes (CV-11).

Compares 3 distinct MVS methods on the EXACT same held-out test scenes (`scan9`, `scan24`, `scan114`)
across sparse view counts (2, 3, 5 views) and sampling modes (`optimal` vs `random`):
  1. `casmvsnet`   — Cascade MVSNet (official DTU pretrained baseline)
  2. `patchmatch`  — PatchmatchMVS (PyTorch CUDA multi-scale PatchMatch Stereo, zero-shot geometric)
  3. `mvsnet`      — MVSNetClassic (single-stage 3D-CNN trained strictly on local train split)

Scientific Protocol Notice:
  Evaluates predicted fused point clouds against `data_dtu/ml_dataset/complete_ply/{scan}_49v.ply`
  (49-view dense teacher reference). Every logged row is explicitly labeled `DTU-Local-49v-Proxy`
  so it is never confused with Official DTU Laser STL + ObsMask metrics.

Writes:
  - experiments/dtu_subset_logs.csv
  - experiments/experiment_registry.json
  - fallback_dtu/metrics.json (real measured numbers replacing placeholders!)
  - experiments/charts/dtu_mvs_comparison.png (publication 300-DPI chart)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import (  # noqa: E402
    CAS_PY,
    CASMVS_CKPT,
    DTU_ML_DIR,
    DTU_TEST_DIR,
    EXPERIMENTS_DIR,
    FALLBACK_DIR,
    HELD_OUT_DTU_SCANS,
    MVSNET_CKPT,
    WEB_PY,
    get_subprocess_env,
    resolve_python,
)
from core.experiment_manager import log_experiment  # noqa: E402
from experiments.eval_dtu_metrics import evaluate_dtu_pair  # noqa: E402


def _run_one(scan: str, model: str, views: int, sampling: str, env: dict[str, str]) -> dict:
    scan_dir = DTU_TEST_DIR / scan
    gt_ply = DTU_ML_DIR / "complete_ply" / f"{scan}_49v.ply"
    if not gt_ply.exists():
        raise FileNotFoundError(f"Missing proxy GT: {gt_ply}")

    cas_py = resolve_python(CAS_PY)
    web_py = resolve_python(WEB_PY)

    with tempfile.TemporaryDirectory(prefix=f"cv11_bm_{scan}_{model}_") as tmp:
        tmp_path = Path(tmp)
        infer_dir = tmp_path / "infer"
        out_glb = tmp_path / "result.glb"
        fused_ply = tmp_path / "fused.ply"

        t0 = time.time()
        if model == "casmvsnet":
            cmd = [
                cas_py, str(BASE_DIR / "backend" / "mvs_infer_sparse.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--ckpt", str(CASMVS_CKPT), "--views", str(views), "--mode", sampling,
                "--max-w", "640", "--max-h", "480",
            ]
        elif model == "patchmatch":
            cmd = [
                cas_py, str(BASE_DIR / "pipelines" / "dtu_mvs" / "algorithms" / "patchmatch_mvs.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--views", str(views), "--mode", sampling,
                "--max-w", "640", "--max-h", "480",
            ]
        elif model == "mvsnet":
            cmd = [
                cas_py, str(BASE_DIR / "pipelines" / "dtu_mvs" / "algorithms" / "mvsnet_infer.py"),
                "--scan-dir", str(scan_dir), "--out-dir", str(infer_dir),
                "--ckpt", str(MVSNET_CKPT), "--views", str(views), "--mode", sampling,
                "--max-w", "512", "--max-h", "384",
            ]
        else:
            raise ValueError(f"Unknown model {model}")

        r1 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if r1.returncode != 0 or not (infer_dir / "meta.json").exists():
            raise RuntimeError(f"Inference failed ({model}/{scan}/{views}v): {r1.stderr[-400:]}")

        r2 = subprocess.run(
            [
                web_py, str(BASE_DIR / "backend" / "mesh_reconstruct.py"),
                "--infer-dir", str(infer_dir),
                "--dst-glb", str(out_glb),
                "--completion", "balanced",
                "--poisson-depth", "8",
                "--max-faces", "40000",
                "--save-ply", str(fused_ply),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if r2.returncode != 0 or not fused_ply.exists():
            raise RuntimeError(f"Fusion failed ({model}/{scan}/{views}v): {r2.stderr[-400:]}")

        runtime_sec = round(time.time() - t0, 2)
        meta = json.loads((infer_dir / "meta.json").read_text(encoding="utf-8"))
        metrics = evaluate_dtu_pair(fused_ply, gt_ply, voxel_size=0.5, max_dist=20.0)

        return {
            "scene": scan,
            "model": model,
            "views": views,
            "sampling": sampling,
            "img_size": meta.get("img_size", "640x480"),
            "accuracy_mm": metrics["accuracy_mm"],
            "completeness_mm": metrics["completeness_mm"],
            "overall_chamfer_mm": metrics["overall_chamfer_mm"],
            "vram_peak_gb": meta.get("vram_peak_gb", 0.0),
            "runtime_sec": runtime_sec,
            "notes": "DTU-Local-49v-Proxy (held-out split; not official laser STL)",
        }


def _plot_comparison(rows: list[dict], out_png: Path) -> None:
    models = [m for m in ("casmvsnet", "patchmatch", "mvsnet") if any(r["model"] == m for r in rows)]
    labels = {"casmvsnet": "CasMVSNet (Baseline)", "patchmatch": "PatchmatchMVS (CUDA)", "mvsnet": "MVSNetClassic (Trained)"}
    colors = {"casmvsnet": "#2563eb", "patchmatch": "#10b981", "mvsnet": "#f59e0b"}
    views_list = [2, 3, 5]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=180)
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

    # Panel 1: Overall Chamfer (mm, lower is better) vs Views (optimal)
    for m in models:
        ys = []
        for v in views_list:
            sub = [r["overall_chamfer_mm"] for r in rows if r["model"] == m and r["views"] == v and r["sampling"] == "optimal"]
            ys.append(float(np.mean(sub)) if sub else np.nan)
        axes[0].plot(views_list, ys, marker="o", linewidth=2.2, label=labels[m], color=colors[m])
    axes[0].set_title("Overall Chamfer Error vs Views (Lower = Better)")
    axes[0].set_xlabel("Input Views")
    axes[0].set_ylabel("Overall Error (mm)")
    axes[0].set_xticks(views_list)
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    # Panel 2: Accuracy vs Completeness (3-view optimal mean across held-out scenes)
    x = np.arange(len(models))
    w = 0.34
    accs = [float(np.mean([r["accuracy_mm"] for r in rows if r["model"] == m and r["views"] == 3 and r["sampling"] == "optimal"])) for m in models]
    comps = [float(np.mean([r["completeness_mm"] for r in rows if r["model"] == m and r["views"] == 3 and r["sampling"] == "optimal"])) for m in models]
    axes[1].bar(x - w / 2, accs, width=w, label="Accuracy (mm)", color="#38bdf8")
    axes[1].bar(x + w / 2, comps, width=w, label="Completeness (mm)", color="#a78bfa")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m for m in models])
    axes[1].set_title("3-View Accuracy vs Completeness (Held-Out)")
    axes[1].set_ylabel("Distance Error (mm)")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    # Panel 3: Peak VRAM (GB) on RTX 3050 4GB
    vrams = [float(np.max([r["vram_peak_gb"] for r in rows if r["model"] == m])) for m in models]
    bars = axes[2].bar(models, vrams, color=[colors[m] for m in models], width=0.5)
    axes[2].axhline(2.4, color="#ef4444", linestyle="--", linewidth=1.4, label="RTX 3050 Safe Limit (2.4 GB)")
    for b, val in zip(bars, vrams):
        axes[2].text(b.get_x() + b.get_width() / 2, val + 0.06, f"{val:.2f} GB", ha="center", color="#f8fafc", fontsize=9)
    axes[2].set_title("Peak GPU VRAM on RTX 3050 4 GB")
    axes[2].set_ylabel("Peak Allocated VRAM (GB)")
    axes[2].set_ylim(0, 3.0)
    axes[2].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    fig.suptitle("CV-11 Multi-Algorithm MVS Benchmark — Held-Out DTU (scan9, scan24, scan114) [DTU-Local-49v-Proxy]", color="#f8fafc", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_benchmark(reuse_existing: bool = True) -> list[dict]:
    env = get_subprocess_env()
    scenes = list(HELD_OUT_DTU_SCANS)  # scan9, scan24, scan114
    models = ["casmvsnet", "patchmatch"]
    if MVSNET_CKPT.exists():
        models.append("mvsnet")

    plan = []
    for scan in scenes:
        for m in models:
            for v in (2, 3, 5):
                plan.append((scan, m, v, "optimal"))
    for m in models:
        plan.append(("scan9", m, 3, "random"))

    csv_path = EXPERIMENTS_DIR / "dtu_subset_logs.csv"
    headers = [
        "scene", "model", "views", "sampling", "img_size",
        "accuracy_mm", "completeness_mm", "overall_chamfer_mm",
        "vram_peak_gb", "runtime_sec", "notes",
    ]
    rows: list[dict] = []
    existing_keys: set[tuple] = set()
    if reuse_existing and csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    parsed = {
                        "scene": r["scene"], "model": r["model"], "views": int(r["views"]),
                        "sampling": r["sampling"], "img_size": r["img_size"],
                        "accuracy_mm": float(r["accuracy_mm"]), "completeness_mm": float(r["completeness_mm"]),
                        "overall_chamfer_mm": float(r["overall_chamfer_mm"]),
                        "vram_peak_gb": float(r["vram_peak_gb"]), "runtime_sec": float(r["runtime_sec"]),
                        "notes": r["notes"],
                    }
                    key = (parsed["scene"], parsed["model"], parsed["views"], parsed["sampling"])
                    if key not in existing_keys:
                        rows.append(parsed)
                        existing_keys.add(key)
                except Exception:
                    pass
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)

    for idx, (scan, m, v, samp) in enumerate(plan, 1):
        if (scan, m, v, samp) in existing_keys:
            print(f"[{idx}/{len(plan)}] Reusing cached {m} on {scan} ({v}v, {samp})", flush=True)
            continue
        print(f"[{idx}/{len(plan)}] Running {m} on {scan} ({v}v, {samp})...", flush=True)
        row = _run_one(scan, m, v, samp, env)
        rows.append(row)
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=headers).writerow(row)
        print(f"   -> Acc={row['accuracy_mm']}mm Comp={row['completeness_mm']}mm Overall={row['overall_chamfer_mm']}mm VRAM={row['vram_peak_gb']}GB ({row['runtime_sec']}s)", flush=True)

    # Log aggregated benchmark summary into Experiment Registry
    for m in models:
        sub3 = [r for r in rows if r["model"] == m and r["views"] == 3 and r["sampling"] == "optimal"]
        sub5 = [r for r in rows if r["model"] == m and r["views"] == 5 and r["sampling"] == "optimal"]
        log_experiment(
            branch="dtu_mvs_benchmark",
            model_name=m,
            dataset="DTU-Local-49v-Proxy",
            split=f"held_out_test={scenes}",
            config={"views": [2, 3, 5], "sampling": ["optimal", "random"]},
            checkpoint=str(CASMVS_CKPT if m == "casmvsnet" else (MVSNET_CKPT if m == "mvsnet" else "zero_shot_patchmatch")),
            vram_peak_gb=round(float(max(r["vram_peak_gb"] for r in rows if r["model"] == m)), 2),
            runtime_sec=round(float(np.mean([r["runtime_sec"] for r in sub3])), 2),
            metrics={
                "3v_accuracy_mm": round(float(np.mean([r["accuracy_mm"] for r in sub3])), 4),
                "3v_completeness_mm": round(float(np.mean([r["completeness_mm"] for r in sub3])), 4),
                "3v_overall_mm": round(float(np.mean([r["overall_chamfer_mm"] for r in sub3])), 4),
                "5v_overall_mm": round(float(np.mean([r["overall_chamfer_mm"] for r in sub5])), 4),
            },
            notes="Measured against 49-view dense teacher proxy on held-out test scenes (not official laser STL)",
        )

    # Update fallback_dtu/metrics.json with real measured scan9 metrics!
    metrics_json = {
        "protocol": "DTU-Local-49v-Proxy (Held-Out Test: scan9, scan24, scan114)",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {},
    }
    for m in models:
        metrics_json["models"][m] = {}
        for v in (2, 3, 5):
            r_s9 = next((r for r in rows if r["scene"] == "scan9" and r["model"] == m and r["views"] == v and r["sampling"] == "optimal"), None)
            if r_s9:
                metrics_json["models"][m][f"{v}v"] = {
                    "scene": "scan9",
                    "accuracy_mm": r_s9["accuracy_mm"],
                    "completeness_mm": r_s9["completeness_mm"],
                    "chamfer_mm": r_s9["overall_chamfer_mm"],
                    "vram_gb": r_s9["vram_peak_gb"],
                    "runtime_sec": r_s9["runtime_sec"],
                }
    (FALLBACK_DIR / "metrics.json").write_text(json.dumps(metrics_json, ensure_ascii=False, indent=2), encoding="utf-8")

    chart_path = EXPERIMENTS_DIR / "charts" / "dtu_mvs_comparison.png"
    _plot_comparison(rows, chart_path)
    print(f"BENCHMARK_COMPLETE: {len(rows)} runs saved -> {csv_path} & {chart_path}")
    return rows


if __name__ == "__main__":
    run_benchmark()
