"""
Generate publication-ready summary tables and 300-DPI charts for CV-11
(Word report & Poster A1) from experiments/dtu_subset_logs.csv.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("accuracy_mm"):
                continue
            rows.append({
                "scene": r["scene"],
                "model": r["model"],
                "views": int(r["views"]),
                "sampling": r["sampling"],
                "accuracy_mm": float(r["accuracy_mm"]),
                "completeness_mm": float(r["completeness_mm"]),
                "overall_chamfer_mm": float(r["overall_chamfer_mm"]),
                "vram_peak_gb": float(r["vram_peak_gb"] or 0.0),
                "runtime_sec": float(r["runtime_sec"] or 0.0),
            })
    return rows


def aggregate(rows: list[dict]) -> dict[tuple[str, int, str], dict]:
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["model"], r["views"], r["sampling"])].append(r)

    summary = {}
    for key, items in sorted(buckets.items()):
        summary[key] = {
            "n_scenes": len(items),
            "accuracy_mm": float(np.mean([x["accuracy_mm"] for x in items])),
            "completeness_mm": float(np.mean([x["completeness_mm"] for x in items])),
            "overall_chamfer_mm": float(np.mean([x["overall_chamfer_mm"] for x in items])),
            "vram_peak_gb": float(np.max([x["vram_peak_gb"] for x in items])),
            "runtime_sec": float(np.mean([x["runtime_sec"] for x in items])),
        }
    return summary


def write_markdown_summary(summary: dict, out_md: Path) -> None:
    lines = [
        "# Bảng Tổng Hợp Thực Nghiệm DTU — Đề Tài CV-11",
        "",
        "| Mô hình | Số view | Chọn góc | Số cảnh | Accuracy (mm ↓) | Completeness (mm ↓) | Chamfer / Overall (mm ↓) | VRAM đỉnh (GB) | Thời gian TB (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (model, views, sampling), v in summary.items():
        lines.append(
            f"| {model} | {views} | {sampling} | {v['n_scenes']} | "
            f"{v['accuracy_mm']:.3f} | {v['completeness_mm']:.3f} | **{v['overall_chamfer_mm']:.3f}** | "
            f"{v['vram_peak_gb']:.2f} | {v['runtime_sec']:.1f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_charts(summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = sorted({k[0] for k in summary})
    views_list = sorted({k[1] for k in summary})

    # Chart 1: Overall Chamfer vs Number of Views (Uniform)
    plt.figure(figsize=(7.5, 4.6), dpi=300)
    for m in models:
        xs, ys = [], []
        for v in views_list:
            if (m, v, "uniform") in summary:
                xs.append(v)
                ys.append(summary[(m, v, "uniform")]["overall_chamfer_mm"])
        if xs:
            plt.plot(xs, ys, marker="o", linewidth=2.2, label=m)
    plt.title("Ảnh hưởng của số góc nhìn (2/3/5 view - Uniform) đến Chamfer Distance")
    plt.xlabel("Số góc nhìn (Views)")
    plt.ylabel("Overall Chamfer Distance (mm — càng thấp càng tốt)")
    plt.xticks(views_list)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "chart1_views_scaling.png")
    plt.close()

    # Chart 2: Uniform vs Random comparison
    plt.figure(figsize=(8.0, 4.6), dpi=300)
    x = np.arange(len(views_list))
    width = 0.35
    ref_model = "mvsnet_finetuned" if "mvsnet_finetuned" in models else models[0]
    u_vals = [summary.get((ref_model, v, "uniform"), {}).get("overall_chamfer_mm", 0) for v in views_list]
    r_vals = [summary.get((ref_model, v, "random"), {}).get("overall_chamfer_mm", 0) for v in views_list]
    plt.bar(x - width / 2, u_vals, width, label="Uniform")
    plt.bar(x + width / 2, r_vals, width, label="Random (seed=42)")
    plt.title(f"So sánh chọn góc Uniform vs Random ({ref_model})")
    plt.xlabel("Số góc nhìn (Views)")
    plt.ylabel("Overall Chamfer Distance (mm ↓)")
    plt.xticks(x, [f"{v} views" for v in views_list])
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "chart2_uniform_vs_random.png")
    plt.close()

    # Chart 3: Accuracy vs Completeness & VRAM (3 views Uniform)
    plt.figure(figsize=(8.0, 4.6), dpi=300)
    xm = np.arange(len(models))
    w = 0.25
    acc = [summary.get((m, 3, "uniform"), {}).get("accuracy_mm", 0) for m in models]
    comp = [summary.get((m, 3, "uniform"), {}).get("completeness_mm", 0) for m in models]
    ov = [summary.get((m, 3, "uniform"), {}).get("overall_chamfer_mm", 0) for m in models]
    plt.bar(xm - w, acc, w, label="Accuracy (mm ↓)")
    plt.bar(xm, comp, w, label="Completeness (mm ↓)")
    plt.bar(xm + w, ov, w, label="Overall Chamfer (mm ↓)")
    plt.title("So sánh các mô hình tại cấu hình 3 views (Uniform)")
    plt.ylabel("Sai số hình học (mm — càng thấp càng tốt)")
    plt.xticks(xm, models, rotation=10)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "chart3_model_comparison_3v.png")
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize and plot CV-11 DTU experiment logs")
    p.add_argument("--csv", type=Path, default=Path("experiments/dtu_subset_logs.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("experiments/charts"))
    args = p.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        print(f"Chưa có dữ liệu thực nghiệm trong {args.csv}. Hãy chạy notebook Kaggle/Colab trước.")
        return

    summary = aggregate(rows)
    out_md = args.out_dir / "summary_table.md"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_markdown_summary(summary, out_md)
    plot_charts(summary, args.out_dir)
    print(f"Đã xuất bảng tổng hợp: {out_md}")
    print(f"Đã xuất 3 biểu đồ 300-DPI tại: {args.out_dir}")


if __name__ == "__main__":
    main()
