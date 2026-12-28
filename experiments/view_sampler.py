"""
Deterministic Sparse-View Sampler for DTU pair.txt (CV-11).

Generates reproducible `uniform` vs `random` (fixed seed) view selection files
for 2 / 3 / 5 views so MVSNet & CasMVSNet are evaluated on the exact same views.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_pair_txt(path: Path) -> tuple[int, list[tuple[int, list[tuple[int, float]]]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total_views = int(lines[0])
    entries: list[tuple[int, list[tuple[int, float]]]] = []
    idx = 1
    for _ in range(total_views):
        ref_id = int(lines[idx])
        parts = lines[idx + 1].split()
        num_src = int(parts[0])
        srcs = [(int(parts[1 + 2 * k]), float(parts[2 + 2 * k])) for k in range(num_src)]
        entries.append((ref_id, srcs))
        idx += 2
    return total_views, entries


def select_source_views(
    ref_id: int,
    srcs: list[tuple[int, float]],
    num_views: int,
    sampling: str,
    rng: random.Random,
    total_views: int,
) -> list[tuple[int, float]]:
    need = max(1, num_views - 1)
    if sampling == "uniform":
        # Evenly spread indices across the ranked candidate source views
        if len(srcs) <= need:
            chosen = list(srcs)
        elif need == 1:
            chosen = [srcs[0]]
        else:
            step = (len(srcs) - 1) / (need - 1)
            idxs = sorted({min(len(srcs) - 1, round(k * step)) for k in range(need)})
            chosen = [srcs[i] for i in idxs]
    elif sampling == "random":
        # Sample randomly from candidate source pool (or all other views if pool too small)
        pool = list(srcs) if len(srcs) >= need else [
            (vid, 1.0) for vid in range(total_views) if vid != ref_id
        ]
        chosen = rng.sample(pool, k=min(need, len(pool)))
    else:
        raise ValueError(f"Unsupported sampling mode: {sampling}")

    # Pad back to original list length with remaining views so loaders expecting 10 srcs never break
    chosen_ids = {vid for vid, _ in chosen}
    rest = [(vid, score) for vid, score in srcs if vid not in chosen_ids]
    return chosen + rest


def write_pair_txt(
    out_path: Path,
    total_views: int,
    entries: list[tuple[int, list[tuple[int, float]]]],
) -> None:
    lines = [str(total_views)]
    for ref_id, srcs in entries:
        lines.append(str(ref_id))
        flat = [str(len(srcs))]
        for vid, score in srcs:
            flat.extend([str(vid), f"{score:.4f}"])
        lines.append(" ".join(flat))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Create uniform/random sparse-view DTU pair.txt")
    p.add_argument("--input", type=Path, required=True, help="Original DTU pair.txt")
    p.add_argument("--output", type=Path, required=True, help="Output pair.txt")
    p.add_argument("--views", type=int, required=True, choices=[2, 3, 5])
    p.add_argument("--sampling", required=True, choices=["uniform", "random"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    total_views, entries = parse_pair_txt(args.input)
    rng = random.Random(args.seed)

    new_entries = [
        (ref_id, select_source_views(ref_id, srcs, args.views, args.sampling, rng, total_views))
        for ref_id, srcs in entries
    ]
    write_pair_txt(args.output, total_views, new_entries)
    print(f"Saved {args.sampling} ({args.views} views, seed={args.seed}) -> {args.output}")


if __name__ == "__main__":
    main()
