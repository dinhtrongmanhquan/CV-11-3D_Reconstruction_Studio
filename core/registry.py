"""Unified Dataset Registry with license, provenance, and strict Official 79/18/22 Train/Val/Test split tracking."""

from __future__ import annotations

import json
import time
from typing import Any

from core.config import (
    DATASETS_DIR,
    DTU_ML_DIR,
    DTU_TEST_DIR,
    DTU_TRAIN_DIR,
    HELD_OUT_DTU_SCANS,
    OFFICIAL_DTU_TEST_SCANS,
    OFFICIAL_DTU_TRAIN_SCANS,
    OFFICIAL_DTU_VAL_SCANS,
)
from pipelines.dtu_mvs.dtu_official_loader import has_official_dtu_training, list_all_119_dtu_scenes

REGISTRY_PATH = DATASETS_DIR / "registry.json"


def build_default_registry() -> dict[str, Any]:
    dtu_test_scans = sorted(
        (p.name for p in DTU_TEST_DIR.iterdir() if p.is_dir() and p.name.startswith("scan")),
        key=lambda s: int(s.replace("scan", "")) if s.replace("scan", "").isdigit() else 9999,
    ) if DTU_TEST_DIR.exists() else []

    all_119 = list_all_119_dtu_scenes()
    has_official_tr = has_official_dtu_training()
    tr_ready = [s["name"] for s in all_119 if s["split"] == "train"]
    va_ready = [s["name"] for s in all_119 if s["split"] == "val"]
    te_ready = [s["name"] for s in all_119 if s["split"] == "test"]

    animal_split_path = DATASETS_DIR / "animals" / "splits" / "split_manifest.json"
    animal_split = json.loads(animal_split_path.read_text(encoding="utf-8")) if animal_split_path.exists() else None

    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anti_leakage_policy": "Canonical Yao Yao MVSNet / CasMVSNet 79 Train / 18 Val / 22 Test scene split (ZERO overlap) + individual-level Animal split.",
        "datasets": {
            "dtu_mvs_official_119": {
                "name": "Official DTU MVS Preprocessed Dataset (119 scenes: 79 Train + 18 Val + 22 Test)",
                "branch": "dtu_mvs",
                "status": "local_ready" if has_official_tr else "missing",
                "local_path": str(DTU_TRAIN_DIR),
                "source": "Aanæs et al., IJCV 2016 + Yao Yao et al., ECCV 2018 (MVSNet / CasMVSNet Preprocessed DTU)",
                "license": "Academic / Research Use",
                "object_type": "119 rigid tabletop objects, sculptures, groceries & architectural miniatures across 7 lighting conditions",
                "camera_calibration": "Exact 4x4 extrinsics + 3x3 intrinsics (160x128 Stage-1 & 640x512 Stage-3) + pair.txt (49 views x 7 lights = 343 images/scene)",
                "ground_truth_status": "Official Laser-Scanned Ground-Truth Depth Maps (.pfm, 5,831 maps) + Observation Masks (depth_visual_*.png)",
                "splits": {
                    "official_train_scenes": tr_ready or OFFICIAL_DTU_TRAIN_SCANS,
                    "official_val_scenes": va_ready or OFFICIAL_DTU_VAL_SCANS,
                    "official_test_scenes": te_ready or OFFICIAL_DTU_TEST_SCANS,
                    "benchmark_test_subset": HELD_OUT_DTU_SCANS,
                },
                "counts": {
                    "total_scenes": len(all_119),
                    "train_scenes": len(tr_ready),
                    "val_scenes": len(va_ready),
                    "test_scenes": len(te_ready),
                    "rectified_images": len(all_119) * 49 * 7 if has_official_tr else 0,
                    "laser_pfm_depths": len(all_119) * 49 if has_official_tr else 0,
                },
            },
            "dtu_test_22": {
                "name": "DTU MVS High-Resolution Evaluation Set (22 held-out scenes, 1600x1200)",
                "branch": "dtu_mvs",
                "status": "local_ready" if dtu_test_scans else "missing",
                "local_path": str(DTU_TEST_DIR),
                "source": "Aanæs et al., IJCV 2016 (DTU Evaluation Set)",
                "license": "Academic / Research Use",
                "object_type": "22 held-out evaluation scenes (ZERO overlap with 79 Train / 18 Val)",
                "camera_calibration": "Full-resolution 1600x1200 intrinsics + 4x4 extrinsics + pair.txt (49 views/scene)",
                "ground_truth_status": "Official DTU Laser PFM Fused 3D Point Clouds (_cache/laser_gt_ply/*_laser_gt.ply) + 49-view Teacher Proxy",
                "splits": {
                    "held_out_test_scenes": dtu_test_scans,
                    "primary_benchmark_subset": [s for s in HELD_OUT_DTU_SCANS if s in dtu_test_scans],
                },
                "total_scenes": len(dtu_test_scans),
                "ml_cache_present": (DTU_ML_DIR / "dataset_meta.json").exists(),
            },
            "cv11_animal3d_synth_v1": {
                "name": "CV11-Animal3D-Synth-v1 (Multi-Species Articulated 3D Animals)",
                "branch": "animal_completion",
                "status": "local_ready" if animal_split else "pending_build",
                "local_path": str(DATASETS_DIR / "animals"),
                "source": "Locally synthesized articulated 3D quadruped & wildlife meshes + multi-view partial occlusion scans",
                "license": "CC0-1.0 / Open Academic (Generated Locally for CV-11)",
                "object_type": "3D Animals (6 species: dog, cat, horse, deer, bear, elephant — 6 distinct individuals each = 36 individuals)",
                "camera_calibration": "Exact virtual pinhole intrinsics & multi-angle extrinsics + partial occluded point clouds",
                "ground_truth_status": "Exact Watertight 3D GT Mesh + 64^3 Occupancy Voxels + Dense Surface Point Cloud",
                "splits": animal_split["splits"] if animal_split else {"train": [], "val": [], "test": []},
                "split_unit": "individual_id (ZERO frames or views of any test individual appear in train/val)",
            },
            "external_animal_references": {
                "name": "External Animal 3D Benchmark Audit (SMAL / Animal3D / DOVE)",
                "branch": "animal_completion",
                "status": "audited_external",
                "license_audit": {
                    "SMAL": "Requires manual academic registration at smal.is.tue.mpg.de (non-redistributable)",
                    "Animal3D": "Academic research license (Xu et al., ICCV 2023); requires SMAL mesh download separately",
                    "DOVE": "BSD-3 / Research (Wu et al., 3DV 2022); primarily birds from YouTube monocular clips without laser 3D GT",
                },
                "note": "Documented per DATASET_POLICY.md; local pipeline uses CC0 CV11-Animal3D-Synth-v1 for reproducible exact-GT benchmarking.",
            },
        },
    }


def load_registry(refresh: bool = False) -> dict[str, Any]:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if refresh or not REGISTRY_PATH.exists():
        reg = build_default_registry()
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        return reg
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
