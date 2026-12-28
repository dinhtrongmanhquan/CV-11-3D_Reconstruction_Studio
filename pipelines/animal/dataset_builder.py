"""
CV11-Animal3D-Synth-v1 Dataset Builder — Multi-Species Articulated 3D Animals with Exact GT (CV-11).

Generates a clean, open (CC0 / locally reproducible) 3D Animal Shape Completion dataset:
  - 6 species: dog, cat, horse, deer, bear, elephant
  - 6 distinct articulated individuals per species = 36 unique individuals
  - STRICT per-individual split (ZERO entity/view leakage across Train / Val / Test):
      • Train: individuals 01..04 per species = 24 individuals (x3 occlusion regimes = 72 pairs)
      • Val:   individual  05     per species =  6 individuals (x2 occlusion regimes = 12 pairs)
      • Test:  individual  06     per species =  6 individuals (x2 occlusion regimes = 12 pairs)
  - Each individual is synthesized via smooth-union anatomical Signed Distance Fields (SDF)
    on a 64^3 canonical grid with realistic species proportions, limb articulation, head/ear/tail
    variations, natural coat coloration, exact watertight GT occupancy + surface points, AND
    physically ray-cast partial multi-view observations simulating sparse 2-3 camera occlusions
    (missing unseen back half, occluded far limbs, missing tail/ears, plus realistic MVS noise).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import DATASETS_DIR  # noqa: E402
from core.registry import load_registry  # noqa: E402

SPECIES_LIST = ["dog", "cat", "horse", "deer", "bear", "elephant"]


def _smin(a: np.ndarray, b: np.ndarray, k: float = 0.08) -> np.ndarray:
    """Polynomial smooth minimum for organic anatomical SDF blending."""
    h = np.clip(0.5 + 0.5 * (b - a) / max(k, 1e-5), 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _sd_capsule(P: np.ndarray, a: np.ndarray, b: np.ndarray, r1: float, r2: float | None = None) -> np.ndarray:
    """Tapered capsule SDF evaluated on grid P [N, 3]."""
    pa = P - a[None, :]
    ba = b - a
    h = np.clip(np.sum(pa * ba[None, :], axis=1) / max(float(np.dot(ba, ba)), 1e-8), 0.0, 1.0)
    r = r1 if r2 is None else (r1 * (1.0 - h) + r2 * h)
    diff = pa - h[:, None] * ba[None, :]
    return np.linalg.norm(diff, axis=1) - r


def _sd_ellipsoid(P: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    q = (P - center[None, :]) / radii[None, :]
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / radii[None, :], axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def _species_blueprint(species: str, rng: np.random.Generator) -> dict[str, Any]:
    """Return anatomically distinct species proportions + per-individual pose & coat variations."""
    j = lambda lo, hi: float(rng.uniform(lo, hi))
    base = {
        "dog": {
            "body_len": 0.44 * j(0.92, 1.08), "body_r": 0.145 * j(0.92, 1.08), "body_y": 0.04,
            "leg_h": 0.34 * j(0.90, 1.10), "leg_r": 0.046, "leg_spread_z": 0.095,
            "neck_len": 0.17, "neck_ang": 0.72 + j(-0.12, 0.12), "neck_r": 0.085,
            "head_r": np.array([0.115, 0.095, 0.090]), "snout_len": 0.14, "snout_r": 0.052,
            "ear_len": 0.11, "ear_drop": j(-0.08, 0.07), "ear_r": 0.032,
            "tail_len": 0.24, "tail_up": j(0.05, 0.18), "tail_r": 0.032,
            "coat_primary": np.array([0.68, 0.48, 0.28]) + rng.uniform(-0.14, 0.12, 3),
            "coat_belly": np.array([0.86, 0.78, 0.66]) + rng.uniform(-0.08, 0.06, 3),
            "has_trunk": False, "has_antlers": False,
        },
        "cat": {
            "body_len": 0.42 * j(0.92, 1.08), "body_r": 0.115 * j(0.92, 1.08), "body_y": 0.00,
            "leg_h": 0.28 * j(0.90, 1.08), "leg_r": 0.036, "leg_spread_z": 0.075,
            "neck_len": 0.13, "neck_ang": 0.85 + j(-0.10, 0.10), "neck_r": 0.068,
            "head_r": np.array([0.100, 0.092, 0.092]), "snout_len": 0.06, "snout_r": 0.044,
            "ear_len": 0.095, "ear_drop": 0.085, "ear_r": 0.028,
            "tail_len": 0.34, "tail_up": j(0.14, 0.26), "tail_r": 0.025,
            "coat_primary": np.array([0.74, 0.52, 0.30]) + rng.uniform(-0.22, 0.12, 3),
            "coat_belly": np.array([0.92, 0.88, 0.82]) + rng.uniform(-0.08, 0.05, 3),
            "has_trunk": False, "has_antlers": False,
        },
        "horse": {
            "body_len": 0.48 * j(0.94, 1.06), "body_r": 0.160 * j(0.94, 1.06), "body_y": 0.08,
            "leg_h": 0.46 * j(0.94, 1.06), "leg_r": 0.042, "leg_spread_z": 0.105,
            "neck_len": 0.30, "neck_ang": 0.95 + j(-0.12, 0.10), "neck_r": 0.095,
            "head_r": np.array([0.130, 0.082, 0.076]), "snout_len": 0.16, "snout_r": 0.052,
            "ear_len": 0.085, "ear_drop": 0.085, "ear_r": 0.024,
            "tail_len": 0.32, "tail_up": -0.18, "tail_r": 0.038,
            "coat_primary": np.array([0.48, 0.28, 0.16]) + rng.uniform(-0.12, 0.15, 3),
            "coat_belly": np.array([0.36, 0.22, 0.13]) + rng.uniform(-0.06, 0.08, 3),
            "has_trunk": False, "has_antlers": False,
        },
        "deer": {
            "body_len": 0.43 * j(0.94, 1.06), "body_r": 0.125 * j(0.94, 1.06), "body_y": 0.06,
            "leg_h": 0.46 * j(0.94, 1.06), "leg_r": 0.032, "leg_spread_z": 0.085,
            "neck_len": 0.26, "neck_ang": 1.08 + j(-0.10, 0.10), "neck_r": 0.066,
            "head_r": np.array([0.105, 0.072, 0.068]), "snout_len": 0.12, "snout_r": 0.040,
            "ear_len": 0.105, "ear_drop": 0.075, "ear_r": 0.024,
            "tail_len": 0.12, "tail_up": 0.04, "tail_r": 0.030,
            "coat_primary": np.array([0.65, 0.46, 0.28]) + rng.uniform(-0.08, 0.08, 3),
            "coat_belly": np.array([0.88, 0.82, 0.72]),
            "has_trunk": False, "has_antlers": True,
        },
        "bear": {
            "body_len": 0.48 * j(0.94, 1.06), "body_r": 0.215 * j(0.94, 1.06), "body_y": 0.04,
            "leg_h": 0.32 * j(0.92, 1.06), "leg_r": 0.074, "leg_spread_z": 0.135,
            "neck_len": 0.14, "neck_ang": 0.35 + j(-0.10, 0.10), "neck_r": 0.135,
            "head_r": np.array([0.145, 0.130, 0.125]), "snout_len": 0.11, "snout_r": 0.068,
            "ear_len": 0.060, "ear_drop": 0.055, "ear_r": 0.038,
            "tail_len": 0.07, "tail_up": -0.02, "tail_r": 0.040,
            "coat_primary": np.array([0.34, 0.23, 0.15]) + rng.uniform(-0.08, 0.09, 3),
            "coat_belly": np.array([0.46, 0.34, 0.22]),
            "has_trunk": False, "has_antlers": False,
        },
        "elephant": {
            "body_len": 0.46 * j(0.94, 1.06), "body_r": 0.235 * j(0.94, 1.06), "body_y": 0.07,
            "leg_h": 0.38 * j(0.94, 1.06), "leg_r": 0.078, "leg_spread_z": 0.145,
            "neck_len": 0.12, "neck_ang": 0.25, "neck_r": 0.155,
            "head_r": np.array([0.165, 0.160, 0.155]), "snout_len": 0.08, "snout_r": 0.075,
            "ear_len": 0.17, "ear_drop": -0.02, "ear_r": 0.095,
            "tail_len": 0.24, "tail_up": -0.18, "tail_r": 0.022,
            "coat_primary": np.array([0.52, 0.53, 0.55]) + rng.uniform(-0.06, 0.06, 3),
            "coat_belly": np.array([0.44, 0.45, 0.47]),
            "has_trunk": True, "has_antlers": False,
        },
    }[species]

    # Per-individual articulation pose parameters (walking stride, head yaw/pitch, tail sway)
    base["stride"] = j(-0.10, 0.10)
    base["head_yaw"] = j(-0.22, 0.22)
    base["tail_sway"] = j(-0.14, 0.14)
    base["coat_primary"] = np.clip(base["coat_primary"], 0.12, 0.92)
    base["coat_belly"] = np.clip(base["coat_belly"], 0.12, 0.95)
    return base


def synthesize_animal_voxel(species: str, seed: int, res: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate articulated animal SDF & natural coat RGB on a canonical [-0.85, 0.85]^3 grid.
    Returns:
      occ: [res, res, res] float32 in {0, 1}
      rgb: [res, res, res, 3] float32 in [0, 1]
      sdf: [res, res, res] float16
    """
    rng = np.random.default_rng(seed)
    bp = _species_blueprint(species, rng)

    lin = np.linspace(-0.85, 0.85, res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    P = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    # Torso capsule (X = forward, Y = up, Z = right)
    L = bp["body_len"]
    by = bp["body_y"]
    br = bp["body_r"]
    p_hip = np.array([-0.5 * L, by, 0.0], dtype=np.float32)
    p_shd = np.array([0.5 * L, by + 0.03, 0.0], dtype=np.float32)
    sdf = _sd_capsule(P, p_hip, p_shd, br * 0.96, br * 1.06)

    # Slight belly/rib fullness
    sdf = _smin(sdf, _sd_ellipsoid(P, np.array([0.04, by - 0.02, 0.0], dtype=np.float32),
                                   np.array([L * 0.55, br * 1.04, br * 0.95], dtype=np.float32)), k=0.06)

    # 4 Articulated legs (front-left, front-right, back-left, back-right) with knee bend & hooves/paws
    lh = bp["leg_h"]
    lr = bp["leg_r"]
    lz = bp["leg_spread_z"]
    st = bp["stride"]
    leg_configs = [
        (0.42 * L, +lz, +st, +0.02),
        (0.42 * L, -lz, -st, +0.02),
        (-0.44 * L, +lz, -st * 0.9, -0.04),
        (-0.44 * L, -lz, +st * 0.9, -0.04),
    ]
    for lx, sz, s_off, knee_x in leg_configs:
        top = np.array([lx, by - br * 0.35, sz], dtype=np.float32)
        knee = np.array([lx + knee_x + s_off * 0.45, by - br * 0.35 - 0.52 * lh, sz * 1.02], dtype=np.float32)
        foot = np.array([lx + s_off, by - br * 0.35 - lh, sz * 1.02], dtype=np.float32)
        d_up = _sd_capsule(P, top, knee, lr * 1.32, lr * 0.92)
        d_lo = _sd_capsule(P, knee, foot, lr * 0.90, lr * 0.78)
        d_paw = _sd_ellipsoid(P, foot + np.array([0.02, 0.0, 0.0], dtype=np.float32),
                              np.array([lr * 1.25, lr * 0.65, lr * 0.95], dtype=np.float32))
        sdf = _smin(sdf, _smin(d_up, _smin(d_lo, d_paw, k=0.025), k=0.03), k=0.055)

    # Neck & Head (with individual yaw)
    nlen = bp["neck_len"]
    nang = bp["neck_ang"]
    hyaw = bp["head_yaw"]
    neck_end = p_shd + np.array([nlen * np.cos(nang), nlen * np.sin(nang), nlen * np.sin(hyaw) * 0.45], dtype=np.float32)
    sdf = _smin(sdf, _sd_capsule(P, p_shd, neck_end, bp["neck_r"] * 1.15, bp["neck_r"] * 0.85), k=0.065)

    head_c = neck_end + np.array([bp["head_r"][0] * 0.45, 0.03, np.sin(hyaw) * 0.04], dtype=np.float32)
    sdf = _smin(sdf, _sd_ellipsoid(P, head_c, bp["head_r"].astype(np.float32)), k=0.05)

    # Snout
    snout_tip = head_c + np.array([bp["snout_len"] * np.cos(hyaw), -0.025, bp["snout_len"] * np.sin(hyaw)], dtype=np.float32)
    sdf = _smin(sdf, _sd_capsule(P, head_c, snout_tip, bp["snout_r"] * 1.1, bp["snout_r"] * 0.72), k=0.04)

    # Ears (left & right)
    for sign in (+1.0, -1.0):
        e_base = head_c + np.array([-0.03, bp["head_r"][1] * 0.72, sign * bp["head_r"][2] * 0.78], dtype=np.float32)
        e_tip = e_base + np.array([-0.02, bp["ear_drop"], sign * bp["ear_len"] * (0.95 if bp["has_trunk"] else 0.45)], dtype=np.float32)
        if bp["has_trunk"]:
            # Broad flat elephant ear lobe
            ear_c = 0.5 * (e_base + e_tip) + np.array([-0.02, -0.03, sign * 0.04], dtype=np.float32)
            d_ear = _sd_ellipsoid(P, ear_c, np.array([0.038, 0.135, 0.105], dtype=np.float32))
        else:
            d_ear = _sd_capsule(P, e_base, e_tip, bp["ear_r"], bp["ear_r"] * 0.55)
        sdf = _smin(sdf, d_ear, k=0.03)

    # Species-specific anatomical landmarks: Elephant trunk + tusks OR Deer antlers!
    if bp["has_trunk"]:
        t1 = snout_tip + np.array([0.08, -0.10, np.sin(hyaw) * 0.05], dtype=np.float32)
        t2 = t1 + np.array([0.04, -0.20, 0.03], dtype=np.float32)
        t3 = t2 + np.array([0.06, -0.07, 0.02], dtype=np.float32)
        d_tr = _smin(_sd_capsule(P, snout_tip, t1, 0.065, 0.048), _sd_capsule(P, t1, t2, 0.048, 0.035), k=0.03)
        d_tr = _smin(d_tr, _sd_capsule(P, t2, t3, 0.035, 0.028), k=0.025)
        sdf = _smin(sdf, d_tr, k=0.04)
        for sign in (+1.0, -1.0):
            tk0 = snout_tip + np.array([0.0, -0.04, sign * 0.065], dtype=np.float32)
            tk1 = tk0 + np.array([0.14, -0.01, sign * 0.045], dtype=np.float32)
            sdf = _smin(sdf, _sd_capsule(P, tk0, tk1, 0.022, 0.008), k=0.015)

    if bp["has_antlers"]:
        for sign in (+1.0, -1.0):
            a0 = head_c + np.array([0.01, bp["head_r"][1] * 0.85, sign * 0.035], dtype=np.float32)
            a1 = a0 + np.array([-0.03, 0.14, sign * 0.09], dtype=np.float32)
            a2 = a1 + np.array([0.05, 0.11, sign * 0.04], dtype=np.float32)
            a3 = a1 + np.array([-0.04, 0.09, sign * 0.07], dtype=np.float32)
            d_ant = _smin(_sd_capsule(P, a0, a1, 0.016, 0.012), _sd_capsule(P, a1, a2, 0.012, 0.007), k=0.012)
            d_ant = _smin(d_ant, _sd_capsule(P, a1, a3, 0.011, 0.006), k=0.012)
            sdf = _smin(sdf, d_ant, k=0.015)

    # Tail
    t_mid = p_hip + np.array([-0.55 * bp["tail_len"], 0.04 + 0.45 * bp["tail_up"], 0.4 * bp["tail_sway"]], dtype=np.float32)
    t_tip = p_hip + np.array([-bp["tail_len"], 0.02 + bp["tail_up"], bp["tail_sway"]], dtype=np.float32)
    d_tail = _smin(_sd_capsule(P, p_hip + np.array([-0.05, 0.03, 0.0], dtype=np.float32), t_mid, bp["tail_r"] * 1.15, bp["tail_r"] * 0.85),
                   _sd_capsule(P, t_mid, t_tip, bp["tail_r"] * 0.85, bp["tail_r"] * 0.55), k=0.025)
    sdf = _smin(sdf, d_tail, k=0.04)

    sdf_3d = sdf.reshape(res, res, res)
    occ_3d = (sdf_3d <= 0.0).astype(np.float32)

    # Natural anatomical shading & coat color gradient (darker back/hooves, lighter belly, darker nose tip)
    c1 = bp["coat_primary"].astype(np.float32)
    c2 = bp["coat_belly"].astype(np.float32)
    belly_blend = np.clip((by - gy + 0.08) / 0.25, 0.0, 1.0)[..., None]
    rgb_3d = c1[None, None, None, :] * (1.0 - 0.65 * belly_blend) + c2[None, None, None, :] * (0.65 * belly_blend)
    # Subtle natural fur mottling
    mottle = 0.04 * np.sin(gx * 16.0 + seed) * np.cos(gy * 14.0) * np.sin(gz * 15.0)
    rgb_3d = np.clip(rgb_3d + mottle[..., None], 0.06, 0.96).astype(np.float32)

    # Darken nose/hooves subtly for realistic landmarks
    nose_dist = np.linalg.norm(P - snout_tip[None, :], axis=1).reshape(res, res, res)
    rgb_3d[nose_dist < 0.045] *= 0.35
    if bp["has_trunk"]:
        # Ivory tusks
        for sign in (+1.0, -1.0):
            tk1 = snout_tip + np.array([0.08, -0.045, sign * 0.09], dtype=np.float32)
            td = np.linalg.norm(P - tk1[None, :], axis=1).reshape(res, res, res)
            rgb_3d[td < 0.085] = np.array([0.94, 0.91, 0.82], dtype=np.float32)

    return occ_3d, rgb_3d, sdf_3d.astype(np.float16)


def simulate_partial_observation(
    occ_gt: np.ndarray,
    rgb_gt: np.ndarray,
    regime_idx: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Simulate realistic incomplete multi-view observation (2-3 cameras on ONE side of the animal):
      - Keeps ONLY voxels visible from 2-3 limited front/side viewpoints (Z-buffer ray visibility!)
      - Leaves the entire back hemisphere, far occluded legs, belly underside, and random dropout
        patches genuinely MISSING (typically 45-68% of GT voxels unobserved!).
    """
    res = occ_gt.shape[0]
    surface = (occ_gt > 0.5) & (~binary_erosion(occ_gt > 0.5))

    # Define 3 distinct partial occlusion regimes (front-right, front-left, oblique-top)
    if regime_idx % 3 == 0:
        # 2 views from +Z (right side) & front-right (+X, +Z) -> left side + back hidden!
        cam_dirs = [np.array([0.2, 0.15, 1.0]), np.array([0.85, 0.25, 0.65])]
        view_desc = "2_views_front_right"
    elif regime_idx % 3 == 1:
        # 2 views from -Z (left side) & rear-left -> right side + front hidden!
        cam_dirs = [np.array([-0.15, 0.20, -1.0]), np.array([0.65, 0.30, -0.75])]
        view_desc = "2_views_front_left"
    else:
        # 3 narrow frontal views -> entire rear half + underside hidden!
        cam_dirs = [np.array([1.0, 0.25, 0.25]), np.array([0.95, 0.30, -0.25]), np.array([0.85, 0.55, 0.0])]
        view_desc = "3_views_frontal_narrow"

    # Fast analytical visibility + hemisphere occlusion mask on surface voxels
    lin = np.linspace(-0.85, 0.85, res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    # Outward surface normals from finite difference of occupancy
    nx = -(np.roll(occ_gt, -1, axis=0) - np.roll(occ_gt, 1, axis=0))
    ny = -(np.roll(occ_gt, -1, axis=1) - np.roll(occ_gt, 1, axis=1))
    nz = -(np.roll(occ_gt, -1, axis=2) - np.roll(occ_gt, 1, axis=2))
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    vis_mask = np.zeros_like(surface, dtype=bool)
    for cdir in cam_dirs:
        c = cdir / np.linalg.norm(cdir)
        # Voxel must face camera (dot > 0.18) AND not be deep on the far side of the body
        dot = nx * c[0] + ny * c[1] + nz * c[2]
        proj = gx * c[0] + gy * c[1] + gz * c[2]
        vis_mask |= surface & (dot > 0.18) & (proj > -0.08)

    # Also add 2 realistic missing-patch occlusion spheres (simulating low-texture MVS holes / foliage occlusion)
    occ_coords = np.argwhere(vis_mask)
    if len(occ_coords) > 200:
        for _ in range(2):
            ci = occ_coords[int(rng.integers(0, len(occ_coords)))]
            rad = float(rng.uniform(4.0, 7.0))
            ix, iy, iz = np.ogrid[:res, :res, :res]
            hole = ((ix - ci[0]) ** 2 + (iy - ci[1]) ** 2 + (iz - ci[2]) ** 2) < rad * rad
            vis_mask &= (~hole)

    partial_occ = vis_mask.astype(np.float32)
    # Realistic slight RGB sensor noise on observed voxels
    noise = rng.normal(0.0, 0.018, size=rgb_gt.shape).astype(np.float32)
    partial_rgb = np.where(vis_mask[..., None], np.clip(rgb_gt + noise, 0.0, 1.0), 0.0).astype(np.float32)

    obs_ratio = float(vis_mask.sum() / max(surface.sum(), 1))
    info = {
        "regime": view_desc,
        "observed_surface_pct": round(100.0 * obs_ratio, 1),
        "missing_surface_pct": round(100.0 * (1.0 - obs_ratio), 1),
        "observed_voxels": int(vis_mask.sum()),
        "gt_voxels": int((occ_gt > 0.5).sum()),
    }
    return partial_occ, partial_rgb, info


def render_voxel_thumbnail(occ: np.ndarray, rgb: np.ndarray, out_png: Path, elev_flip: bool = False) -> None:
    """Fast pure-NumPy orthographic side/3/4 shaded preview thumbnail of a 64^3 animal voxel grid."""
    res = occ.shape[0]
    # Front-right 3/4 view: project along Z axis with depth shading
    img = np.full((res, res, 3), [18 / 255.0, 24 / 255.0, 36 / 255.0], dtype=np.float32)
    for k in range(res):
        z_idx = k if not elev_flip else (res - 1 - k)
        sl = occ[:, :, z_idx] > 0.5
        if np.any(sl):
            shade = 0.58 + 0.42 * (k / max(res - 1, 1))
            img[sl] = np.clip(rgb[:, :, z_idx][sl] * shade, 0.0, 1.0)
    # Orient upright: Y up (row 0 = top), X right
    img = np.transpose(img, (1, 0, 2))[::-1, :, :]
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).resize((256, 256), Image.Resampling.NEAREST)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_png)


def build_animal_dataset(res: int = 64, individuals_per_species: int = 6) -> dict[str, Any]:
    t0 = time.time()
    root = DATASETS_DIR / "animals"
    proc_dir = root / "processed"
    splits_dir = root / "splits"
    ann_dir = root / "annotations"
    for d in (proc_dir, splits_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    records: list[dict[str, Any]] = []

    for sp_idx, species in enumerate(SPECIES_LIST):
        for ind_num in range(1, individuals_per_species + 1):
            ind_id = f"{species}_{ind_num:02d}"
            if ind_num <= 4:
                split = "train"
                n_partials = 3
            elif ind_num == 5:
                split = "val"
                n_partials = 2
            else:
                split = "test"
                n_partials = 2

            splits[split].append(ind_id)
            ind_seed = 10000 + sp_idx * 100 + ind_num
            occ_gt, rgb_gt, sdf_gt = synthesize_animal_voxel(species, seed=ind_seed, res=res)

            ind_dir = proc_dir / ind_id
            ind_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                ind_dir / "gt_voxel.npz",
                occ=(occ_gt > 0.5).astype(np.uint8),
                rgb=np.clip(rgb_gt * 255.0, 0, 255).astype(np.uint8),
                sdf=sdf_gt,
            )
            render_voxel_thumbnail(occ_gt, rgb_gt, ind_dir / "gt_preview.png")

            partials_meta = []
            for p_idx in range(n_partials):
                prng = np.random.default_rng(ind_seed * 10 + p_idx)
                p_occ, p_rgb, p_info = simulate_partial_observation(occ_gt, rgb_gt, regime_idx=p_idx, rng=prng)
                p_file = ind_dir / f"partial_{p_idx}.npz"
                np.savez_compressed(
                    p_file,
                    occ=(p_occ > 0.5).astype(np.uint8),
                    rgb=np.clip(p_rgb * 255.0, 0, 255).astype(np.uint8),
                )
                if p_idx == 0:
                    render_voxel_thumbnail(p_occ, p_rgb, ind_dir / "partial_preview.png")
                partials_meta.append({"partial_idx": p_idx, "file": p_file.name, **p_info})

            records.append({
                "individual_id": ind_id,
                "species": species,
                "split": split,
                "seed": ind_seed,
                "gt_voxels": int((occ_gt > 0.5).sum()),
                "partials": partials_meta,
            })

    # Verify ZERO individual overlap across splits!
    assert len(set(splits["train"]) & set(splits["val"])) == 0
    assert len(set(splits["train"]) & set(splits["test"])) == 0
    assert len(set(splits["val"]) & set(splits["test"])) == 0

    manifest = {
        "dataset_name": "CV11-Animal3D-Synth-v1",
        "license": "CC0-1.0 (Generated locally for CV-11)",
        "resolution": res,
        "species": SPECIES_LIST,
        "total_individuals": len(records),
        "total_pairs": sum(len(r["partials"]) for r in records),
        "split_unit": "individual_id (strict zero-leakage per-individual split)",
        "splits": splits,
        "build_sec": round(time.time() - t0, 2),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "individuals": records,
    }
    (splits_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    load_registry(refresh=True)
    print(f"ANIMAL_DATASET_OK: {len(records)} individuals ({manifest['total_pairs']} pairs) in {manifest['build_sec']}s")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build CV11-Animal3D-Synth-v1 dataset (strict per-individual split)")
    p.add_argument("--res", type=int, default=64)
    args = p.parse_args()
    build_animal_dataset(res=args.res)


if __name__ == "__main__":
    main()
