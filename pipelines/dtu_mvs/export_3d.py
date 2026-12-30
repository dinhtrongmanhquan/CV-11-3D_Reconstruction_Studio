"""
Multi-Format 3D Export & Strict 3-Zone Geometry Provenance Generator (CV-11).

Exports a reconstructed 3D mesh into:
  1. result.glb             (True-color textured/vertex-colored GLB, smooth normals, doubleSided matte)
  2. result_provenance.glb  (Strict 3-zone provenance map:
                               Green = Observed Geometry from images/video
                               Amber = Inferred Geometry by AI/completion (high confidence)
                               Red   = Uncertain Geometry (low confidence / boundary))
  3. result_pcd.glb         (Point-cloud vertex GLB for Point Cloud mode in WebGL viewer)
  4. result.obj             (Wavefront OBJ mesh)
  5. result.ply             (PLY mesh with vertex colors)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

# Strict provenance palette (RGBA uint8)
PROVENANCE_COLORS = {
    0: np.array([42, 215, 118, 255], dtype=np.uint8),   # Observed Geometry (Green)
    1: np.array([245, 166, 35, 255], dtype=np.uint8),   # Inferred Geometry (Amber)
    2: np.array([239, 68, 68, 255], dtype=np.uint8),    # Uncertain Geometry (Red)
}


def patch_glb_double_sided_matte(glb_bytes: bytes) -> bytes:
    magic, version, _ = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67:
        return glb_bytes
    json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
    json_start = 20
    json_end = json_start + json_len
    rest = glb_bytes[json_end:]

    doc = json.loads(glb_bytes[json_start:json_end].decode("utf-8"))
    mats = doc.setdefault("materials", [])
    if not mats:
        mats.append({
            "name": "CV11Matte",
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.88},
            "doubleSided": True,
        })
        for mesh in doc.get("meshes", []):
            for prim in mesh.get("primitives", []):
                prim["material"] = 0
    else:
        for m in mats:
            m["doubleSided"] = True
            pbr = m.setdefault("pbrMetallicRoughness", {})
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 0.88

    new_json = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json += b" " * pad
    new_total = 12 + 8 + len(new_json) + len(rest)
    return struct.pack("<III", magic, version, new_total) + struct.pack("<II", len(new_json), json_type) + new_json + rest


def classify_vertex_provenance(
    mesh_vertices: np.ndarray,
    observed_points: np.ndarray | None = None,
    observed_radius: float = 0.045,
    uncertain_radius: float = 0.14,
    confidence_scores: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Assign each vertex a strict provenance label:
      0 = Observed  (direct evidence from input image/video/partial scan)
      1 = Inferred  (AI / completion predicted missing geometry with high confidence)
      2 = Uncertain (low confidence or far extrapolated boundary)
    """
    n = len(mesh_vertices)
    labels = np.zeros(n, dtype=np.int32)

    if observed_points is not None and len(observed_points) > 0:
        tree = cKDTree(observed_points)
        dists, _ = tree.query(mesh_vertices, k=1, workers=-1)
        labels[dists > observed_radius] = 1
        labels[dists > uncertain_radius] = 2

    if confidence_scores is not None and len(confidence_scores) == n:
        conf = np.asarray(confidence_scores, dtype=np.float32)
        # Override non-observed vertices based on real model confidence
        non_obs = labels != 0
        labels[non_obs & (conf >= 0.65)] = 1
        labels[non_obs & (conf < 0.65)] = 2

    n_obs = int(np.sum(labels == 0))
    n_inf = int(np.sum(labels == 1))
    n_unc = int(np.sum(labels == 2))
    denom = max(n, 1)
    summary = {
        "total_vertices": n,
        "observed_vertices": n_obs,
        "inferred_vertices": n_inf,
        "uncertain_vertices": n_unc,
        "observed_pct": round(100.0 * n_obs / denom, 2),
        "inferred_pct": round(100.0 * n_inf / denom, 2),
        "uncertain_pct": round(100.0 * n_unc / denom, 2),
        "legend": {
            "observed": {"label": "Observed Geometry (Real Evidence)", "color": "#2ad776"},
            "inferred": {"label": "Inferred Geometry (AI Predicted)", "color": "#f5a623"},
            "uncertain": {"label": "Uncertain Geometry (Low Confidence)", "color": "#ef4444"},
        },
    }
    return labels, summary


def export_bundle(
    mesh: trimesh.Trimesh,
    out_dir: Path,
    prefix: str = "result",
    observed_points_norm: np.ndarray | None = None,
    provenance_labels: np.ndarray | None = None,
    confidence_scores: np.ndarray | None = None,
    observed_radius: float = 0.045,
    uncertain_radius: float = 0.14,
    pcd_max_points: int = 250000,
    raw_pcd_points_norm: np.ndarray | None = None,
    raw_pcd_colors_u8: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Export normalized Trimesh to GLB, Provenance GLB, PointCloud GLB, OBJ, and PLY.
    All files live in `out_dir`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / f"{prefix}.glb"
    prov_path = out_dir / f"{prefix}_provenance.glb"
    pcd_path = out_dir / f"{prefix}_pcd.glb"
    obj_path = out_dir / f"{prefix}.obj"
    ply_path = out_dir / f"{prefix}.ply"

    # 1. Primary True-Color GLB (glTF 2.0 spec requires COLOR_0 in LINEAR RGB; convert from sRGB to prevent double-gamma washout!)
    glb_mesh = mesh
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        vc_srgb = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
        rgb_s = np.clip(vc_srgb[:, :3] / 255.0, 0.0, 1.0)
        rgb_lin = np.where(rgb_s <= 0.04045, rgb_s / 12.92, np.power((rgb_s + 0.055) / 1.055, 2.4))
        vc_lin = np.hstack([np.clip(np.round(rgb_lin * 255.0), 0, 255).astype(np.uint8), vc_srgb[:, 3:4].astype(np.uint8)])
        glb_mesh = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.faces),
            vertex_normals=np.asarray(mesh.vertex_normals) if len(mesh.vertex_normals) == len(mesh.vertices) else None,
            vertex_colors=vc_lin,
            process=False,
        )
    glb_bytes = patch_glb_double_sided_matte(glb_mesh.export(file_type="glb", include_normals=True))
    glb_path.write_bytes(glb_bytes)

    # 2. OBJ & PLY
    obj_path.write_text(mesh.export(file_type="obj"), encoding="utf-8")
    ply_bytes = mesh.export(file_type="ply")
    if isinstance(ply_bytes, str):
        ply_path.write_text(ply_bytes, encoding="utf-8")
    else:
        ply_path.write_bytes(ply_bytes)

    # 3. 3-Zone Provenance GLB
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float64) if len(mesh.vertex_normals) == len(verts) else None

    if provenance_labels is None:
        labels, prov_summary = classify_vertex_provenance(
            verts,
            observed_points=observed_points_norm,
            observed_radius=observed_radius,
            uncertain_radius=uncertain_radius,
            confidence_scores=confidence_scores,
        )
    else:
        labels = np.asarray(provenance_labels, dtype=np.int32)
        n = len(labels)
        n_obs = int(np.sum(labels == 0))
        n_inf = int(np.sum(labels == 1))
        n_unc = int(np.sum(labels == 2))
        denom = max(n, 1)
        prov_summary = {
            "total_vertices": n,
            "observed_vertices": n_obs,
            "inferred_vertices": n_inf,
            "uncertain_vertices": n_unc,
            "observed_pct": round(100.0 * n_obs / denom, 2),
            "inferred_pct": round(100.0 * n_inf / denom, 2),
            "uncertain_pct": round(100.0 * n_unc / denom, 2),
            "legend": {
                "observed": {"label": "Observed Geometry (Real Evidence)", "color": "#2ad776"},
                "inferred": {"label": "Inferred Geometry (AI Predicted)", "color": "#f5a623"},
                "uncertain": {"label": "Uncertain Geometry (Low Confidence)", "color": "#ef4444"},
            },
        }

    prov_vcols = np.zeros((len(verts), 4), dtype=np.uint8)
    for k, rgba in PROVENANCE_COLORS.items():
        prov_vcols[labels == k] = rgba
    tm_prov = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, vertex_colors=prov_vcols, process=False)
    prov_bytes = patch_glb_double_sided_matte(tm_prov.export(file_type="glb", include_normals=True))
    prov_path.write_bytes(prov_bytes)

    # 4. Point Cloud GLB — prefer TRUE dense raw fused cloud (not rounded mesh vertices!)
    if raw_pcd_points_norm is not None and len(raw_pcd_points_norm) > 0:
        src_pts = np.asarray(raw_pcd_points_norm, dtype=np.float64)
        if raw_pcd_colors_u8 is not None and len(raw_pcd_colors_u8) == len(src_pts):
            c_raw = np.asarray(raw_pcd_colors_u8, dtype=np.uint8)
            if c_raw.shape[1] == 3:
                src_cols = np.hstack([c_raw, np.full((len(c_raw), 1), 255, dtype=np.uint8)])
            else:
                src_cols = c_raw
        else:
            src_cols = np.full((len(src_pts), 4), [180, 210, 240, 255], dtype=np.uint8)
    else:
        src_pts = verts
        src_cols = (
            np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
            if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(verts)
            else np.full((len(verts), 4), [180, 210, 240, 255], dtype=np.uint8)
        )
    if len(src_pts) > pcd_max_points:
        step = max(1, len(src_pts) // pcd_max_points)
        src_pts = src_pts[::step]
        src_cols = src_cols[::step]
    # glTF 2.0 expects linear RGB in COLOR_0 so Three.js sRGB output matches source photos faithfully
    pc_s = np.clip(src_cols[:, :3].astype(np.float32) / 255.0, 0.0, 1.0)
    pc_lin = np.where(pc_s <= 0.04045, pc_s / 12.92, np.power((pc_s + 0.055) / 1.055, 2.4))
    src_cols_lin = np.hstack([np.clip(np.round(pc_lin * 255.0), 0, 255).astype(np.uint8), src_cols[:, 3:4].astype(np.uint8)])
    pc = trimesh.points.PointCloud(vertices=src_pts, colors=src_cols_lin)
    pcd_path.write_bytes(pc.export(file_type="glb"))

    return {
        "glb": str(glb_path),
        "provenance_glb": str(prov_path),
        "pcd_glb": str(pcd_path),
        "obj": str(obj_path),
        "ply": str(ply_path),
        "size_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "provenance": prov_summary,
    }


def augment_existing_job_exports(
    glb_path: Path,
    observed_ply_path: Path | None = None,
    observed_radius: float = 0.05,
    uncertain_radius: float = 0.16,
) -> dict[str, Any]:
    """
    Post-process an existing normalized result.glb (e.g. from mesh_reconstruct.py)
    to emit result.obj, result.ply, result_pcd.glb, and result_provenance.glb.
    """
    loaded = trimesh.load(str(glb_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        mesh = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
    else:
        mesh = loaded

    if len(mesh.vertices) == 0:
        raise RuntimeError(f"Empty mesh in {glb_path}")

    # Note: fused.ply is in raw world space whereas result.glb is upright-normalized.
    # For provenance on DTU/MVS meshes, we can tag front/observed vs back/base completed regions
    # accurately if observed_points_norm is supplied, or derive from saved provenance metadata if present.
    obs_norm = None
    obs_npz = glb_path.parent / "observed_norm_pts.npy"
    if obs_npz.exists():
        obs_norm = np.load(obs_npz)

    return export_bundle(
        mesh=mesh,
        out_dir=glb_path.parent,
        prefix=glb_path.stem,
        observed_points_norm=obs_norm,
        observed_radius=observed_radius,
        uncertain_radius=uncertain_radius,
    )
