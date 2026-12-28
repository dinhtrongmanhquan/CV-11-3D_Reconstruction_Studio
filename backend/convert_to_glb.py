"""
Convert MVSNet/CasMVSNet fused point cloud (.ply) OR mesh (.ply/.obj) into a
lightweight, mobile-safe .glb suitable for <model-viewer>.

Fixes a critical gap in raw trimesh pipelines: MVSNet/CasMVSNet outputs a
point cloud (0 faces), which must first be reconstructed into a triangle mesh
(Open3D Screened Poisson + density trim) before quadric decimation & GLB export.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import trimesh


def _point_cloud_to_mesh_o3d(
    src: Path, poisson_depth: int = 8, trim_quantile: float = 0.05
) -> "open3d.geometry.TriangleMesh":
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(src))
    if pcd.is_empty() or len(pcd.points) < 50:
        raise RuntimeError(f"Point cloud rỗng hoặc quá ít điểm ({len(pcd.points)} điểm)")

    # 1. Remove NaN / Inf & statistical outliers
    pcd = pcd.remove_non_finite_points()
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(pcd.points) < 50:
        raise RuntimeError("Point cloud còn quá ít điểm sau khi lọc nhiễu")

    # 2. Estimate & consistently orient normals if missing
    if not pcd.has_normals():
        bbox = pcd.get_axis_aligned_bounding_box()
        diag = float(np.linalg.norm(bbox.get_extent()))
        radius = max(diag * 0.03, 1e-4)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
        )
        try:
            pcd.orient_normals_consistent_tangent_plane(k=15)
        except Exception:
            pcd.orient_normals_towards_camera_location(pcd.get_center())

    # 3. Screened Poisson surface reconstruction
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth, scale=1.1, linear_fit=False
    )
    densities = np.asarray(densities)
    if len(densities) > 0 and trim_quantile > 0:
        vertices_to_remove = densities < np.quantile(densities, trim_quantile)
        mesh.remove_vertices_by_mask(vertices_to_remove)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    if len(mesh.triangles) == 0:
        raise RuntimeError("Poisson reconstruction không tạo được mặt tam giác hợp lệ")
    return mesh


def _decimate_o3d(
    o3d_mesh: "open3d.geometry.TriangleMesh", target_faces: int
) -> trimesh.Trimesh:
    if len(o3d_mesh.triangles) > target_faces:
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_faces
        )
    o3d_mesh.compute_vertex_normals()

    verts = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)
    vertex_colors = None
    if o3d_mesh.has_vertex_colors():
        cols = np.clip(np.asarray(o3d_mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        alpha = np.full((cols.shape[0], 1), 255, dtype=np.uint8)
        vertex_colors = np.hstack([cols, alpha])

    return trimesh.Trimesh(
        vertices=verts, faces=faces, vertex_colors=vertex_colors, process=False
    )


def _load_or_reconstruct(src: Path, target_faces: int, poisson_depth: int) -> trimesh.Trimesh:
    loaded = trimesh.load(str(src), force=None)

    if isinstance(loaded, trimesh.Scene):
        geoms = [
            g
            for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        if geoms:
            mesh = trimesh.util.concatenate(geoms)
        else:
            mesh = None
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        mesh = loaded
    else:
        mesh = None

    # Point cloud path (typical MVSNet / CasMVSNet fused.ply has 0 faces)
    if mesh is None:
        o3d_mesh = _point_cloud_to_mesh_o3d(src, poisson_depth=poisson_depth)
        return _decimate_o3d(o3d_mesh, target_faces=target_faces)

    # Mesh already has faces -> clean & decimate
    mesh.remove_infinite_values()
    mesh.update_faces(mesh.nondegenerate_faces())
    if len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            import open3d as o3d

            o3d_mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(mesh.vertices),
                o3d.utility.Vector3iVector(mesh.faces),
            )
            if mesh.visual.kind == "vertex" and mesh.visual.vertex_colors is not None:
                rgb = mesh.visual.vertex_colors[:, :3].astype(np.float64) / 255.0
                o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(rgb)
            mesh = _decimate_o3d(o3d_mesh, target_faces=target_faces)

    return mesh


def convert_to_glb(
    src: Path,
    dst: Path,
    target_faces: int = 70000,
    poisson_depth: int = 8,
    rotate_x_deg: float = 0.0,
) -> dict:
    mesh = _load_or_reconstruct(src, target_faces=target_faces, poisson_depth=poisson_depth)

    mesh.remove_infinite_values()
    mesh.update_faces(mesh.nondegenerate_faces())
    if len(mesh.faces) == 0:
        raise RuntimeError("Mesh rỗng sau khi làm sạch")

    # Optional axis alignment (e.g. -90 or 180 deg around X for COLMAP/DTU -> glTF Y-up)
    if abs(rotate_x_deg) > 1e-3:
        rot = trimesh.transformations.rotation_matrix(
            math.radians(rotate_x_deg), [1.0, 0.0, 0.0]
        )
        mesh.apply_transform(rot)

    # Center at (0, 0, 0) and normalize diagonal to 2.0 for <model-viewer>
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    diag = max(float(np.linalg.norm(bounds[1] - bounds[0])), 1e-6)
    mesh.apply_translation(-center)
    mesh.apply_scale(2.0 / diag)

    dst.parent.mkdir(parents=True, exist_ok=True)
    # Export double-sided matte PBR GLB with smooth vertex normals so <model-viewer> never drops faces
    glb_bytes = mesh.export(file_type="glb", include_normals=True)
    try:
        from backend.mesh_reconstruct import _patch_glb_double_sided_matte
        glb_bytes = _patch_glb_double_sided_matte(glb_bytes)
    except Exception:
        pass
    dst.write_bytes(glb_bytes)

    size_mb = dst.stat().st_size / (1024 * 1024)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "size_mb": round(size_mb, 2),
        "output": str(dst),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert .ply point cloud or mesh to mobile-ready .glb")
    parser.add_argument("src", type=Path, help="Input .ply/.obj file")
    parser.add_argument("dst", type=Path, help="Output .glb file")
    parser.add_argument("--max-faces", type=int, default=70000, help="Target max triangle count")
    parser.add_argument("--poisson-depth", type=int, default=8, help="Open3D Poisson octree depth (7-9)")
    parser.add_argument("--rotate-x", type=float, default=180.0, help="Rotate around X (deg) for OpenCV/COLMAP Y-down -> glTF Y-up")
    args = parser.parse_args()

    info = convert_to_glb(
        src=args.src,
        dst=args.dst,
        target_faces=args.max_faces,
        poisson_depth=args.poisson_depth,
        rotate_x_deg=args.rotate_x,
    )
    print(f"GLB OK: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
