"""Tests for subdivided 3D meshes and offscreen PbrGLViewport."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from gtt.core.models import LightingPreset, MapType, NormalFormat
from gtt.render.meshes import MESH_SHAPES, build_mesh
from gtt.render.pbr_widget import PbrGLViewport


def test_subdivided_meshes_valid_outward_ccw_winding() -> None:
    for shape in MESH_SHAPES:
        prev_verts = 0
        for level in (1, 2, 3):
            verts = build_mesh(shape, subdivisions=level)
            assert verts.ndim == 2 and verts.shape[1] == 14
            assert verts.shape[0] % 3 == 0
            assert verts.shape[0] > prev_verts
            prev_verts = verts.shape[0]
            assert np.all(np.isfinite(verts))

            normals = verts[:, 3:6]
            tangents = verts[:, 8:11]
            disp_normals = verts[:, 11:14]
            assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-4)
            assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0, atol=1e-4)
            assert np.all(np.isfinite(disp_normals))
            assert float(np.max(np.linalg.norm(disp_normals, axis=1))) > 0.99

            tris = verts[:, :3].reshape(-1, 3, 3)
            n_avg = normals.reshape(-1, 3, 3).mean(axis=1)
            face_cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            dots = np.sum(face_cross * n_avg, axis=1)
            assert np.all(dots >= -1e-5)
            assert float(dots.mean()) > 0.0

            # Verify right-handed TBN matches UV partial derivatives (+U ~ T, +V ~ cross(N, T))
            uvs = verts[:, 6:8].reshape(-1, 3, 2)
            t_tri = tangents.reshape(-1, 3, 3)
            n_tri = normals.reshape(-1, 3, 3)
            dp1 = tris[:, 1] - tris[:, 0]
            dp2 = tris[:, 2] - tris[:, 0]
            duv1 = uvs[:, 1] - uvs[:, 0]
            duv2 = uvs[:, 2] - uvs[:, 0]
            det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
            valid = (np.abs(det) > 1e-8) & (np.linalg.norm(face_cross, axis=1) > 1e-7)
            inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
            dpdu = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * inv_det[:, None]
            dpdv = (dp2 * duv1[:, 0:1] - dp1 * duv2[:, 0:1]) * inv_det[:, None]
            b_avg = np.cross(n_tri.mean(axis=1), t_tri.mean(axis=1))
            t_avg = t_tri.mean(axis=1)
            assert np.all(np.sum(t_avg[valid] * dpdu[valid], axis=1) > 0.0)
            assert np.all(np.sum(b_avg[valid] * dpdv[valid], axis=1) > 0.0)


def test_pbr_gl_viewport_offscreen_smoke() -> None:
    app = QApplication.instance() or QApplication([])
    vp = PbrGLViewport()
    vp.show()
    app.processEvents()

    maps = {
        MapType.ALBEDO: np.full((16, 16, 3), 0.7, dtype=np.float32),
        MapType.NORMAL: np.full((16, 16, 3), 0.5, dtype=np.float32),
        MapType.HEIGHT: np.full((16, 16, 3), 0.6, dtype=np.float32),
        MapType.OPACITY: np.full((16, 16, 3), 1.0, dtype=np.float32),
    }
    vp.update_material(maps, NormalFormat.DIRECTX)
    vp.set_shape("Cube")
    base_verts = vp.vertex_count
    vp.set_subdivision(2)
    assert vp.subdivision == 2
    assert vp.vertex_count > base_verts
    vp.set_uv_scale(2.0)
    vp.set_lighting_preset(LightingPreset.OUTDOOR_SUN)
    vp.set_displacement_scale(0.08)
    app.processEvents()
    vp.cleanup()
    vp.close()


def test_plane_default_density_captures_fine_grooves() -> None:
    # 34 vertical narrow dark grooves across normalized UV.x in [0, 1]
    verts = build_mesh("Plane", subdivisions=1)
    u_coords = np.unique(verts[:, 6])
    n_grooves = 34
    groove_centers = np.linspace(0.02, 0.98, n_grooves)
    u_grid = np.linspace(0.0, 1.0, 1024, dtype=np.float32)
    profile = np.full(1024, 0.85, dtype=np.float32)
    for gc in groove_centers:
        profile -= 0.75 * np.exp(-0.5 * ((u_grid - gc) / 0.0045) ** 2)
    profile = np.clip(profile, 0.0, 1.0)

    sampled = np.interp(u_coords, u_grid, profile)
    step_u = 1.0 / max(1, len(u_coords) - 1)
    hits = sum(1 for gc in groove_centers if float(np.min(sampled[np.abs(u_coords - gc) <= step_u])) < 0.45)
    assert hits >= int(0.90 * n_grooves)
