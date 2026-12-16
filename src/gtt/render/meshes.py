"""Subdivided procedural 3D meshes with outward CCW winding, right-handed UVs/TBN, and watertight displacement normals."""

from __future__ import annotations

import numpy as np

MESH_SHAPES: tuple[str, ...] = ("Sphere", "Cube", "Plane", "Cylinder")
MESH_SUBDIVISIONS: tuple[int, ...] = (1, 2, 3, 4)


def _tris_from_grid(grid: np.ndarray, reverse: bool = False) -> np.ndarray:
    """Convert a (R+1, C+1, 14) vertex attribute grid into (R*C*6, 14) triangles."""
    v00 = grid[:-1, :-1]
    v01 = grid[:-1, 1:]
    v11 = grid[1:, 1:]
    v10 = grid[1:, :-1]
    if reverse:
        tris = np.stack([v00, v11, v01, v00, v10, v11], axis=2)
    else:
        tris = np.stack([v00, v01, v11, v00, v11, v10], axis=2)
    return tris.reshape(-1, 14)


def _build_quad_grid(
    origin: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    normal: np.ndarray,
    tangent: np.ndarray,
    subdiv_x: int,
    subdiv_y: int,
    taper_edges: bool = False,
) -> np.ndarray:
    u = np.linspace(0.0, 1.0, subdiv_x + 1, dtype=np.float32)
    v = np.linspace(0.0, 1.0, subdiv_y + 1, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    pos = (
        origin[None, None, :]
        + (uu * 2.0 - 1.0)[..., None] * right[None, None, :]
        + (vv * 2.0 - 1.0)[..., None] * up[None, None, :]
    )
    grid = np.empty((subdiv_y + 1, subdiv_x + 1, 14), dtype=np.float32)
    grid[..., 0:3] = pos
    grid[..., 3:6] = normal
    grid[..., 6] = uu
    grid[..., 7] = vv
    grid[..., 8:11] = tangent
    if taper_edges:
        edge_dist = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
        w = np.clip(edge_dist / 0.06, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        grid[..., 11:14] = normal[None, None, :] * w[..., None]
    else:
        grid[..., 11:14] = normal
    return _tris_from_grid(grid, reverse=False)


def _build_cylinder_cap(segs: int, cap_rings: int, r: float, y: float, top: bool) -> np.ndarray:
    rf = np.linspace(0.0, 1.0, cap_rings + 1, dtype=np.float32)[:, None]
    u = np.linspace(0.0, 1.0, segs + 1, dtype=np.float32)[None, :]
    a = (u - np.float32(0.5)) * np.float32(2.0 * np.pi)
    ca, sa = np.cos(a), np.sin(a)

    grid = np.empty((cap_rings + 1, segs + 1, 14), dtype=np.float32)
    grid[..., 0] = rf * np.float32(r) * sa
    grid[..., 1] = np.float32(y)
    grid[..., 2] = rf * np.float32(r) * ca
    ny = 1.0 if top else -1.0
    grid[..., 3:6] = np.array([0.0, ny, 0.0], dtype=np.float32)
    grid[..., 6] = 0.5 + 0.5 * rf * sa
    grid[..., 7] = (0.5 - 0.5 * rf * ca) if top else (0.5 + 0.5 * rf * ca)
    grid[..., 8:11] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Taper rim displacement smoothly to 0 at rf = 1.0 so cylinder caps never split from walls
    w = np.clip((1.0 - rf) / 0.14, 0.0, 1.0)
    w = (w * w * (3.0 - 2.0 * w)).astype(np.float32)
    grid[..., 11] = 0.0
    grid[..., 12] = ny * w
    grid[..., 13] = 0.0

    parts = []
    c0 = grid[0:1, :-1]
    o0 = grid[1:2, :-1]
    o1 = grid[1:2, 1:]
    fan = np.stack([c0, o0, o1] if top else [c0, o1, o0], axis=2).reshape(-1, 14)
    parts.append(fan)
    if cap_rings > 1:
        parts.append(_tris_from_grid(grid[1:], reverse=top))
    return np.concatenate(parts, axis=0)


_SPHERE_RES: tuple[tuple[int, int], ...] = ((80, 128), (112, 192), (144, 256), (192, 320))
_CUBE_RES: tuple[int, ...] = (48, 64, 80, 96)
_PLANE_RES: tuple[int, ...] = (192, 256, 320, 384)
_CYLINDER_RES: tuple[tuple[int, int, int], ...] = ((96, 48, 12), (144, 72, 16), (192, 96, 20), (256, 128, 24))


def build_mesh(shape: str, subdivisions: int = 1) -> np.ndarray:
    """Build subdivided non-indexed triangle mesh (N, 14) float32: pos, normal, uv, tangent, disp_normal."""
    idx = max(MESH_SUBDIVISIONS[0], min(MESH_SUBDIVISIONS[-1], int(subdivisions))) - 1

    if shape == "Sphere":
        stacks, slices = _SPHERE_RES[idx]
        u = np.linspace(0.0, 1.0, slices + 1, dtype=np.float32)
        v = np.linspace(0.0, 1.0, stacks + 1, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        theta = vv * np.float32(np.pi)
        phi = (uu - np.float32(0.5)) * np.float32(2.0 * np.pi)
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi), np.cos(phi)

        grid = np.empty((stacks + 1, slices + 1, 14), dtype=np.float32)
        grid[..., 0] = st * sp
        grid[..., 1] = ct
        grid[..., 2] = st * cp
        grid[..., 3:6] = grid[..., 0:3]
        grid[..., 6] = uu
        grid[..., 7] = 1.0 - vv
        grid[..., 8] = cp
        grid[..., 9] = 0.0
        grid[..., 10] = -sp
        grid[..., 11:14] = grid[..., 3:6]
        return np.ascontiguousarray(_tris_from_grid(grid, reverse=True))

    if shape == "Cube":
        s = 0.85
        n_side = _CUBE_RES[idx]
        faces = [
            ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
            ([0, 0, -1], [-1, 0, 0], [0, 1, 0]),
            ([1, 0, 0], [0, 0, -1], [0, 1, 0]),
            ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
            ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
            ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
        ]
        parts = []
        for n_raw, t_raw, u_raw in faces:
            n = np.array(n_raw, dtype=np.float32)
            t = np.array(t_raw, dtype=np.float32)
            up = np.array(u_raw, dtype=np.float32)
            parts.append(_build_quad_grid(n * s, t * s, up * s, n, t, n_side, n_side, taper_edges=True))
        return np.ascontiguousarray(np.concatenate(parts, axis=0))

    if shape == "Plane":
        s = 1.15
        n_side = _PLANE_RES[idx]
        n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        t = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.ascontiguousarray(
            _build_quad_grid(np.zeros(3, dtype=np.float32), t * s, up * s, n, t, n_side, n_side, taper_edges=False)
        )

    if shape == "Cylinder":
        segs, rings, cap_rings = _CYLINDER_RES[idx]
        r, hh = 0.8, 0.95
        u = np.linspace(0.0, 1.0, segs + 1, dtype=np.float32)
        v = np.linspace(0.0, 1.0, rings + 1, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        a = (uu - np.float32(0.5)) * np.float32(2.0 * np.pi)
        ca, sa = np.cos(a), np.sin(a)

        wall = np.empty((rings + 1, segs + 1, 14), dtype=np.float32)
        wall[..., 0] = r * sa
        wall[..., 1] = -hh + vv * (2.0 * hh)
        wall[..., 2] = r * ca
        wall[..., 3] = sa
        wall[..., 4] = 0.0
        wall[..., 5] = ca
        wall[..., 6] = uu
        wall[..., 7] = vv
        wall[..., 8] = ca
        wall[..., 9] = 0.0
        wall[..., 10] = -sa
        rim_d = np.minimum(vv, 1.0 - vv)
        w = np.clip(rim_d / 0.08, 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w)).astype(np.float32)
        wall[..., 11] = sa * w
        wall[..., 12] = 0.0
        wall[..., 13] = ca * w

        parts = [
            _tris_from_grid(wall, reverse=False),
            _build_cylinder_cap(segs, cap_rings, r, hh, top=True),
            _build_cylinder_cap(segs, cap_rings, r, -hh, top=False),
        ]
        return np.ascontiguousarray(np.concatenate(parts, axis=0))

    raise ValueError(f"Unknown 3D mesh shape: {shape}")
