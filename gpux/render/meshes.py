"""Unit meshes for the scene shapes, made with NumPy.

Each returns ``(vertices, indices)``: vertices are float32 ``(N, 6)`` rows of
position xyz + normal xyz, indices uint32 triangles wound counter-clockwise
seen from outside (so back-face culling keeps the outside).

Sizes match the scene's meaning of scale = 1:
box 1 x 1 x 1, sphere diameter 1, cylinder diameter 1 and height 1 along +Z,
plane 1 x 1 in XY facing +Z. All are centred on the origin.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def box():
    verts, idx = [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = np.zeros(3, F32)
            n[axis] = sign
            u = np.zeros(3, F32)
            u[(axis + 1) % 3] = 1.0
            v = np.cross(n, u)  # u, v, n is right-handed, so u x v = n points out
            base = len(verts)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = 0.5 * n + 0.5 * a * u + 0.5 * b * v
                verts.append(np.concatenate([p, n]))
            idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(verts, F32), np.array(idx, np.uint32)


def sphere(segments: int = 32, rings: int = 16):
    verts, idx = [], []
    for r in range(rings + 1):
        theta = np.pi * r / rings  # 0 at +Z
        for s in range(segments + 1):
            phi = 2 * np.pi * s / segments
            n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], F32)
            verts.append(np.concatenate([0.5 * n, n]))
    row = segments + 1
    for r in range(rings):
        for s in range(segments):
            a, b = r * row + s, (r + 1) * row + s
            idx += [a, b, b + 1, a, b + 1, a + 1]
    return np.array(verts, F32), np.array(idx, np.uint32)


def cylinder(segments: int = 32):
    verts, idx = [], []
    ang = 2 * np.pi * np.arange(segments + 1) / segments
    ring = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1).astype(F32)
    # side
    for k in range(segments + 1):
        n = ring[k]
        verts.append(np.concatenate([0.5 * n + [0, 0, -0.5], n]))
        verts.append(np.concatenate([0.5 * n + [0, 0, 0.5], n]))
    for k in range(segments):
        a = 2 * k
        idx += [a, a + 2, a + 3, a, a + 3, a + 1]
    # caps
    for z, nz in ((0.5, 1.0), (-0.5, -1.0)):
        n = np.array([0, 0, nz], F32)
        centre = len(verts)
        verts.append(np.concatenate([[0, 0, z], n]))
        for k in range(segments + 1):
            verts.append(np.concatenate([0.5 * ring[k] + [0, 0, z], n]))
        for k in range(segments):
            a, b = centre + 1 + k, centre + 2 + k
            idx += [centre, a, b] if nz > 0 else [centre, b, a]
    return np.array(verts, F32), np.array(idx, np.uint32)


def plane():
    n = [0, 0, 1]
    verts = [[-0.5, -0.5, 0, *n], [0.5, -0.5, 0, *n], [0.5, 0.5, 0, *n], [-0.5, 0.5, 0, *n]]
    return np.array(verts, F32), np.array([0, 1, 2, 0, 2, 3], np.uint32)


BUILDERS = {"box": box, "sphere": sphere, "cylinder": cylinder, "plane": plane}
