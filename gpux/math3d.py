"""Small 3D math helpers, functions only (no Vec/Quat classes).

Conventions (see GPUX_API_DESIGN.md, "Coordinates"):
- World is right-handed, +Z up, +Y forward, +X right, meters.
- Vectors are column vectors: ``p_world = M @ p_local``.
- Quaternions are float32 arrays laid out ``(x, y, z, w)``.
- Every function accepts batches: the last axis holds the vector,
  so ``(N, 4)`` quaternions or ``(N, 3)`` points work the same as one.

Matrices stay in this "math" layout on the CPU. When a matrix goes to the
GPU it is packed column-major with :func:`pack_mat4`.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def vec(*xs) -> np.ndarray:
    return np.asarray(xs, dtype=F32)


def normalize(v, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=F32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return (v / np.maximum(n, eps)).astype(F32)


# ---------------------------------------------------------------- quaternions

def quat_identity(n: int | None = None) -> np.ndarray:
    q = np.array([0, 0, 0, 1], dtype=F32)
    return q if n is None else np.tile(q, (n, 1))


def quat_from_axis_angle(axis, angle) -> np.ndarray:
    """Rotation of ``angle`` radians about ``axis`` (right-hand rule)."""
    axis = normalize(axis)
    half = np.asarray(angle, dtype=F32)[..., None] * 0.5
    xyz = axis * np.sin(half)
    w = np.cos(half)
    return np.concatenate([xyz, w], axis=-1).astype(F32)


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product ``a * b``: rotate by ``b`` first, then by ``a``."""
    a = np.asarray(a, dtype=F32)
    b = np.asarray(b, dtype=F32)
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1).astype(F32)


def quat_conjugate(q) -> np.ndarray:
    q = np.asarray(q, dtype=F32).copy()
    q[..., :3] *= -1
    return q


def quat_rotate(q, v) -> np.ndarray:
    """Rotate vectors ``v`` by unit quaternions ``q`` (broadcasts)."""
    q = np.asarray(q, dtype=F32)
    v = np.asarray(v, dtype=F32)
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return (v + w * t + np.cross(u, t)).astype(F32)


def quat_to_mat3(q) -> np.ndarray:
    q = normalize(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    m = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3)).astype(F32)


# ------------------------------------------------------------------ matrices

def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=F32)


def mat4_trs(t, q, s) -> np.ndarray:
    """Translate * Rotate * Scale. Batched: t (N,3), q (N,4), s (N,3)."""
    t = np.asarray(t, dtype=F32)
    s = np.broadcast_to(np.asarray(s, dtype=F32), t.shape)
    r = quat_to_mat3(q)
    batch = t.shape[:-1]
    m = np.zeros(batch + (4, 4), dtype=F32)
    m[..., :3, :3] = r * s[..., None, :]
    m[..., :3, 3] = t
    m[..., 3, 3] = 1.0
    return m


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """World -> view matrix. The camera looks down its own -Z, +Y is up."""
    eye = np.asarray(eye, dtype=F32)
    f = normalize(np.asarray(target, dtype=F32) - eye)
    r = normalize(np.cross(f, np.asarray(up, dtype=F32)))
    u = np.cross(r, f)
    m = np.eye(4, dtype=F32)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fovy, aspect, near, far, depth_zero_to_one: bool = False) -> np.ndarray:
    """View -> clip matrix.

    OpenGL clips depth to [-1, 1]; Vulkan (and GL with glClipControl) to
    [0, 1]. The backend picks the flag, user code does not need to care.
    """
    f = 1.0 / np.tan(fovy * 0.5)
    m = np.zeros((4, 4), dtype=F32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[3, 2] = -1.0
    if depth_zero_to_one:
        m[2, 2] = far / (near - far)
        m[2, 3] = near * far / (near - far)
    else:
        m[2, 2] = (far + near) / (near - far)
        m[2, 3] = 2 * far * near / (near - far)
    return m


def pack_mat4(m) -> np.ndarray:
    """Math layout -> GPU (column-major) bytes order. Works on batches."""
    m = np.asarray(m, dtype=F32)
    return np.ascontiguousarray(np.swapaxes(m, -1, -2))
