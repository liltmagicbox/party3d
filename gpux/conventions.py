"""The one coordinate convention of gpux, and conversions out of it.

gpux world space:  right-handed, +Z up, +Y forward, +X right, meters.

Every engine-neutral piece of data (Scene, snapshots, NumPy state) uses
this convention. Conversions happen only at the edge, inside an adapter
for one target engine. This module holds those edge conversions so they
are written once and tested.

Roblox world space: right-handed, +Y up, -Z forward ("LookVector"),
+X right, studs.

The basis change gpux -> Roblox is a proper rotation (det = +1), so
handedness is kept and quaternions convert by rotating their vector part:

    roblox (x, y, z) = (gx, gz, -gy)
"""

from __future__ import annotations

import numpy as np

F32 = np.float32

WORLD = {
    "handedness": "right",
    "up": "+Z",
    "forward": "+Y",
    "right": "+X",
    "length_unit": "m",
}

# Rows give Roblox axes in terms of gpux axes.
GPUX_TO_ROBLOX = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0],
], dtype=F32)

# Roblox studs have no official metric size. 0.28 m per stud is the value
# Roblox uses when it talks about real-world scale; change it per project.
DEFAULT_METERS_PER_STUD = 0.28


def to_roblox_vector(v) -> np.ndarray:
    """Direction or offset (no unit change)."""
    return np.asarray(v, dtype=F32) @ GPUX_TO_ROBLOX.T


def to_roblox_position(p, meters_per_stud: float = DEFAULT_METERS_PER_STUD) -> np.ndarray:
    return to_roblox_vector(p) / F32(meters_per_stud)


def to_roblox_quat(q) -> np.ndarray:
    """Quaternion (x, y, z, w) expressed in Roblox axes."""
    q = np.asarray(q, dtype=F32)
    out = np.empty_like(q)
    out[..., :3] = to_roblox_vector(q[..., :3])
    out[..., 3] = q[..., 3]
    return out


def to_roblox_size(scale, meters_per_stud: float = DEFAULT_METERS_PER_STUD) -> np.ndarray:
    """Object-local extents. Local axes are re-labelled, not flipped."""
    s = np.abs(to_roblox_vector(scale))
    return s / F32(meters_per_stud)


def linear_to_srgb(c) -> np.ndarray:
    """Scene colours are linear; Roblox Color3 expects sRGB values."""
    c = np.clip(np.asarray(c, dtype=F32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(F32)
