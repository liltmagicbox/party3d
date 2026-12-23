"""Turn a gpux scene snapshot into what a Roblox server Script needs.

All the maths happens here, in Python, where it is tested. The Luau script
in ``roblox/GpuxSceneClient.server.lua`` only copies numbers onto Parts.

What changes on the way to Roblox:
- axes: gpux (+Z up, +Y forward) -> Roblox (+Y up, -Z forward), see conventions.py
- units: meters -> studs (``meters_per_stud``)
- colours: linear -> sRGB, 0..1
- shapes: box -> Block, sphere -> Ball, cylinder -> Cylinder (Roblox cylinders
  lie along their own X axis, so they get an extra quarter turn), plane -> thin Block
- materials: emissive -> Neon, metallic -> Metal, otherwise SmoothPlastic
- particles: the portable Emitter fields become a Roblox ParticleEmitter.
  gpux-only extras (gpu_particles, gpu_effect) are dropped; the Roblox version
  is an approximation on purpose.
"""

from __future__ import annotations

import numpy as np

from .. import conventions as cv
from .. import math3d

F32 = np.float32

# Roblox ParticleEmitter.Rate is capped by the engine; keep well inside it.
MAX_ROBLOX_RATE = 200.0
MIN_PART_SIZE_STUDS = 0.05

_SHAPE = {"box": "Block", "sphere": "Ball", "cylinder": "Cylinder", "plane": "Block"}

# Quarter turn about local Z: part local X -> object local Y.
_CYL_FIX = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=F32)


def _rot_to_roblox(q) -> np.ndarray:
    C = cv.GPUX_TO_ROBLOX
    return C @ math3d.quat_to_mat3(q) @ C.T


def _cframe(pos_studs, R) -> list[float]:
    """The 12 numbers of CFrame.new(x, y, z, R00, R01, R02, R10, ..., R22)."""
    return [round(float(x), 5) for x in pos_studs] + [round(float(x), 6) for x in R.reshape(-1)]


def _color(c) -> list[float]:
    return [round(float(x), 4) for x in cv.linear_to_srgb(np.asarray(c, F32)[:3])]


def _material(m: dict) -> str:
    if m.get("emissive", 0.0) > 0.0:
        return "Neon"
    if m.get("metallic", 0.0) >= 0.5:
        return "Metal"
    return "SmoothPlastic"


def _basis_with_up(up) -> np.ndarray:
    """A rotation whose local +Y points along ``up`` (Roblox axes)."""
    y = math3d.normalize(up)
    helper = np.array([0, 0, 1], F32) if abs(y[2]) < 0.9 else np.array([1, 0, 0], F32)
    x = math3d.normalize(np.cross(y, helper))
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)  # columns are the local axes


def entity_to_part(e: dict, meters_per_stud: float) -> dict:
    pos = cv.to_roblox_position(e["position"], meters_per_stud)
    R = _rot_to_roblox(e["rotation"])
    size = cv.to_roblox_size(e["scale"], meters_per_stud)  # in Roblox-labelled object axes
    shape = e["shape"]
    if shape == "cylinder":
        R = R @ _CYL_FIX
        size = np.array([size[1], size[0], size[2]], F32)  # height first, along part X
    elif shape == "sphere":
        size = np.full(3, float(np.mean(size)), F32)  # Roblox balls are round
    elif shape == "plane":
        size[1] = max(size[1], 0.01 / meters_per_stud)  # give the plane some thickness
    size = np.maximum(size, MIN_PART_SIZE_STUDS)
    color = e["color"]
    return {
        "id": e["id"],
        "name": e["name"],
        "shape": _SHAPE[shape],
        "cframe": _cframe(pos, R),
        "size": [round(float(x), 5) for x in size],
        "color": _color(color),
        "transparency": round(1.0 - float(color[3]), 4),
        "material": _material(e.get("material", {})),
    }


def emitter_to_roblox(em: dict, meters_per_stud: float) -> dict:
    pos = cv.to_roblox_position(em["position"], meters_per_stud)
    up = cv.to_roblox_vector(em["direction"])
    s = 1.0 / meters_per_stud
    rate = float(em["rate"])
    return {
        "name": em["name"],
        "cframe": _cframe(pos, _basis_with_up(up)),  # emits along the part's +Y (Top face)
        "rate": round(min(rate, MAX_ROBLOX_RATE), 3),
        "rate_was_capped": rate > MAX_ROBLOX_RATE,
        "lifetime": [float(x) for x in em["lifetime"]],
        "speed": [round(float(x) * s, 4) for x in em["speed"]],
        "size": [round(float(x) * s, 4) for x in em["size"]],
        "color": [_color(em["color_start"]), _color(em["color_end"])],
        "transparency": [round(1.0 - float(em["color_start"][3]), 4), round(1.0 - float(em["color_end"][3]), 4)],
        "spread_deg": float(em["spread_deg"]),
        "acceleration": [round(float(x) * s, 4) for x in cv.to_roblox_vector(em["gravity"])],
        "light_emission": 1.0 if em.get("glow") else 0.0,
        "approximated_from_gpu_effect": em.get("gpu_effect"),
    }


def camera_to_roblox(cam: dict, meters_per_stud: float) -> dict:
    eye = cv.to_roblox_position(cam["position"], meters_per_stud)
    target = cv.to_roblox_position(cam["target"], meters_per_stud)
    return {"position": [float(x) for x in eye], "target": [float(x) for x in target],
            "fov_y_deg": float(cam["fov_y_deg"])}


def to_roblox(snapshot: dict, meters_per_stud: float = cv.DEFAULT_METERS_PER_STUD,
              max_parts: int = 2000) -> dict:
    """Snapshot (gpux convention) -> Roblox-ready JSON data."""
    if snapshot.get("format") != "gpux.scene":
        raise ValueError("not a gpux scene snapshot")
    entities = snapshot["entities"]
    parts = [entity_to_part(e, meters_per_stud) for e in entities[:max_parts]]
    sun_dir = cv.to_roblox_vector(snapshot["sun"]["direction"])
    return {
        "format": "gpux.roblox",
        "version": 1,
        "frame": snapshot["frame"],
        "time": snapshot["time"],
        "meters_per_stud": meters_per_stud,
        "parts": parts,
        "parts_truncated": len(entities) > max_parts,
        "emitters": [emitter_to_roblox(em, meters_per_stud) for em in snapshot["emitters"]],
        "camera": camera_to_roblox(snapshot["camera"], meters_per_stud),
        "sun_direction": [round(float(x), 5) for x in math3d.normalize(sun_dir)],
    }
