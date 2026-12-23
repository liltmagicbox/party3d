"""An engine-neutral scene: plain data, NumPy arrays, no GPU objects.

The same Scene is drawn by gpux's own GL renderer (full quality) and can be
sent to other engines (Roblox first) that draw it their own way. That is why
the scene says *what* is there, not *how* to draw it.

Entities are stored as a struct of arrays so 10 000+ of them stay cheap to
update from NumPy::

    scene = Scene()
    crate = scene.add("crate", shape="box", position=(0, 0, 0.5))
    scene.position[crate] += (0.0, 0.01, 0.0)       # plain NumPy

    scene.emitters.append(Emitter("fountain", position=(0, 0, 0)))

All positions, rotations and directions use the gpux world convention
(right-handed, +Z up, +Y forward, meters). Colours are linear RGB(A).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .. import math3d

F32 = np.float32

SHAPES = ("box", "sphere", "cylinder", "plane")
SHAPE_ID = {name: i for i, name in enumerate(SHAPES)}


@dataclass
class Camera:
    position: tuple = (6.0, -8.0, 4.0)
    target: tuple = (0.0, 0.0, 0.5)
    fov_y_deg: float = 50.0
    near: float = 0.05
    far: float = 500.0


@dataclass
class Sun:
    direction: tuple = (-0.4, 0.3, -1.0)  # the way the light travels
    color: tuple = (1.0, 0.96, 0.9)
    intensity: float = 3.0
    sky_color: tuple = (0.35, 0.45, 0.6)  # ambient from above
    ground_color: tuple = (0.15, 0.13, 0.12)  # ambient from below


@dataclass
class Emitter:
    """A particle source, described so any engine can make *something* of it.

    The plain fields (rate, lifetime, speed, ...) are the portable description.
    ``gpu_particles`` and ``gpu_effect`` are extras that only gpux's own GPU
    particle system uses; other engines ignore them and approximate.
    """

    name: str
    position: tuple = (0.0, 0.0, 0.0)
    direction: tuple = (0.0, 0.0, 1.0)
    spread_deg: float = 15.0
    rate: float = 50.0  # particles per second (portable)
    lifetime: tuple = (1.5, 2.5)  # seconds, (min, max)
    speed: tuple = (3.0, 5.0)  # m/s
    size: tuple = (0.08, 0.02)  # m, (start, end)
    color_start: tuple = (1.0, 0.8, 0.3, 1.0)
    color_end: tuple = (1.0, 0.2, 0.05, 0.0)
    gravity: tuple = (0.0, 0.0, -9.81)
    glow: bool = True  # additive / light-emitting look
    # gpux-only extras
    gpu_particles: int | None = None  # how many particles the PC renderer keeps alive
    gpu_effect: str | None = None  # name of a special GLSL effect, e.g. "swirl"

    @property
    def capacity(self) -> int:
        if self.gpu_particles:
            return int(self.gpu_particles)
        return max(1, int(np.ceil(self.rate * self.lifetime[1])))


class Scene:
    def __init__(self, capacity: int = 64):
        self.count = 0
        self.names: list[str] = []
        self._alloc(capacity)
        self.emitters: list[Emitter] = []
        self.camera = Camera()
        self.sun = Sun()
        self.time = 0.0
        self.frame = 0

    def _alloc(self, cap: int) -> None:
        old = getattr(self, "_position", None)
        new = {
            "_position": np.zeros((cap, 3), F32),
            "_rotation": np.tile(np.array([0, 0, 0, 1], F32), (cap, 1)),
            "_scale": np.ones((cap, 3), F32),
            "_color": np.ones((cap, 4), F32),
            # emissive, metallic, roughness, unused
            "_material": np.tile(np.array([0.0, 0.0, 0.6, 0.0], F32), (cap, 1)),
            "_shape": np.zeros(cap, np.int32),
            "_alive": np.zeros(cap, bool),
        }
        if old is not None:
            for k, arr in new.items():
                arr[: self.count] = getattr(self, k)[: self.count]
        for k, arr in new.items():
            setattr(self, k, arr)
        self.capacity = cap

    def add(self, name: str, shape: str = "box", position=(0, 0, 0), rotation=(0, 0, 0, 1),
            scale=(1, 1, 1), color=(0.8, 0.8, 0.8, 1.0), emissive: float = 0.0,
            metallic: float = 0.0, roughness: float = 0.6) -> int:
        """Add one entity, return its id (an index into the arrays)."""
        if shape not in SHAPE_ID:
            raise ValueError(f"unknown shape {shape!r}; choose from {SHAPES}")
        if self.count == self.capacity:
            self._alloc(self.capacity * 2)
        i = self.count
        self.count += 1
        self.names.append(name)
        self._position[i] = position
        self._rotation[i] = math3d.normalize(rotation)
        self._scale[i] = scale
        c = tuple(color) + (1.0,) * (4 - len(color))
        self._color[i] = c
        self._material[i] = (emissive, metallic, roughness, 0.0)
        self._shape[i] = SHAPE_ID[shape]
        self._alive[i] = True
        return i

    def remove(self, entity: int) -> None:
        self._alive[entity] = False

    # Views of the live part of each array. Edit them in place.
    position = property(lambda self: self._position[: self.count])
    rotation = property(lambda self: self._rotation[: self.count])
    scale = property(lambda self: self._scale[: self.count])
    color = property(lambda self: self._color[: self.count])
    material = property(lambda self: self._material[: self.count])
    shape = property(lambda self: self._shape[: self.count])
    alive = property(lambda self: self._alive[: self.count])

    def find(self, name: str) -> int:
        return self.names.index(name)

    # ------------------------------------------------------------ snapshot

    def snapshot(self) -> dict:
        """Everything another engine needs to show this scene, as plain
        JSON-ready data in the gpux convention."""
        live = np.nonzero(self.alive)[0]
        entities = []
        for i in live:
            e, m, r, _ = (float(x) for x in self._material[i])
            entities.append({
                "id": int(i),
                "name": self.names[i],
                "shape": SHAPES[self._shape[i]],
                "position": [round(float(x), 5) for x in self._position[i]],
                "rotation": [round(float(x), 6) for x in self._rotation[i]],
                "scale": [round(float(x), 5) for x in self._scale[i]],
                "color": [round(float(x), 4) for x in self._color[i]],
                "material": {"emissive": e, "metallic": m, "roughness": r},
            })
        return {
            "format": "gpux.scene",
            "version": 1,
            "frame": int(self.frame),
            "time": round(float(self.time), 4),
            "world": {"handedness": "right", "up": "+Z", "forward": "+Y", "length_unit": "m"},
            "camera": asdict(self.camera),
            "sun": asdict(self.sun),
            "entities": entities,
            "emitters": [asdict(em) for em in self.emitters],
        }
