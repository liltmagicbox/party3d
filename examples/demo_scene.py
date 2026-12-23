"""The demo scene used by the examples: a small yard with moving things and
two particle emitters. Pure data, no GPU calls."""

import numpy as np

from gpux import math3d
from gpux.scene import Camera, Emitter, Scene


def build() -> Scene:
    s = Scene()
    s.camera = Camera(position=(7.0, -9.0, 5.0), target=(0.0, 0.0, 1.0), fov_y_deg=50)
    s.add("ground", "plane", scale=(20, 20, 1), color=(0.32, 0.36, 0.3), roughness=0.9)
    s.add("pillar", "cylinder", position=(0, 0, 1.0), scale=(0.6, 0.6, 2.0),
          color=(0.75, 0.75, 0.78), metallic=1.0, roughness=0.3)
    s.add("lamp", "sphere", position=(0, 0, 2.4), scale=(0.5, 0.5, 0.5),
          color=(1.0, 0.7, 0.3), emissive=3.0)
    for k in range(8):
        a = 2 * np.pi * k / 8
        s.add(f"crate{k}", "box", position=(3.5 * np.cos(a), 3.5 * np.sin(a), 0.4),
              rotation=math3d.quat_from_axis_angle([0, 0, 1], a), scale=(0.8, 0.8, 0.8),
              color=(0.85, 0.45 + 0.05 * k, 0.2))
    s.add("ball", "sphere", position=(2, 0, 0.5), color=(0.2, 0.4, 0.9), roughness=0.2)
    s.emitters.append(Emitter(
        "fountain", position=(0, 0, 2.7), direction=(0, 0, 1), spread_deg=20,
        rate=120, lifetime=(1.5, 2.5), speed=(3.0, 4.5), size=(0.035, 0.01),
        color_start=(1.0, 0.65, 0.25, 0.15), color_end=(1.0, 0.2, 0.05, 0.0),
        gpu_particles=60000, gpu_effect="swirl"))
    s.emitters.append(Emitter(
        "smoke", position=(-4, 2, 0.2), direction=(0.1, 0, 1), spread_deg=12,
        rate=30, lifetime=(3, 5), speed=(0.6, 1.0), size=(0.15, 0.5),
        color_start=(0.45, 0.45, 0.5, 0.12), color_end=(0.6, 0.6, 0.65, 0.0),
        gravity=(0.15, 0, 0.2), glow=False, gpu_particles=4000))
    return s


def animate(s: Scene, t: float) -> None:
    """Move things with plain NumPy on the scene arrays."""
    crates = [s.find(f"crate{k}") for k in range(8)]
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.3 * t
    s.position[crates, 0] = 3.5 * np.cos(a)
    s.position[crates, 1] = 3.5 * np.sin(a)
    s.position[crates, 2] = 0.4 + 0.25 * np.abs(np.sin(2 * t + a))
    s.rotation[crates] = math3d.quat_from_axis_angle([0, 0, 1], a + t)
    ball = s.find("ball")
    s.position[ball] = (2 * np.cos(-t), 2 * np.sin(-t), 0.5 + abs(np.sin(3 * t)))
    s.time = t
