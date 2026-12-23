import numpy as np

from gpux.render import Renderer
from gpux.scene import Camera, Emitter, Scene


def test_renders_box_and_particles(dev):
    scene = Scene()
    scene.camera = Camera(position=(0, -6, 2), target=(0, 0, 1))
    scene.add("crate", "box", position=(0, 0, 1), color=(0.9, 0.1, 0.1))
    scene.emitters.append(Emitter("sparks", position=(2, 0, 0.5), gpu_particles=4096,
                                  color_start=(0.2, 1, 0.2, 1), color_end=(0.2, 1, 0.2, 1)))
    target = dev.texture((160, 120), "rgba8", usage=("render", "sampled"))
    r = Renderer(dev)
    for _ in range(30):
        scene.time += 1 / 30
        r.render(scene, target, 1 / 30)
    img = target.read(flip=True).astype(int)
    centre = img[60, 80]
    assert centre[0] > 120 and centre[1] < 80, f"box should be red in the middle, got {centre}"

    parts = r._particles["sparks"].particles.read().reshape(-1, 8)
    born = parts[:, 3] >= 0
    assert born.sum() > 100, "particles should be alive after one second"
    assert np.abs(parts[born, :3] - (2, 0, 0.5)).max() > 0.5, "particles should have moved"
    greenish = (img[:, :, 1] > img[:, :, 0] + 20).sum()
    assert greenish > 20, "particle points should be visible"
