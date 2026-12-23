"""Render the demo scene with no window and save PNG files.

    python examples/03_render_to_png.py out/          # Linux server: xvfb-run -a python ...
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import demo_scene  # noqa: E402

import gpux  # noqa: E402
from gpux.render import Renderer  # noqa: E402


def save_png(path, rgba: np.ndarray) -> None:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
out.mkdir(parents=True, exist_ok=True)
dev = gpux.Device.headless()
print(dev.info)
renderer = Renderer(dev)
scene = demo_scene.build()
target = dev.texture((960, 540), "rgba8", usage=("render", "sampled"))

fps, t = 30, 0.0
for frame in range(fps * 3):
    t += 1 / fps
    demo_scene.animate(scene, t)
    renderer.render(scene, target, 1 / fps)
    if frame % fps == fps - 1:
        path = out / f"frame_{frame + 1:03d}.png"
        save_png(path, target.read(flip=True))
        print("saved", path)
