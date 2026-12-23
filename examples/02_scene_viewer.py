"""Draw the demo scene on the PC at full quality, and publish it so a
Roblox place (or anything else) can follow the same scene.

    python examples/02_scene_viewer.py            # window + server on :8765
    python examples/02_scene_viewer.py --no-serve

Mouse: drag with the left button to orbit, scroll to zoom. Esc quits.
Open http://127.0.0.1:8765/roblox.json to see what Roblox receives.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import demo_scene  # noqa: E402

import gpux  # noqa: E402
from gpux.render import Renderer  # noqa: E402
from gpux.scene import SceneServer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-serve", action="store_true")
ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept other machines")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--publish-hz", type=float, default=10.0)
args = ap.parse_args()

win = gpux.Window(1280, 720, "gpux: scene")
dev = gpux.Device(win)
renderer = Renderer(dev)
scene = demo_scene.build()
server = None if args.no_serve else SceneServer(args.host, args.port)
if server:
    print(f"scene: {server.url}/scene.json   roblox: {server.url}/roblox.json")

target = np.array(scene.camera.target)
offset = np.array(scene.camera.position) - target
yaw = np.arctan2(offset[1], offset[0])
pitch = np.arcsin(offset[2] / np.linalg.norm(offset))
dist = float(np.linalg.norm(offset))

t, since_publish = 0.0, 0.0
while not win.should_close:
    inp = win.poll()
    if inp.key("escape"):
        break
    if 0 in inp.buttons_down:
        yaw -= inp.mouse_delta[0] * 0.005
        pitch = float(np.clip(pitch + inp.mouse_delta[1] * 0.005, -1.4, 1.4))
    dist = float(np.clip(dist * (0.9 ** inp.scroll), 2.0, 80.0))
    scene.camera.position = tuple(target + dist * np.array(
        [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)]))

    t += inp.dt
    demo_scene.animate(scene, t)
    scene.frame += 1
    renderer.render(scene, win, inp.dt)
    win.present()

    since_publish += inp.dt
    if server and since_publish >= 1.0 / args.publish_hz:
        server.publish(scene.snapshot())
        since_publish = 0.0

if server:
    server.close()
