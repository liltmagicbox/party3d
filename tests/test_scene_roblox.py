import json
import urllib.request

import numpy as np
import pytest

from gpux import math3d
from gpux.adapters import roblox
from gpux.render import meshes
from gpux.scene import Emitter, Scene, SceneServer


def make_scene():
    s = Scene(capacity=2)
    s.add("ground", "plane", scale=(10, 10, 1), color=(0.3, 0.35, 0.3))
    s.add("crate", "box", position=(1, 2, 0.5), color=(0.8, 0.5, 0.2))
    s.add("pillar", "cylinder", position=(0, 0, 1), scale=(0.5, 0.5, 2))
    s.add("lamp", "sphere", position=(0, 0, 3), emissive=2.0)
    s.emitters.append(Emitter("fountain", gpu_particles=50000, gpu_effect="swirl", rate=500))
    return s


def test_scene_grows_and_snapshot_is_json():
    s = make_scene()
    assert s.count == 4 and s.capacity >= 4
    s.position[s.find("crate")] += (0, 0, 1)
    snap = json.loads(json.dumps(s.snapshot()))
    crate = next(e for e in snap["entities"] if e["name"] == "crate")
    assert crate["position"] == [1, 2, 1.5]
    s.remove(s.find("lamp"))
    assert len(s.snapshot()["entities"]) == 3


def test_roblox_positions_units_and_axes():
    out = roblox.to_roblox(make_scene().snapshot(), meters_per_stud=0.5)
    crate = next(p for p in out["parts"] if p["name"] == "crate")
    # gpux (1, 2, 0.5) m -> Roblox (x, z, -y) / 0.5
    assert crate["cframe"][:3] == [2.0, 1.0, -4.0]
    assert crate["size"] == [2.0, 2.0, 2.0]


def test_roblox_cylinder_stands_up():
    out = roblox.to_roblox(make_scene().snapshot(), meters_per_stud=1.0)
    pillar = next(p for p in out["parts"] if p["name"] == "pillar")
    R = np.array(pillar["cframe"][3:]).reshape(3, 3)
    # Roblox cylinders run along their local X; it must point up (+Y in Roblox).
    assert np.allclose(R[:, 0], [0, 1, 0], atol=1e-6)
    assert pillar["size"] == [2.0, 0.5, 0.5]


def test_roblox_rotation_keeps_world_meaning():
    s = Scene()
    q = math3d.quat_from_axis_angle([0, 0, 1], np.pi / 2)  # yaw 90 deg about up
    s.add("turned", "box", rotation=q, scale=(2, 1, 1))
    part = roblox.to_roblox(s.snapshot(), 1.0)["parts"][0]
    R = np.array(part["cframe"][3:]).reshape(3, 3)
    # local +X (the long side) turns to gpux +Y, which is Roblox -Z
    assert np.allclose(R @ [1, 0, 0], [0, 0, -1], atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_roblox_emitter_is_an_approximation():
    em = roblox.to_roblox(make_scene().snapshot(), 1.0)["emitters"][0]
    assert em["rate"] == roblox.MAX_ROBLOX_RATE and em["rate_was_capped"]
    assert em["approximated_from_gpu_effect"] == "swirl"
    R = np.array(em["cframe"][3:]).reshape(3, 3)
    assert np.allclose(R[:, 1], [0, 1, 0], atol=1e-6)  # emits upward (Top face)
    assert np.allclose(em["acceleration"], [0, -9.81, 0], atol=1e-4)


@pytest.mark.parametrize("name", list(meshes.BUILDERS))
def test_mesh_winding_faces_outward(name):
    v, idx = meshes.BUILDERS[name]()
    tris = idx.reshape(-1, 3)
    p = v[:, :3][tris]
    n = v[:, 3:][tris].mean(axis=1)
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(face, axis=1)
    keep = area > 1e-9  # degenerate triangles at the sphere poles
    assert np.all(np.einsum("ij,ij->i", face[keep], n[keep]) > 0)


def test_server_serves_both_views():
    srv = SceneServer(port=0)
    try:
        srv.publish(make_scene().snapshot())
        scene = json.load(urllib.request.urlopen(srv.url + "/scene.json"))
        rbx = json.load(urllib.request.urlopen(srv.url + "/roblox.json"))
        assert scene["format"] == "gpux.scene" and len(scene["entities"]) == 4
        assert rbx["format"] == "gpux.roblox" and len(rbx["parts"]) == 4
    finally:
        srv.close()
