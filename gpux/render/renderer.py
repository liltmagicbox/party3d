"""A thin renderer that draws an engine-neutral Scene with the gpux API.

It is deliberately small and uses only the public gpux API, so it doubles
as an example of how to build on top of the GPU interface:

    renderer = Renderer(dev)
    while not win.should_close:
        inp = win.poll()
        ...                                  # move things in scene.position etc.
        renderer.update(scene, inp.dt)       # upload instances, step particles
        renderer.draw(scene, win)            # one render pass
        win.present()

Two data paths meet here (see GPUX_API_DESIGN.md, "Who owns the state"):
- entities: NumPy owns them; each frame their transforms are streamed to the GPU.
- particles: the GPU owns them; a compute shader updates them in place and
  the CPU never sees individual particles.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from .. import math3d
from ..gl import DepthState, Storage, Uniform, VertexBufferLayout
from ..scene.scene import SHAPES, Emitter, Scene
from . import meshes

F32 = np.float32
_SHADERS = Path(__file__).with_name("shaders")
EFFECTS = {None: 0, "swirl": 1}


def _src(*names: str) -> str:
    return "\n".join((_SHADERS / n).read_text() for n in names)


class _ParticleSystem:
    """GPU-owned particles for one Emitter."""

    def __init__(self, dev, emitter: Emitter, frame_ubo):
        self.emitter = emitter
        n = emitter.capacity
        self.count = n
        rng = np.random.default_rng(zlib.crc32(emitter.name.encode()))
        init = np.zeros((n, 8), F32)
        init[:, :3] = emitter.position
        # Stagger births over one lifetime so the emitter starts at a steady rate.
        init[:, 3] = -rng.random(n) * emitter.lifetime[1]
        self.particles = dev.buffer_from(init, "storage", label=f"particles:{emitter.name}")
        self.params = dev.buffer(7 * 16, "uniform", label=f"emitter:{emitter.name}")
        self.group = dev.bind_group({0: Uniform(frame_ubo), 1: Storage(self.particles), 2: Uniform(self.params)})

    def upload_params(self, dt: float, time: float) -> None:
        e = self.emitter
        if e.gpu_effect not in EFFECTS:
            raise ValueError(f"unknown gpu_effect {e.gpu_effect!r}; known: {list(EFFECTS)}")
        p = np.array([
            [*e.position, np.radians(e.spread_deg)],
            [*math3d.normalize(e.direction), dt],
            [e.speed[0], e.speed[1], e.lifetime[0], e.lifetime[1]],
            [*e.gravity, time],
            e.color_start,
            e.color_end,
            [e.size[0], e.size[1], EFFECTS[e.gpu_effect], self.count],
        ], F32)
        self.params.write(p)

    def release(self) -> None:
        self.particles.release()
        self.params.release()


class Renderer:
    def __init__(self, dev):
        self.dev = dev
        self.frame_ubo = dev.buffer(2 * 64 + 6 * 16, "uniform", label="frame")
        self.frame_group = dev.bind_group({0: Uniform(self.frame_ubo)})

        self.mesh_pipe = dev.render_pipeline(
            vertex=_src("frame.glsl", "mesh.vert"),
            fragment=_src("frame.glsl", "mesh.frag"),
            vertex_buffers=[
                VertexBufferLayout.packed("float32x3", "float32x3"),
                VertexBufferLayout.packed(*["float32x4"] * 6, step="instance", first_location=2),
            ],
            label="mesh",
        )
        self.particle_update = dev.compute_pipeline(_src("particles_common.glsl", "particles.comp"),
                                                    label="particles update")
        # Two pipelines that differ only in blending: glowing particles add
        # light (sparks, fire), the rest cover what is behind them (smoke).
        self.particle_pipes = {
            glow: dev.render_pipeline(
                vertex=_src("frame.glsl", "particles_common.glsl", "particles.vert"),
                fragment=_src("particles.frag"),
                topology="points",
                depth=DepthState(test=True, write=False),
                blend="additive" if glow else "alpha",
                cull="none",
                label=f"particles draw ({'additive' if glow else 'alpha'})",
            )
            for glow in (True, False)
        }

        self._meshes = {}
        for name in SHAPES:
            v, i = meshes.BUILDERS[name]()
            self._meshes[name] = (dev.buffer_from(v, "vertex"), dev.buffer_from(i, "index"), len(i))
        self._instances: dict[str, tuple] = {}  # shape -> (buffer, capacity, count)
        self._particles: dict[str, _ParticleSystem] = {}

    # ------------------------------------------------------------ per frame

    def update(self, scene: Scene, dt: float) -> None:
        """Stream entity transforms to the GPU and step every particle system."""
        dt = float(min(max(dt, 0.0), 0.1))  # avoid huge jumps after a pause
        alive = scene.alive
        model = math3d.pack_mat4(math3d.mat4_trs(scene.position, scene.rotation, scene.scale))
        rows = np.concatenate([model.reshape(-1, 16), scene.color, scene.material], axis=1)
        for sid, name in enumerate(SHAPES):
            sel = rows[(scene.shape == sid) & alive]
            self._upload_instances(name, np.ascontiguousarray(sel, dtype=F32))

        self._sync_particle_systems(scene)
        for ps in self._particles.values():
            ps.upload_params(dt, scene.time)
        if self._particles:
            with self.dev.compute_pass() as cp:
                for ps in self._particles.values():
                    cp.dispatch(self.particle_update, ps.group, threads=ps.count)

    def draw(self, scene: Scene, target, clear_color=None) -> None:
        size = target.size
        self._upload_frame(scene, size)
        sky = scene.sun.sky_color
        clear = clear_color if clear_color is not None else (*np.power(np.asarray(sky) / (1 + np.asarray(sky)), 1 / 2.2), 1.0)
        with self.dev.render_pass(target, clear_color=clear) as rp:
            for name in SHAPES:
                inst = self._instances.get(name)
                if not inst or inst[2] == 0:
                    continue
                vb, ib, n_idx = self._meshes[name]
                rp.draw(self.mesh_pipe, self.frame_group, [vb, inst[0]], count=n_idx,
                        instances=inst[2], index_buffer=ib)
            # Smoke first, glow on top. (Particles are not depth-sorted; fine for soft effects.)
            for glow in (False, True):
                for ps in self._particles.values():
                    if bool(ps.emitter.glow) == glow:
                        rp.draw(self.particle_pipes[glow], ps.group, count=ps.count)

    def render(self, scene: Scene, target, dt: float) -> None:
        self.update(scene, dt)
        self.draw(scene, target)

    # ------------------------------------------------------------ internals

    def _upload_instances(self, name: str, rows: np.ndarray) -> None:
        buf, cap, _ = self._instances.get(name, (None, 0, 0))
        n = len(rows)
        if n > cap:
            if buf is not None:
                buf.release()
            cap = max(16, 1 << (n - 1).bit_length())
            buf = self.dev.buffer(cap * rows.shape[1] * 4 if n else cap * 96, "vertex", label=f"instances:{name}")
        if n:
            buf.write(rows)
        self._instances[name] = (buf, cap, n)

    def _sync_particle_systems(self, scene: Scene) -> None:
        wanted = {e.name: e for e in scene.emitters}
        for name in list(self._particles):
            ps = self._particles[name]
            if name not in wanted or wanted[name].capacity != ps.count:
                ps.release()
                del self._particles[name]
        for name, em in wanted.items():
            if name not in self._particles:
                self._particles[name] = _ParticleSystem(self.dev, em, self.frame_ubo)
            self._particles[name].emitter = em  # pick up edited fields

    def _upload_frame(self, scene: Scene, size) -> None:
        cam, sun = scene.camera, scene.sun
        w, h = int(size[0]), int(size[1])
        view = math3d.look_at(cam.position, cam.target, up=(0, 0, 1))
        proj = math3d.perspective(np.radians(cam.fov_y_deg), w / max(h, 1), cam.near, cam.far,
                                  depth_zero_to_one=self.dev.depth_zero_to_one)
        data = np.concatenate([
            math3d.pack_mat4(proj @ view).reshape(-1),
            math3d.pack_mat4(view).reshape(-1),
            [*cam.position, 1.0],
            [*math3d.normalize(sun.direction), sun.intensity],
            [*sun.color, 1.0],
            [*sun.sky_color, 1.0],
            [*sun.ground_color, 1.0],
            [w, h, proj[1, 1], scene.time],
        ]).astype(F32)
        self.frame_ubo.write(data)
