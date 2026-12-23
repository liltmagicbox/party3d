"""Device and passes for the GL backend.

The device owns the GL context and creates every resource. Work goes
through passes::

    with dev.compute_pass() as cp:
        cp.dispatch(update_pipe, group, threads=n)
    with dev.render_pass(win, clear_color=(0.1, 0.1, 0.1, 1)) as rp:
        rp.draw(draw_pipe, group, vertex_buffers=[vb], count=36)
    win.present()

On GL a pass runs its commands immediately. A Vulkan backend would record
them into a command buffer and submit when the ``with`` block ends; the
user code stays the same.

Memory visibility: GL needs ``glMemoryBarrier`` after a shader writes a
buffer or image and before anything else reads it. gpux inserts it for you:
after any work that may have written GPU memory, the next GPU access gets a
full barrier first. Simple and always correct; fine-grained barriers can
come later without changing the API.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from ..window import Window, _ensure_glfw
from .bindings import BindGroup
from .pipeline import ComputePipeline, DepthState, RenderPipeline, VertexBufferLayout
from .resources import Buffer, Sampler, Texture


class Device:
    backend = "gl"
    # Depth in clip space runs 0..1 (set with glClipControl), the same as
    # Vulkan. math3d.perspective(..., depth_zero_to_one=dev.depth_zero_to_one)
    depth_zero_to_one = True

    def __init__(self, window: Window):
        self.window = window
        window.make_current()
        version = GL.glGetIntegerv(GL.GL_MAJOR_VERSION), GL.glGetIntegerv(GL.GL_MINOR_VERSION)
        if tuple(int(v) for v in version) < (4, 5):
            raise RuntimeError(f"gpux needs OpenGL 4.5, this driver offers {version}")
        GL.glClipControl(GL.GL_LOWER_LEFT, GL.GL_ZERO_TO_ONE)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        GL.glEnable(GL.GL_TEXTURE_CUBE_MAP_SEAMLESS)
        self.info = {
            "vendor": GL.glGetString(GL.GL_VENDOR).decode(),
            "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "version": GL.glGetString(GL.GL_VERSION).decode(),
        }
        self.limits = {
            "max_ssbo_bindings": int(GL.glGetIntegerv(GL.GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS)),
            "max_ubo_bindings": int(GL.glGetIntegerv(GL.GL_MAX_UNIFORM_BUFFER_BINDINGS)),
            "max_ubo_size": int(GL.glGetIntegerv(GL.GL_MAX_UNIFORM_BLOCK_SIZE)),
            "ubo_offset_alignment": int(GL.glGetIntegerv(GL.GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT)),
            "max_compute_invocations": int(GL.glGetIntegerv(GL.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS)),
        }
        self._gpu_wrote_memory = False
        self._fbo_cache: dict[tuple, int] = {}
        self._depth_cache: dict[tuple[int, int], Texture] = {}
        self._active_pass = None

    @classmethod
    def headless(cls, width: int = 640, height: int = 480) -> "Device":
        """A device with no visible window. Render into textures and read
        them back. On a Linux server, run under ``xvfb-run``."""
        _ensure_glfw()
        return cls(Window(width, height, "gpux headless", vsync=False, visible=False))

    # ---------------------------------------------------------- creation

    def buffer(self, size: int, usage, data=None, label: str = "") -> Buffer:
        return Buffer(self, size, usage, data, label)

    def buffer_from(self, array, usage, label: str = "") -> Buffer:
        return Buffer.from_array(self, array, usage, label)

    def texture(self, size, format: str = "rgba8", usage=("sampled",), data=None, label: str = "") -> Texture:
        return Texture(self, size, format, usage, data, label)

    def sampler(self, filter: str = "linear", wrap: str = "repeat") -> Sampler:
        return Sampler(self, filter, wrap)

    def render_pipeline(self, vertex: str, fragment: str, vertex_buffers=(), topology="triangles",
                        depth: DepthState | None = DepthState(), blend=None, cull="back",
                        label: str = "render pipeline") -> RenderPipeline:
        return RenderPipeline(self, vertex, fragment, tuple(vertex_buffers), topology, depth, blend, cull, label)

    def compute_pipeline(self, source: str, label: str = "compute pipeline") -> ComputePipeline:
        return ComputePipeline(self, source, label)

    def bind_group(self, entries: dict) -> BindGroup:
        return BindGroup(self, entries)

    # ---------------------------------------------------------- passes

    def render_pass(self, target, depth=True, clear_color=(0.0, 0.0, 0.0, 1.0),
                    clear_depth: float | None = 1.0) -> "RenderPass":
        """``target`` is the Window (screen) or a color Texture (or a list of them).
        ``depth`` is True (auto depth buffer), False/None, or a depth Texture.
        ``clear_color=None`` keeps what is already there."""
        return RenderPass(self, target, depth, clear_color, clear_depth)

    def compute_pass(self) -> "ComputePass":
        return ComputePass(self)

    def finish(self) -> None:
        """Wait until the GPU has finished all work (for timing and tests)."""
        GL.glFinish()

    # ---------------------------------------------------------- internals

    def _before_gpu_access(self) -> None:
        if self._gpu_wrote_memory:
            GL.glMemoryBarrier(GL.GL_ALL_BARRIER_BITS)
            self._gpu_wrote_memory = False

    def _framebuffer_for(self, colors: tuple[Texture, ...], depth: Texture | None) -> int:
        key = tuple(t.handle for t in colors) + ((depth.handle,) if depth else (0,))
        fbo = self._fbo_cache.get(key)
        if fbo is not None:
            return fbo
        out = np.zeros(1, dtype=np.uint32)
        GL.glCreateFramebuffers(1, out)
        fbo = int(out[0])
        for i, tex in enumerate(colors):
            GL.glNamedFramebufferTexture(fbo, GL.GL_COLOR_ATTACHMENT0 + i, tex.handle, 0)
        if depth is not None:
            GL.glNamedFramebufferTexture(fbo, GL.GL_DEPTH_ATTACHMENT, depth.handle, 0)
        bufs = np.array([GL.GL_COLOR_ATTACHMENT0 + i for i in range(len(colors))], dtype=np.uint32)
        if len(colors):
            GL.glNamedFramebufferDrawBuffers(fbo, len(colors), bufs)
        else:
            GL.glNamedFramebufferDrawBuffer(fbo, GL.GL_NONE)
        status = GL.glCheckNamedFramebufferStatus(fbo, GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"framebuffer incomplete (status 0x{status:x})")
        self._fbo_cache[key] = fbo
        return fbo

    def _auto_depth(self, size) -> Texture:
        tex = self._depth_cache.get(tuple(size))
        if tex is None:
            tex = Texture(self, size, "depth32f", usage=("depth",), label="auto depth")
            self._depth_cache[tuple(size)] = tex
        return tex

    def _forget_texture(self, tex: Texture) -> None:
        for key in [k for k in self._fbo_cache if tex.handle in k]:
            GL.glDeleteFramebuffers(1, np.array([self._fbo_cache.pop(key)], dtype=np.uint32))


class RenderPass:
    def __init__(self, device: Device, target, depth, clear_color, clear_depth):
        self.device = device
        self.target = target
        self._depth_arg = depth
        self.clear_color = clear_color
        self.clear_depth = clear_depth

    def __enter__(self) -> "RenderPass":
        dev = self.device
        if dev._active_pass is not None:
            raise RuntimeError("passes cannot be nested; end the current pass first")
        dev._active_pass = self
        dev._before_gpu_access()
        if isinstance(self.target, Window):
            self.fbo = 0
            self.size = self.target.size
            self.color_count = 1
            use_depth = bool(self._depth_arg)  # the window has its own depth buffer
        else:
            colors = tuple(self.target) if isinstance(self.target, (list, tuple)) else (self.target,)
            for c in colors:
                if "render" not in c.usage:
                    raise ValueError(f"{c} needs 'render' usage to be drawn into")
            self.size = colors[0].size
            if self._depth_arg is True:
                depth_tex = dev._auto_depth(self.size)
            elif isinstance(self._depth_arg, Texture):
                depth_tex = self._depth_arg
            else:
                depth_tex = None
            self.fbo = dev._framebuffer_for(colors, depth_tex)
            self.color_count = len(colors)
            use_depth = depth_tex is not None
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, int(self.size[0]), int(self.size[1]))
        if self.clear_color is not None:
            col = np.asarray(self.clear_color, dtype=np.float32)
            for i in range(self.color_count):
                GL.glClearNamedFramebufferfv(self.fbo, GL.GL_COLOR, i, col)
        if use_depth and self.clear_depth is not None:
            GL.glDepthMask(True)  # clears obey the depth mask
            GL.glClearNamedFramebufferfv(self.fbo, GL.GL_DEPTH, 0,
                                         np.array([self.clear_depth], dtype=np.float32))
        return self

    def draw(self, pipeline: RenderPipeline, bindings: BindGroup | None = None, vertex_buffers=(),
             count: int = 0, instances: int = 1, index_buffer: Buffer | None = None,
             first: int = 0) -> None:
        """Draw ``count`` vertices (or indices, with ``index_buffer``, uint32)."""
        if len(vertex_buffers) != len(pipeline.vertex_buffers):
            raise ValueError(f"pipeline {pipeline.label!r} expects {len(pipeline.vertex_buffers)} "
                             f"vertex buffers, got {len(vertex_buffers)}")
        dev = self.device
        dev._before_gpu_access()
        pipeline._apply()
        for slot, (buf, layout) in enumerate(zip(vertex_buffers, pipeline.vertex_buffers)):
            GL.glVertexArrayVertexBuffer(pipeline.vao, slot, buf.handle, 0, layout.stride)
        if bindings is not None:
            bindings._apply()
        if index_buffer is not None:
            GL.glVertexArrayElementBuffer(pipeline.vao, index_buffer.handle)
            GL.glDrawElementsInstanced(pipeline._gl_topology, count, GL.GL_UNSIGNED_INT,
                                       GL.GLvoidp(first * 4), instances)
        else:
            GL.glDrawArraysInstanced(pipeline._gl_topology, first, count, instances)
        if bindings is not None and bindings.writes_gpu_memory:
            dev._gpu_wrote_memory = True

    def __exit__(self, *exc) -> None:
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self.device._active_pass = None


class ComputePass:
    def __init__(self, device: Device):
        self.device = device

    def __enter__(self) -> "ComputePass":
        if self.device._active_pass is not None:
            raise RuntimeError("passes cannot be nested; end the current pass first")
        self.device._active_pass = self
        return self

    def dispatch(self, pipeline: ComputePipeline, bindings: BindGroup | None = None,
                 groups=None, threads=None) -> None:
        """Give either ``groups`` (work groups) or ``threads`` (rounded up to groups)."""
        if (groups is None) == (threads is None):
            raise ValueError("give exactly one of groups= or threads=")
        if groups is None:
            groups = pipeline.groups_for(threads)
        g = tuple(groups) + (1,) * (3 - len(tuple(groups)))
        dev = self.device
        dev._before_gpu_access()
        GL.glUseProgram(pipeline.program)
        if bindings is not None:
            bindings._apply()
        GL.glDispatchCompute(*(int(x) for x in g))
        dev._gpu_wrote_memory = True

    def __exit__(self, *exc) -> None:
        self.device._active_pass = None
