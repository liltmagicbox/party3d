"""Pipelines: everything about *how* to draw or compute, fixed at creation.

A RenderPipeline bundles shaders + vertex layout + raster/depth/blend state.
It cannot change after creation (a Vulkan pipeline cannot either), so there
is no hidden GL state to remember: each draw applies its pipeline in full.

Shaders are GLSL without a ``#version`` line; gpux adds ``#version 450 core``.
Use ``layout(binding = N)`` on every resource and give each resource its own
N (do not reuse 0 for both a UBO and an SSBO). That keeps the shaders ready
for Vulkan, where all bindings share one number space.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OpenGL import GL

GLSL_HEADER = "#version 450 core\n"


class ShaderError(RuntimeError):
    pass


def _numbered(src: str) -> str:
    return "\n".join(f"{i + 1:4d} | {line}" for i, line in enumerate(src.splitlines()))


def _compile(stage: int, source: str, label: str) -> int:
    full = GLSL_HEADER + source
    sh = GL.glCreateShader(stage)
    GL.glShaderSource(sh, full)
    GL.glCompileShader(sh)
    if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(sh).decode(errors="replace")
        GL.glDeleteShader(sh)
        raise ShaderError(f"{label} failed to compile:\n{log}\n{_numbered(full)}")
    return sh


def _link(shaders, label: str) -> int:
    prog = GL.glCreateProgram()
    for sh in shaders:
        GL.glAttachShader(prog, sh)
    GL.glLinkProgram(prog)
    for sh in shaders:
        GL.glDetachShader(prog, sh)
        GL.glDeleteShader(sh)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog).decode(errors="replace")
        GL.glDeleteProgram(prog)
        raise ShaderError(f"{label} failed to link:\n{log}")
    return prog


# ------------------------------------------------------------- vertex layout

# name -> (component count, GL type, normalized, integer attribute, bytes)
VERTEX_FORMATS = {
    "float32": (1, GL.GL_FLOAT, False, False, 4),
    "float32x2": (2, GL.GL_FLOAT, False, False, 8),
    "float32x3": (3, GL.GL_FLOAT, False, False, 12),
    "float32x4": (4, GL.GL_FLOAT, False, False, 16),
    "uint32": (1, GL.GL_UNSIGNED_INT, False, True, 4),
    "sint32": (1, GL.GL_INT, False, True, 4),
    "unorm8x4": (4, GL.GL_UNSIGNED_BYTE, True, False, 4),
}


@dataclass(frozen=True)
class Attribute:
    location: int
    format: str
    offset: int = 0


@dataclass(frozen=True)
class VertexBufferLayout:
    """One vertex buffer slot. ``step`` is "vertex" or "instance"."""

    stride: int
    attributes: tuple[Attribute, ...]
    step: str = "vertex"

    @staticmethod
    def packed(*formats_by_location, step: str = "vertex", first_location: int = 0) -> "VertexBufferLayout":
        """Tightly packed attributes in order, e.g. packed("float32x3", "float32x3")."""
        attrs, off = [], 0
        for i, fmt in enumerate(formats_by_location):
            attrs.append(Attribute(first_location + i, fmt, off))
            off += VERTEX_FORMATS[fmt][4]
        return VertexBufferLayout(off, tuple(attrs), step)


# ----------------------------------------------------------------- pipelines

_TOPOLOGY = {
    "triangles": GL.GL_TRIANGLES,
    "triangle_strip": GL.GL_TRIANGLE_STRIP,
    "lines": GL.GL_LINES,
    "line_strip": GL.GL_LINE_STRIP,
    "points": GL.GL_POINTS,
}
_COMPARE = {
    "less": GL.GL_LESS, "less_equal": GL.GL_LEQUAL, "greater": GL.GL_GREATER,
    "greater_equal": GL.GL_GEQUAL, "equal": GL.GL_EQUAL, "always": GL.GL_ALWAYS,
}
_BLEND = {
    None: None,
    "alpha": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA),
    "additive": (GL.GL_SRC_ALPHA, GL.GL_ONE),
    "premultiplied": (GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA),
}
_CULL = {"none": None, "back": GL.GL_BACK, "front": GL.GL_FRONT}


@dataclass(frozen=True)
class DepthState:
    test: bool = True
    write: bool = True
    compare: str = "less"


@dataclass
class RenderPipeline:
    """Immutable draw setup. Create once, use every frame."""

    device: object
    vertex: str
    fragment: str
    vertex_buffers: tuple[VertexBufferLayout, ...] = ()
    topology: str = "triangles"
    depth: DepthState | None = field(default_factory=DepthState)
    blend: str | None = None
    cull: str = "back"
    label: str = "render pipeline"

    def __post_init__(self):
        if self.topology not in _TOPOLOGY:
            raise ValueError(f"unknown topology {self.topology!r}")
        if self.blend not in _BLEND:
            raise ValueError(f"unknown blend {self.blend!r}; choose from {list(_BLEND)}")
        if self.cull not in _CULL:
            raise ValueError(f"unknown cull {self.cull!r}")
        self.vertex_buffers = tuple(self.vertex_buffers)
        self.program = _link([
            _compile(GL.GL_VERTEX_SHADER, self.vertex, f"{self.label} (vertex)"),
            _compile(GL.GL_FRAGMENT_SHADER, self.fragment, f"{self.label} (fragment)"),
        ], self.label)
        # The VAO only stores the *format* of vertex input. Which buffers
        # feed it is decided per draw.
        out = np.zeros(1, dtype=np.uint32)
        GL.glCreateVertexArrays(1, out)
        self.vao = int(out[0])
        for slot, layout in enumerate(self.vertex_buffers):
            GL.glVertexArrayBindingDivisor(self.vao, slot, 1 if layout.step == "instance" else 0)
            for a in layout.attributes:
                n, gltype, norm, integer, _ = VERTEX_FORMATS[a.format]
                GL.glEnableVertexArrayAttrib(self.vao, a.location)
                if integer:
                    GL.glVertexArrayAttribIFormat(self.vao, a.location, n, gltype, a.offset)
                else:
                    GL.glVertexArrayAttribFormat(self.vao, a.location, n, gltype, norm, a.offset)
                GL.glVertexArrayAttribBinding(self.vao, a.location, slot)
        self._gl_topology = _TOPOLOGY[self.topology]

    # Called by the render pass. Applies *all* fixed-function state.
    def _apply(self) -> None:
        GL.glUseProgram(self.program)
        GL.glBindVertexArray(self.vao)
        if self.depth is None or not self.depth.test:
            GL.glDisable(GL.GL_DEPTH_TEST)
        else:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(_COMPARE[self.depth.compare])
        GL.glDepthMask(bool(self.depth and self.depth.write))
        blend = _BLEND[self.blend]
        if blend is None:
            GL.glDisable(GL.GL_BLEND)
        else:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(*blend)
        cull = _CULL[self.cull]
        if cull is None:
            GL.glDisable(GL.GL_CULL_FACE)
        else:
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glCullFace(cull)
            GL.glFrontFace(GL.GL_CCW)
        if self.topology == "points":
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)


class ComputePipeline:
    def __init__(self, device, source: str, label: str = "compute pipeline"):
        self.device = device
        self.label = label
        self.program = _link([_compile(GL.GL_COMPUTE_SHADER, source, label)], label)
        size = np.zeros(3, dtype=np.int32)
        GL.glGetProgramiv(self.program, GL.GL_COMPUTE_WORK_GROUP_SIZE, size)
        self.local_size = tuple(int(x) for x in size)

    def groups_for(self, threads) -> tuple[int, int, int]:
        """How many work groups cover ``threads`` (int or up to 3 ints)."""
        t = (threads,) if np.isscalar(threads) else tuple(threads)
        t = t + (1,) * (3 - len(t))
        return tuple(max(1, -(-int(n) // ls)) for n, ls in zip(t, self.local_size))
