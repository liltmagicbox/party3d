"""GPU resources for the GL backend: Buffer, Texture, Sampler.

All objects are created with OpenGL 4.5 "direct state access" calls, so
nothing is bound behind your back to edit it. Binding happens only when a
pass uses a BindGroup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OpenGL import GL

BUFFER_USAGES = {"vertex", "index", "uniform", "storage", "indirect", "copy"}
TEXTURE_USAGES = {"sampled", "storage", "render", "depth"}


def _new_name(create, *args) -> int:
    out = np.zeros(1, dtype=np.uint32)
    create(*args, 1, out)
    return int(out[0])


class Buffer:
    """A typeless block of GPU memory.

    ``usage`` says how the buffer will be used (vertex, uniform, storage...).
    GL ignores it, Vulkan needs it, so gpux asks for it from the start.
    """

    def __init__(self, device, size: int, usage, data=None, label: str = ""):
        usage = set([usage] if isinstance(usage, str) else usage)
        bad = usage - BUFFER_USAGES
        if bad:
            raise ValueError(f"unknown buffer usage {bad}; choose from {sorted(BUFFER_USAGES)}")
        if size <= 0:
            raise ValueError("buffer size must be positive")
        self.device = device
        self.size = int(size)
        self.usage = frozenset(usage)
        self.label = label
        self.handle = _new_name(GL.glCreateBuffers)
        init = None
        if data is not None:
            init = np.ascontiguousarray(data)
            if init.nbytes != self.size:
                raise ValueError(f"data is {init.nbytes} bytes, buffer is {self.size}")
        GL.glNamedBufferStorage(self.handle, self.size, init, GL.GL_DYNAMIC_STORAGE_BIT)

    @classmethod
    def from_array(cls, device, array, usage, label: str = "") -> "Buffer":
        array = np.ascontiguousarray(array)
        return cls(device, array.nbytes, usage, data=array, label=label)

    def write(self, data, offset: int = 0) -> None:
        """Copy a NumPy array into the buffer (the streaming upload path)."""
        data = np.ascontiguousarray(data)
        if offset + data.nbytes > self.size:
            raise ValueError(f"write of {data.nbytes} bytes at {offset} overflows {self.size}-byte buffer")
        self.device._before_gpu_access()
        GL.glNamedBufferSubData(self.handle, offset, data.nbytes, data)

    def read(self, dtype=np.float32, count: int | None = None, offset: int = 0) -> np.ndarray:
        """Copy GPU memory back into a new NumPy array. This waits for the GPU."""
        dtype = np.dtype(dtype)
        if count is None:
            count = (self.size - offset) // dtype.itemsize
        out = np.empty(count, dtype=dtype)
        self.device._before_gpu_access()
        GL.glGetNamedBufferSubData(self.handle, offset, out.nbytes, out)
        return out

    def release(self) -> None:
        if self.handle:
            GL.glDeleteBuffers(1, np.array([self.handle], dtype=np.uint32))
            self.handle = 0

    def __repr__(self) -> str:
        return f"Buffer({self.label or self.handle}, {self.size} B, {sorted(self.usage)})"


@dataclass(frozen=True)
class _Format:
    internal: int
    pixel_format: int
    pixel_type: int
    dtype: type
    channels: int
    depth: bool = False


TEXTURE_FORMATS = {
    "rgba8": _Format(GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, np.uint8, 4),
    "rgba16f": _Format(GL.GL_RGBA16F, GL.GL_RGBA, GL.GL_FLOAT, np.float32, 4),
    "rgba32f": _Format(GL.GL_RGBA32F, GL.GL_RGBA, GL.GL_FLOAT, np.float32, 4),
    "r32f": _Format(GL.GL_R32F, GL.GL_RED, GL.GL_FLOAT, np.float32, 1),
    "r32ui": _Format(GL.GL_R32UI, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT, np.uint32, 1),
    "depth32f": _Format(GL.GL_DEPTH_COMPONENT32F, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, np.float32, 1, True),
}


class Texture:
    """A 2D image. Row 0 of ``read()``/``write()`` is the *bottom* row,
    as GL stores it; ``read(flip=True)`` gives a top-down image."""

    def __init__(self, device, size, format: str = "rgba8", usage=("sampled",), data=None,
                 label: str = ""):
        if format not in TEXTURE_FORMATS:
            raise ValueError(f"unknown texture format {format!r}; choose from {sorted(TEXTURE_FORMATS)}")
        usage = set([usage] if isinstance(usage, str) else usage)
        bad = usage - TEXTURE_USAGES
        if bad:
            raise ValueError(f"unknown texture usage {bad}; choose from {sorted(TEXTURE_USAGES)}")
        self.device = device
        self.width, self.height = int(size[0]), int(size[1])
        self.format = format
        self.usage = frozenset(usage)
        self.label = label
        self._fmt = TEXTURE_FORMATS[format]
        self.handle = _new_name(GL.glCreateTextures, GL.GL_TEXTURE_2D)
        GL.glTextureStorage2D(self.handle, 1, self._fmt.internal, self.width, self.height)
        if data is not None:
            self.write(data)

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def is_depth(self) -> bool:
        return self._fmt.depth

    def _shape(self):
        f = self._fmt
        return (self.height, self.width) if f.channels == 1 else (self.height, self.width, f.channels)

    def write(self, data) -> None:
        f = self._fmt
        data = np.ascontiguousarray(data, dtype=f.dtype)
        if data.shape != self._shape():
            raise ValueError(f"expected array shape {self._shape()}, got {data.shape}")
        self.device._before_gpu_access()
        GL.glTextureSubImage2D(self.handle, 0, 0, 0, self.width, self.height,
                               f.pixel_format, f.pixel_type, data)

    def read(self, flip: bool = False) -> np.ndarray:
        f = self._fmt
        out = np.empty(self._shape(), dtype=f.dtype)
        self.device._before_gpu_access()
        GL.glGetTextureImage(self.handle, 0, f.pixel_format, f.pixel_type, out.nbytes, out)
        return out[::-1].copy() if flip else out

    def release(self) -> None:
        if self.handle:
            self.device._forget_texture(self)
            GL.glDeleteTextures(1, np.array([self.handle], dtype=np.uint32))
            self.handle = 0

    def __repr__(self) -> str:
        return f"Texture({self.label or self.handle}, {self.width}x{self.height}, {self.format})"


_FILTERS = {"nearest": GL.GL_NEAREST, "linear": GL.GL_LINEAR}
_WRAPS = {"repeat": GL.GL_REPEAT, "clamp": GL.GL_CLAMP_TO_EDGE, "mirror": GL.GL_MIRRORED_REPEAT}


class Sampler:
    """How a shader reads a texture. Separate from the texture, as in Vulkan."""

    def __init__(self, device, filter: str = "linear", wrap: str = "repeat"):
        self.device = device
        self.filter, self.wrap = filter, wrap
        self.handle = _new_name(GL.glCreateSamplers)
        f, w = _FILTERS[filter], _WRAPS[wrap]
        GL.glSamplerParameteri(self.handle, GL.GL_TEXTURE_MIN_FILTER, f)
        GL.glSamplerParameteri(self.handle, GL.GL_TEXTURE_MAG_FILTER, f)
        for axis in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glSamplerParameteri(self.handle, axis, w)

    def release(self) -> None:
        if self.handle:
            GL.glDeleteSamplers(1, np.array([self.handle], dtype=np.uint32))
            self.handle = 0
