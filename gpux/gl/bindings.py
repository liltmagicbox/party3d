"""Explicit resource binding.

A BindGroup is a dict ``{binding number: resource}``. It is the only way a
shader sees resources; there are no global uniforms. The numbers match
``layout(binding = N)`` in GLSL, and in a later Vulkan backend they become
descriptor-set bindings.

    group = dev.bind_group({
        0: gpux.Uniform(frame_ubo),
        1: gpux.Storage(particles),
        2: gpux.Sampled(albedo, linear_sampler),
    })
"""

from __future__ import annotations

from dataclasses import dataclass

from OpenGL import GL

from .resources import Buffer, Sampler, Texture


@dataclass(frozen=True)
class Uniform:
    """A uniform (constant) buffer. Lay it out with vec4/mat4 only (std140)."""

    buffer: Buffer
    offset: int = 0
    size: int | None = None


@dataclass(frozen=True)
class Storage:
    """A storage buffer the shader can read and write (``buffer`` block)."""

    buffer: Buffer
    offset: int = 0
    size: int | None = None


@dataclass(frozen=True)
class Sampled:
    """A texture read through a sampler (``sampler2D``)."""

    texture: Texture
    sampler: Sampler


@dataclass(frozen=True)
class StorageImage:
    """A texture the shader reads or writes by pixel (``image2D``)."""

    texture: Texture
    access: str = "read_write"  # "read", "write", "read_write"


_IMAGE_ACCESS = {"read": GL.GL_READ_ONLY, "write": GL.GL_WRITE_ONLY, "read_write": GL.GL_READ_WRITE}


class BindGroup:
    def __init__(self, device, entries: dict[int, object]):
        self.device = device
        self.entries = dict(sorted(entries.items()))
        for slot, res in self.entries.items():
            if not isinstance(slot, int) or slot < 0:
                raise ValueError(f"binding numbers must be ints >= 0, got {slot!r}")
            self._check(slot, res)
        self.writes_gpu_memory = any(
            isinstance(r, Storage) or (isinstance(r, StorageImage) and r.access != "read")
            for r in self.entries.values()
        )

    @staticmethod
    def _check(slot, res):
        if isinstance(res, Uniform) and "uniform" not in res.buffer.usage:
            raise ValueError(f"binding {slot}: buffer {res.buffer} lacks 'uniform' usage")
        if isinstance(res, Storage) and "storage" not in res.buffer.usage:
            raise ValueError(f"binding {slot}: buffer {res.buffer} lacks 'storage' usage")
        if isinstance(res, Sampled) and "sampled" not in res.texture.usage:
            raise ValueError(f"binding {slot}: texture {res.texture} lacks 'sampled' usage")
        if isinstance(res, StorageImage) and "storage" not in res.texture.usage:
            raise ValueError(f"binding {slot}: texture {res.texture} lacks 'storage' usage")
        if not isinstance(res, (Uniform, Storage, Sampled, StorageImage)):
            raise TypeError(f"binding {slot}: wrap resources in Uniform/Storage/Sampled/StorageImage, got {res!r}")

    def _apply(self) -> None:
        for slot, res in self.entries.items():
            if isinstance(res, (Uniform, Storage)):
                target = GL.GL_UNIFORM_BUFFER if isinstance(res, Uniform) else GL.GL_SHADER_STORAGE_BUFFER
                size = res.size if res.size is not None else res.buffer.size - res.offset
                GL.glBindBufferRange(target, slot, res.buffer.handle, res.offset, size)
            elif isinstance(res, Sampled):
                GL.glBindTextureUnit(slot, res.texture.handle)
                GL.glBindSampler(slot, res.sampler.handle)
            else:  # StorageImage
                fmt = res.texture._fmt.internal
                GL.glBindImageTexture(slot, res.texture.handle, 0, GL.GL_FALSE, 0,
                                      _IMAGE_ACCESS[res.access], fmt)
