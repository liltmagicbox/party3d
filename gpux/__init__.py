"""gpux: a small Python GPU interface (glfw + PyOpenGL + NumPy).

GL 4.5 is the first backend; the API is shaped so a Vulkan backend can
replace it. Read GPUX_API_DESIGN.md for the mental model.
"""
from . import conventions, math3d
from .gl import (Attribute, BindGroup, Buffer, ComputePipeline, DepthState, Device,
                 RenderPipeline, Sampled, Sampler, ShaderError, Storage, StorageImage,
                 Texture, Uniform, VertexBufferLayout)
from .window import Input, Window

__version__ = "0.1.0"
