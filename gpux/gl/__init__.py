"""OpenGL 4.5 backend. A Vulkan backend would offer the same names."""
from .bindings import BindGroup, Sampled, Storage, StorageImage, Uniform
from .device import ComputePass, Device, RenderPass
from .pipeline import (Attribute, ComputePipeline, DepthState, RenderPipeline, ShaderError,
                       VertexBufferLayout)
from .resources import Buffer, Sampler, Texture
