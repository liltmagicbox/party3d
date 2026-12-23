import numpy as np
import pytest

import gpux
from gpux import Sampled, Storage, Uniform, VertexBufferLayout


def test_buffer_roundtrip(dev):
    data = np.arange(16, dtype=np.float32)
    buf = dev.buffer_from(data, "storage")
    assert np.array_equal(buf.read(), data)
    buf.write(np.array([7, 8], np.float32), offset=8)
    assert buf.read()[2:4].tolist() == [7, 8]


def test_buffer_rejects_overflow_and_bad_usage(dev):
    buf = dev.buffer(16, "storage")
    with pytest.raises(ValueError):
        buf.write(np.zeros(8, np.float32))
    with pytest.raises(ValueError):
        dev.buffer(16, "ssbo")


def test_compute_doubles_values(dev):
    pipe = dev.compute_pipeline("""
        layout(local_size_x = 64) in;
        layout(std430, binding = 0) buffer Data { float v[]; };
        layout(std140, binding = 1) uniform Params { vec4 scale; };
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i < v.length()) v[i] *= scale.x;
        }
    """)
    assert pipe.local_size == (64, 1, 1)
    data = np.arange(1000, dtype=np.float32)
    buf = dev.buffer_from(data, "storage")
    params = dev.buffer_from(np.array([2, 0, 0, 0], np.float32), "uniform")
    group = dev.bind_group({0: Storage(buf), 1: Uniform(params)})
    with dev.compute_pass() as cp:
        cp.dispatch(pipe, group, threads=len(data))
    assert np.allclose(buf.read(), data * 2)


def test_shader_error_shows_line_numbers(dev):
    with pytest.raises(gpux.ShaderError) as err:
        dev.compute_pipeline("layout(local_size_x=1) in; void main() { nope; }")
    assert "   2 |" in str(err.value)


def test_triangle_into_texture_and_depth(dev):
    color = dev.texture((64, 64), "rgba8", usage=("render", "sampled"))
    pipe = dev.render_pipeline(
        vertex="""
            layout(location = 0) in vec3 pos;
            layout(location = 1) in vec4 col;
            out vec4 v_col;
            void main() { v_col = col; gl_Position = vec4(pos, 1.0); }
        """,
        fragment="""
            in vec4 v_col; out vec4 frag;
            void main() { frag = v_col; }
        """,
        vertex_buffers=[VertexBufferLayout.packed("float32x3", "float32x4")],
        cull="none",
    )
    # A red triangle behind (z=0.8) and a green one in front (z=0.2), green drawn first.
    def tri(z, rgba):
        return [[-1, -1, z, *rgba], [3, -1, z, *rgba], [-1, 3, z, *rgba]]
    verts = np.array(tri(0.2, (0, 1, 0, 1)) + tri(0.8, (1, 0, 0, 1)), dtype=np.float32)
    vb = dev.buffer_from(verts, "vertex")
    with dev.render_pass(color, clear_color=(0, 0, 0, 1)) as rp:
        rp.draw(pipe, None, [vb], count=6)
    img = color.read()
    assert tuple(img[32, 32]) == (0, 255, 0, 255), "depth test should keep the nearer green triangle"


def test_texture_sampling(dev):
    src = dev.texture((2, 2), "rgba32f", data=np.full((2, 2, 4), 0.25, np.float32))
    out = dev.buffer(16, "storage")
    pipe = dev.compute_pipeline("""
        layout(local_size_x = 1) in;
        layout(binding = 0) uniform sampler2D img;
        layout(std430, binding = 1) buffer Out { vec4 o; };
        void main() { o = texture(img, vec2(0.5)); }
    """)
    group = dev.bind_group({0: Sampled(src, dev.sampler("nearest", "clamp")), 1: Storage(out)})
    with dev.compute_pass() as cp:
        cp.dispatch(pipe, group, groups=(1,))
    assert np.allclose(out.read(), 0.25)


def test_bind_group_checks_usage(dev):
    buf = dev.buffer(16, "vertex")
    with pytest.raises(ValueError):
        dev.bind_group({0: Storage(buf)})
