"""The smallest gpux program: one triangle, drawn with the raw GPU API.

    python examples/01_triangle.py
"""
import numpy as np

import gpux

win = gpux.Window(800, 600, "gpux: triangle")
dev = gpux.Device(win)
print(dev.info)

# position xyz + colour rgb, three vertices
verts = np.array([
    [-0.6, -0.5, 0.0, 1, 0, 0],
    [0.6, -0.5, 0.0, 0, 1, 0],
    [0.0, 0.6, 0.0, 0, 0, 1],
], dtype=np.float32)
vbo = dev.buffer_from(verts, "vertex")

# A uniform buffer instead of glUniform: everything a shader sees is bound explicitly.
params = dev.buffer(16, "uniform")
group = dev.bind_group({0: gpux.Uniform(params)})

pipe = dev.render_pipeline(
    vertex="""
        layout(location = 0) in vec3 pos;
        layout(location = 1) in vec3 col;
        layout(std140, binding = 0) uniform Params { vec4 time; };
        out vec3 v_col;
        void main() {
            float c = cos(time.x), s = sin(time.x);
            gl_Position = vec4(c * pos.x - s * pos.y, s * pos.x + c * pos.y, 0.5, 1.0);
            v_col = col;
        }
    """,
    fragment="""
        in vec3 v_col; out vec4 frag;
        void main() { frag = vec4(v_col, 1.0); }
    """,
    vertex_buffers=[gpux.VertexBufferLayout.packed("float32x3", "float32x3")],
    cull="none",
)

t = 0.0
while not win.should_close:
    inp = win.poll()
    if inp.key("escape"):
        break
    t += inp.dt
    params.write(np.array([t, 0, 0, 0], np.float32))
    with dev.render_pass(win, clear_color=(0.08, 0.08, 0.1, 1)) as rp:
        rp.draw(pipe, group, [vbo], count=3)
    win.present()
