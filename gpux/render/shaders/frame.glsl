// Per-frame constants. Shared by every renderer shader (binding 0).
layout(std140, binding = 0) uniform Frame {
    mat4 view_proj;
    mat4 view;
    vec4 camera_pos;   // xyz
    vec4 sun_dir;      // xyz = direction light travels, w = intensity
    vec4 sun_color;
    vec4 sky_color;
    vec4 ground_color;
    vec4 viewport;     // x = width px, y = height px, z = proj[1][1], w = time s
};
