layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
// per instance
layout(location = 2) in vec4 m0;
layout(location = 3) in vec4 m1;
layout(location = 4) in vec4 m2;
layout(location = 5) in vec4 m3;
layout(location = 6) in vec4 a_color;
layout(location = 7) in vec4 a_material;  // emissive, metallic, roughness, -

out vec3 v_world;
out vec3 v_normal;
out vec4 v_color;
out vec4 v_material;

void main() {
    mat4 model = mat4(m0, m1, m2, m3);
    vec4 world = model * vec4(a_pos, 1.0);
    v_world = world.xyz;
    v_normal = transpose(inverse(mat3(model))) * a_normal;
    v_color = a_color;
    v_material = a_material;
    gl_Position = view_proj * world;
}
