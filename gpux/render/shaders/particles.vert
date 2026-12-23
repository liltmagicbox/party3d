// No vertex buffers: each point reads its particle by gl_VertexID.
out vec4 v_color;

void main() {
    Particle p = particles[gl_VertexID];
    if (p.pos_age.w < 0.0 || p.vel_life.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);   // outside the screen
        gl_PointSize = 0.0;
        v_color = vec4(0.0);
        return;
    }
    float t = clamp(p.pos_age.w / p.vel_life.w, 0.0, 1.0);
    v_color = mix(color_start, color_end, t);
    vec4 clip = view_proj * vec4(p.pos_age.xyz, 1.0);
    float size = mix(size_effect.x, size_effect.y, t);
    gl_PointSize = clamp(size * viewport.z * viewport.y * 0.5 / max(clip.w, 1e-3), 1.0, 64.0);
    gl_Position = clip;
}
