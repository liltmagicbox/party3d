in vec4 v_color;
out vec4 frag;

void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    float a = v_color.a * (1.0 - r2);
    frag = vec4(pow(v_color.rgb, vec3(1.0 / 2.2)), a);
}
