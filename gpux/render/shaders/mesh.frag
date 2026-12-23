in vec3 v_world;
in vec3 v_normal;
in vec4 v_color;
in vec4 v_material;
out vec4 frag;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(camera_pos.xyz - v_world);
    if (dot(N, V) < 0.0) N = -N;                 // planes are seen from both sides
    vec3 L = normalize(-sun_dir.xyz);
    vec3 H = normalize(L + V);

    float emissive = v_material.x;
    float metallic = v_material.y;
    float roughness = clamp(v_material.z, 0.04, 1.0);

    vec3 base = v_color.rgb;
    vec3 diffuse = base * (1.0 - metallic);
    vec3 f0 = mix(vec3(0.04), base, metallic);
    float shininess = mix(512.0, 4.0, roughness);
    float spec = pow(max(dot(N, H), 0.0), shininess) * (shininess + 8.0) / 25.0;

    float ndl = max(dot(N, L), 0.0);
    vec3 ambient = mix(ground_color.rgb, sky_color.rgb, N.z * 0.5 + 0.5);   // Z is up
    vec3 sun = sun_color.rgb * sun_dir.w;

    vec3 c = diffuse * ambient + (diffuse * ndl + f0 * spec * ndl) * sun * 0.4;
    vec3 R = reflect(-V, N);                                 // cheap sky reflection
    c += f0 * mix(ground_color.rgb, sky_color.rgb, R.z * 0.5 + 0.5) * (1.0 - 0.7 * roughness);
    c += base * emissive;

    float dist = length(camera_pos.xyz - v_world);
    c = mix(c, sky_color.rgb, 1.0 - exp(-dist * 0.004));    // light haze

    c = c / (1.0 + c);                                      // Reinhard tone map
    frag = vec4(pow(c, vec3(1.0 / 2.2)), v_color.a);
}
