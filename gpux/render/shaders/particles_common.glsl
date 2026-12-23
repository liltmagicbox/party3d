struct Particle {
    vec4 pos_age;    // xyz position, w age in seconds (< 0: not born yet)
    vec4 vel_life;   // xyz velocity, w lifetime
};
layout(std430, binding = 1) buffer Particles { Particle particles[]; };

layout(std140, binding = 2) uniform Emitter {
    vec4 origin_spread;  // xyz origin, w spread half-angle (radians)
    vec4 dir_dt;         // xyz direction, w time step
    vec4 speed_life;     // speed min, max, lifetime min, max
    vec4 gravity_time;   // xyz gravity, w time
    vec4 color_start;
    vec4 color_end;
    vec4 size_effect;    // size start, size end, effect id, particle count
};
