#ifdef MANTLE_SG
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#if defined(MANTLE_SG) || defined(MANTLE_TILE)
layout(local_size_x = 128) in;
#else
layout(local_size_x = 64) in;
#endif

layout(std430, binding = 0) readonly buffer Weights { uint w[]; };
#ifdef MANTLE_GATE_UP
layout(std430, binding = UP_BINDING) readonly buffer Up { uint up[]; };
#endif

uint load_word(uint index, bool second) {
#ifdef MANTLE_GATE_UP
    if (second) return up[index];
#endif
    return w[index];
}
