// Four independent streams of positions per workgroup. For HD32 on Wave64
// each half-wave consumes a different position, including on a partial tail.
#if HEAD_DIM == 32 && SG_SIZE == 64
#define LANE_ELEMS 1
layout(local_size_x = 64, local_size_y = 2) in;

float scalar_dot(float product) {
    // Keep the two reductions separate without requiring clustered operations.
    bool upper = gl_SubgroupInvocationID >= 32u;
    vec2 dots = subgroupAdd(upper ? vec2(0.0, product) : vec2(product, 0.0));
    return upper ? dots.y : dots.x;
}
#else
#define LANE_ELEMS (HEAD_DIM / SG_SIZE)
layout(local_size_x = SG_SIZE, local_size_y = 4) in;

float scalar_dot(float product) {
    return subgroupAdd(product);
}
#endif
