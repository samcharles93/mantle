shared vec2 scratch[2][32];

vec2 fwht64(uint lane, vec2 v) {
    v = vec2(v.x + v.y, v.x - v.y);
    // Alternate banks so no lane overwrites a peer's input to this stage.
    for (uint stage = 0u; stage < 5u; ++stage) {
        uint stride = 1u << stage;
        scratch[stage & 1u][lane] = v;
        barrier();
        vec2 peer = scratch[stage & 1u][lane ^ stride];
        v = (lane & stride) == 0u ? v + peer : peer - v;
    }
    return v * 0.125;
}
