float dot_half_uvec4(uvec4 wu, vec4 x0, vec4 x1) {
#ifdef MANTLE_HALF_BF16
    vec4 w0 = vec4(
        uintBitsToFloat((wu.x & 0xFFFFu) << 16u),
        uintBitsToFloat(wu.x & 0xFFFF0000u),
        uintBitsToFloat((wu.y & 0xFFFFu) << 16u),
        uintBitsToFloat(wu.y & 0xFFFF0000u)
    );
    vec4 w1 = vec4(
        uintBitsToFloat((wu.z & 0xFFFFu) << 16u),
        uintBitsToFloat(wu.z & 0xFFFF0000u),
        uintBitsToFloat((wu.w & 0xFFFFu) << 16u),
        uintBitsToFloat(wu.w & 0xFFFF0000u)
    );
#else
    vec4 w0 = vec4(unpackHalf2x16(wu.x), unpackHalf2x16(wu.y));
    vec4 w1 = vec4(unpackHalf2x16(wu.z), unpackHalf2x16(wu.w));
#endif
    return dot(w0, x0) + dot(w1, x1);
}
