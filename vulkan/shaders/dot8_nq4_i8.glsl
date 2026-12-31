const int NQ4_LEVELS[16] = int[16](
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
);

#ifdef MANTLE_DOT_PRODUCT
int dot8_nq4_i8(uint packed, uint x0, uint x1) {
    int l0 = NQ4_LEVELS[packed & 0xFu];
    int l1 = NQ4_LEVELS[(packed >> 4u) & 0xFu];
    int l2 = NQ4_LEVELS[(packed >> 8u) & 0xFu];
    int l3 = NQ4_LEVELS[(packed >> 12u) & 0xFu];
    int l4 = NQ4_LEVELS[(packed >> 16u) & 0xFu];
    int l5 = NQ4_LEVELS[(packed >> 20u) & 0xFu];
    int l6 = NQ4_LEVELS[(packed >> 24u) & 0xFu];
    int l7 = NQ4_LEVELS[(packed >> 28u) & 0xFu];
    int w0 = (l0 & 0xFF) | ((l1 & 0xFF) << 8) | ((l2 & 0xFF) << 16) | ((l3 & 0xFF) << 24);
    int w1 = (l4 & 0xFF) | ((l5 & 0xFF) << 8) | ((l6 & 0xFF) << 16) | ((l7 & 0xFF) << 24);
    return dotPacked4x8EXT(w0, int(x0)) + dotPacked4x8EXT(w1, int(x1));
}
#else
int dot8_nq4_i8(uint packed, uint x0, uint x1) {
    int ix0 = int(x0);
    int ix1 = int(x1);
    return NQ4_LEVELS[bitfieldExtract(packed, 0, 4)] * bitfieldExtract(ix0, 0, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 4, 4)] * bitfieldExtract(ix0, 8, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 8, 4)] * bitfieldExtract(ix0, 16, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 12, 4)] * bitfieldExtract(ix0, 24, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 16, 4)] * bitfieldExtract(ix1, 0, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 20, 4)] * bitfieldExtract(ix1, 8, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 24, 4)] * bitfieldExtract(ix1, 16, 8)
         + NQ4_LEVELS[bitfieldExtract(packed, 28, 4)] * bitfieldExtract(ix1, 24, 8);
}
#endif
