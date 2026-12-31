#ifdef MANTLE_DOT_PRODUCT
int dot8_i4_i8(uint packed, uint x0, uint x1) {
    int p = int(packed);
    int n0 = bitfieldExtract(p, 0, 4);
    int n1 = bitfieldExtract(p, 4, 4);
    int n2 = bitfieldExtract(p, 8, 4);
    int n3 = bitfieldExtract(p, 12, 4);
    int n4 = bitfieldExtract(p, 16, 4);
    int n5 = bitfieldExtract(p, 20, 4);
    int n6 = bitfieldExtract(p, 24, 4);
    int n7 = bitfieldExtract(p, 28, 4);
    int w0 = (n0 & 0xFF) | ((n1 & 0xFF) << 8) | ((n2 & 0xFF) << 16) | ((n3 & 0xFF) << 24);
    int w1 = (n4 & 0xFF) | ((n5 & 0xFF) << 8) | ((n6 & 0xFF) << 16) | ((n7 & 0xFF) << 24);
    return dotPacked4x8EXT(w0, int(x0)) + dotPacked4x8EXT(w1, int(x1));
}
#else
int dot8_i4_i8(uint packed, uint x0, uint x1) {
    int ip = int(packed);
    int ix0 = int(x0);
    int ix1 = int(x1);
    return bitfieldExtract(ip, 0, 4) * bitfieldExtract(ix0, 0, 8)
         + bitfieldExtract(ip, 4, 4) * bitfieldExtract(ix0, 8, 8)
         + bitfieldExtract(ip, 8, 4) * bitfieldExtract(ix0, 16, 8)
         + bitfieldExtract(ip, 12, 4) * bitfieldExtract(ix0, 24, 8)
         + bitfieldExtract(ip, 16, 4) * bitfieldExtract(ix1, 0, 8)
         + bitfieldExtract(ip, 20, 4) * bitfieldExtract(ix1, 8, 8)
         + bitfieldExtract(ip, 24, 4) * bitfieldExtract(ix1, 16, 8)
         + bitfieldExtract(ip, 28, 4) * bitfieldExtract(ix1, 24, 8);
}
#endif
