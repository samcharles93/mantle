#include "attn_decode_split.cuh"

cudaError_t mantle_attn_decode_fp4_hd64(int group, dim3 grid, dim3 block,
                                        size_t smem, cudaStream_t stream,
                                        const AttnDecodeArgs &args)
{
  return launch_attn_decode_split_hd64<DECODE_MODE_FP4_FAST>(
      group, grid, block, smem, stream, args);
}
