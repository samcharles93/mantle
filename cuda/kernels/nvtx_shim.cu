#include <nvtx3/nvToolsExt.h>

// NVTX range push and pop for the Rust host layer. NVTX3 is header-only: the
// calls resolve the profiler's injection library when one is attached and are
// no-ops otherwise, so the shim adds no link dependency.
extern "C" {

int mantleCudaNvtxPush(const char* label) {
    return nvtxRangePushA(label);
}

int mantleCudaNvtxPop(void) {
    return nvtxRangePop();
}

} // extern "C"
