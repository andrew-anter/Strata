// strata/core/tu106_qsa.hpp - STRATA_TU106_QSA: the TU106 (RTX 2070, 36 SMs) QSA decode kernels (decode attention,
// its merge, the decode top-k, the KV-stream resolve and copy).  Each is bitwise what the kernel it replaces computes.
//
//   STRATA_TU106_QSA unset or non-zero   on for a compute capability 7.5 card (strata::sm75_switch; STRATA_SM75_PERF=0
//                                        turns it off with the rest of the Turing series), never on another card.
//   STRATA_TU106_QSA=0                   off: every kernel the Turing default ran before.
//   STRATA_TU106_QSA_<PART>=0            that part alone off (ATTN, MERGE, SCORES, TOPK, RESOLVE); unset follows the series.
#pragma once

#include "strata/core/sm75_series.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace strata {

/// `part` (an environment variable name) is on for the current device: STRATA_TU106_QSA is on there and `part` is
/// unset or non-zero.  The device's answer is cached per ordinal, the variables are read once per call site's caller.
inline bool tu106_qsa_part_on(bool part_env) {
    static int on[64] = {};   // by device ordinal: 0 unknown, 1 on, -1 off
    if (!part_env) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && sm75_switch("STRATA_TU106_QSA", maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}

/// a part's own variable: unset or non-zero is on (the series decides), "0" is off
inline bool tu106_qsa_env(const char* part) {
    const char* v = std::getenv(part);
    return v == nullptr || std::atoi(v) != 0;
}

}  // namespace strata
