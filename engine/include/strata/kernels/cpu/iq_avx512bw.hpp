// include/strata/kernels/cpu/iq_avx512bw.hpp - AVX-512 F/BW/DQ/VL (no VNNI, no VBMI) multi-token i-quant
// expert row kernels for Skylake-SP / Skylake-X CPUs (such as Xeon W-2135).
//
// Bitwise identical to the AVX-2 path:
//   - ggml_order = true: matches strata::quant::avx2::dot_*_q8_K (used for nt=1, all down rows, IQ1_M, and WindowInvariant).
//   - ggml_order = false: matches iq256_gu_rows (used for Default multi-token gate/up rows).
// The caller checks cpu_avx512bw_ok() (AVX-512 F/BW/DQ/VL and STRATA_TU106_AVX512 != 0).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1).
void iq512bw_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1, bool ggml_order);

/// out[t][r] = w_r . a[t], rows [r0, r1); always ggml_order = true (bit-exact to dot_avx2 at every nt).
void iq512bw_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
