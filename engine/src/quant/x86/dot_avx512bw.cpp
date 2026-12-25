// src/quant/x86/dot_avx512bw.cpp - AVX-512 F/BW/DQ/VL (no VNNI, no VBMI) dot kernels of the Avx2 contract.
//
// Targets Skylake-SP / Skylake-X CPUs (such as Xeon W-2135) that have AVX-512 F/BW/DQ/VL without VNNI or VBMI.
// Uses pure 256-bit AVX-512VL+BW (zero ZMM instructions -> keeps the AVX-2 frequency on Skylake-SP while
// replacing 12-op AVX-2 sign expansion with 1-op vpsubb ymm{k} and 1-op vpaddd ymm{k}).
// Every kernel preserves the exact 8-lane int32 sums and float superblock accumulation order of dot_avx2.cpp
// (0 ULP diff, zero VNNI/VBMI/gather/ZMM instructions, zero static constructors).
#include "tier_common.hpp"

#include "../registry.hpp"
#include "strata/quant/dot.hpp"

#if !defined(_MSC_VER) && !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__))
#error "dot_avx512bw.cpp needs AVX-512 F, BW, DQ, and VL"
#endif

namespace strata::quant {
namespace avx512bw {

namespace {

inline uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): exact hsum_float_8 of x86_helpers.inc
inline float hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

struct ScaleTables {
    alignas(64) int16_t s32[16][16];    // all 16 lanes = 2*s + 1 (IQ3_S)
    alignas(64) int16_t s16[256][16];   // lanes 0..7 = 2*(b&15)+1, 8..15 = 2*(b>>4)+1 (IQ2_S)
    constexpr ScaleTables() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
alignas(64) static constexpr ScaleTables kSc{};

inline __m256i iq3s_grid_ymm(const uint8_t* q, uint8_t h) {
    __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
    idx = _mm256_mask_add_epi32(idx, (__mmask8) h, idx, _mm256_set1_epi32(256));
    alignas(32) uint32_t ix[8];
    _mm256_store_si256((__m256i*) ix, idx);
#define P64(a, b) ((long long) ((uint64_t) iq3s_grid[ix[a]] | ((uint64_t) iq3s_grid[ix[b]] << 32)))
    return _mm256_set_epi64x(P64(6, 7), P64(4, 5), P64(2, 3), P64(0, 1));
#undef P64
}

}  // namespace

// IQ3_S x Q8_K: 256-bit AVX-512VL+BW (no ZMM: the AVX-2 frequency; 1-op vpsubb ymm{k}, pack64 grid loads).
void dot_iq3_s_q8_K_bw(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* x = (const uint8_t*) vx;
    const block_q8_K* y = (const block_q8_K*) vy;
    const __m256i zero = _mm256_setzero_si256();
    __m256 accumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = x + (size_t) i * 110;
        if (i + 2 < nb) {
            _mm_prefetch((const char*) (b + 220), _MM_HINT_T0);
            _mm_prefetch((const char*) (b + 284), _MM_HINT_T0);
        }
        __m256i sumi1 = zero, sumi2 = zero;
        for (int j = 0; j < 4; ++j) {
            const __m256i g0 = iq3s_grid_ymm(b + 2 + 16 * j, b[66 + 2 * j]);
            const __m256i g1 = iq3s_grid_ymm(b + 10 + 16 * j, b[67 + 2 * j]);
            const __mmask32 m0 = _cvtu32_mask32(ld32(b + 74 + 8 * j));
            const __mmask32 m1 = _cvtu32_mask32(ld32(b + 78 + 8 * j));
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[i].qs + 64 * j));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[i].qs + 64 * j + 32));
            const __m256i ys0 = _mm256_mask_sub_epi8(y0, m0, zero, y0);
            const __m256i ys1 = _mm256_mask_sub_epi8(y1, m1, zero, y1);
            const uint8_t sb = b[106 + j];
            const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s32[sb & 15]);
            const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s32[sb >> 4]);
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(g0, ys0), sc0));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(_mm256_maddubs_epi16(g1, ys1), sc1));
        }
        const float d = h2f(ld16(b)) * y[i].d;
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = hsum_float_8(accumf);
}

// IQ2_S x Q8_K: 256-bit AVX-512VL+BW (no ZMM: the AVX-2 frequency; 1-op vpsubb ymm{k}, L1 scale table frees Port 5).
void dot_iq2_s_q8_K_bw(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* x = (const uint8_t*) vx;
    const block_q8_K* y = (const block_q8_K*) vy;
    const __m256i zero = _mm256_setzero_si256();
    __m256 accumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = x + (size_t) i * 82;
        if (i + 2 < nb) {
            _mm_prefetch((const char*) (b + 164), _MM_HINT_T0);
            _mm_prefetch((const char*) (b + 228), _MM_HINT_T0);
        }
        __m256i sumi1 = zero, sumi2 = zero;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* qs = b + 2 + 8 * j;
            const uint32_t h0 = b[66 + 2 * j], h1 = b[67 + 2 * j];
            const __m256i g0 = _mm256_set_epi64x(
                (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
            const __m256i g1 = _mm256_set_epi64x(
                (long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)]);
            const __mmask32 m0 = _cvtu32_mask32(ld32(b + 34 + 8 * j));
            const __mmask32 m1 = _cvtu32_mask32(ld32(b + 38 + 8 * j));
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[i].qs + 64 * j));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[i].qs + 64 * j + 32));
            const __m256i ys0 = _mm256_mask_sub_epi8(y0, m0, zero, y0);
            const __m256i ys1 = _mm256_mask_sub_epi8(y1, m1, zero, y1);
            const __m256i sc0 = _mm256_load_si256((const __m256i*) kSc.s16[b[74 + 2 * j]]);
            const __m256i sc1 = _mm256_load_si256((const __m256i*) kSc.s16[b[75 + 2 * j]]);
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(g0, ys0), sc0));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(_mm256_maddubs_epi16(g1, ys1), sc1));
        }
        const float d = h2f(ld16(b)) * y[i].d;
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.125f * hsum_float_8(accumf);
}

}  // namespace avx512bw

namespace {
#define ENTRY_BW(T, ACT, NAME) {avx512bw::dot_##NAME##_bw, Type::T, Type::ACT, Arith::Avx2, Isa::Avx512Bw, "avx512bw_" #NAME}
const DotKernel kTable[] = {
    ENTRY_BW(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_BW(IQ2_S, Q8_K, iq2_s_q8_K),
};
#undef ENTRY_BW
}  // namespace

DotTable avx512bw_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
