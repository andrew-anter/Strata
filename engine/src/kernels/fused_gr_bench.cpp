// src/kernels/fused_gr_bench.cpp - fused_gr_read_multi: the AMD fast kernels (STRATA_GR_FAST) against the old
// ones, bit for bit on every output (lo, rs, inject, mixed, the in-place R), and each one's time.
//
//     build/fused_gr_bench [iters] [T min] [T max] [cold sets] [arms]
// With "cold sets" > 1 it also times the read with the weights rotating over that many copies (a layer's weights are
// cold in the engine) and prints the per-stage split (norm / down / up) from the GPU stamps.  "arms" (default 7) picks
// the cold arms, interleaved over STRATA_BENCH_ROUNDS rounds (default 3): 1 the bf16 read, 2 its fast kernels, 4 the
// Q8_0 read as the card runs it, 8 / 16 the Q8_0 read with the TU106 kernels (STRATA_TU106_HC) off / on.  An arms mask
// without 1 and 2 skips the bf16 sections.  Each arm allocates only its own weight copies (a bf16 set 8.1 MB, a Q8_0
// set 4.5 MB at q4_lite): a card shared with a live server has ~150 MB free.
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace K = strata::kernels;

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Q8_0 (ggml reference rounding: d = amax / 127 as fp16, q = round(x / d)) of a row-major [rows][cols] bf16 matrix
static std::vector<uint8_t> q8_0_of_bf16(const std::vector<uint16_t>& w, size_t cols) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t b = 0; b < w.size() / 32; ++b) {
        float v[32], amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            uint32_t u = (uint32_t) w[b * 32 + i] << 16;
            std::memcpy(&v[i], &u, 4);
            amax = std::fmax(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        // fp16 of d
        uint32_t x; std::memcpy(&x, &d, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
        uint32_t m = x & 0x7fffffu;
        uint16_t h;
        if (e <= 0) h = (uint16_t) sign;   // flush denormals: weights here are far from them
        else if (e >= 31) h = (uint16_t) (sign | 0x7c00u);
        else h = (uint16_t) (sign | ((uint32_t) e << 10) | (m >> 13));
        uint8_t* o = &out[b * 34];
        std::memcpy(o, &h, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
    }
    (void) cols;
    return out;
}

int main(int argc, char** argv) {
    // the bench's contract is the default kernels' bitwise hashes; the split read (a default on a 12.0 card since 0.2.7) is another summation order
#if defined(_WIN32)
    if (std::getenv("STRATA_GR_V3") == nullptr) _putenv_s("STRATA_GR_V3", "0");
#else
    if (std::getenv("STRATA_GR_V3") == nullptr) setenv("STRATA_GR_V3", "0", 1);
#endif
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const int t_lo = argc > 2 ? std::atoi(argv[2]) : 1, t_hi = argc > 3 ? std::atoi(argv[3]) : 6;
    const int cold_sets = argc > 4 ? std::atoi(argv[4]) : 0;
    const int arms = argc > 5 ? std::atoi(argv[5]) : 7;
    const bool bf16_sections = (arms & 3) != 0;
    // the shape the kernels were compiled for (a fixed 2560 / 320 read past the q4_lite buffers: NaN and garbage times)
    constexpr auto& G = strata::core::kCompiledGeometry;
    const int N = G.n_embd, HC = G.hc, D = N * HC, LR = G.hc_lr, TM = K::kFusedGrMaxT;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    // every allocation checked: an unchecked failure leaves the pointer unset, and the first copy into it fails the
    // read's error check with "invalid argument(s)" (or "out of memory") far from the cause.  A card shared with a live
    // server frees and takes memory as it runs: a failed allocation is retried for 30 s.
    auto dmalloc = [](void** p, size_t bytes) {
        cudaError_t e = cudaSuccess;
        for (int tries = 0; tries < 60; ++tries) {
            e = cudaMalloc(p, bytes);
            if (e == cudaSuccess) return;
            cudaGetLastError();
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        size_t fr = 0, tot = 0;
        const cudaError_t em = cudaMemGetInfo(&fr, &tot);
        std::printf("fused_gr_bench: cudaMalloc of %zu bytes failed: %s (%zu MB free of %zu MB, cudaMemGetInfo %s)\n", bytes, cudaGetErrorString(e),
                    fr >> 20, tot >> 20, cudaGetErrorString(em));
        std::exit(1);
    };
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    fill(R, 1.0f); fill(bo, 0.5f); fill(inj, 1.0f); fill(wn, 0.3f);
    for (auto& x : wn) x += 1.0f;
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    dmalloc((void**) &dR, R.size() * 4);
    dmalloc((void**) &dbo, bo.size() * 4);
    dmalloc((void**) &dinj, inj.size() * 4);
    dmalloc((void**) &dwn, wn.size() * 4);
    dmalloc((void**) &dxn, (size_t) TM * D * 4);
    dmalloc((void**) &dlo, (size_t) TM * LR * 4);
    dmalloc((void**) &drs, (size_t) TM * HC * 4);
    dmalloc((void**) &dio, (size_t) TM * HC * 4);
    dmalloc((void**) &dmix, (size_t) TM * N * 4);
    // the bf16 down / up weights (8 MB at q4_lite): only the bf16 sections read them; the inject rows are the read's default
    dwd = dwu = nullptr;
    if (bf16_sections) {
        dmalloc((void**) &dwd, wd.size() * 2);
        dmalloc((void**) &dwu, wu.size() * 2);
        cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    }
    dmalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    int failures = 0;
    for (int T = t_lo; T <= (bf16_sections ? t_hi : t_lo - 1); ++T)
        for (int apply = 0; apply < 2; ++apply)
            for (int inject = 0; inject < 2; ++inject) {
                K::FusedGrArgs a[TM];
                for (int t = 0; t < T; ++t) {
                    a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
                    a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                    a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = inject ? dwi : nullptr;
                    a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                    a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
                }
                std::vector<float> out[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(dlo, 0xff, (size_t) TM * LR * 4);
                    cudaMemset(drs, 0xff, (size_t) TM * HC * 4);
                    cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
                    cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
                    K::fused_gr_set_fast(f);
                    K::fused_gr_read_multi(a, T, dxn, s);
                    cudaStreamSynchronize(s);
                    auto& o = out[f];
                    o.resize((size_t) TM * (D + LR + HC + HC + N));
                    float* p = o.data();
                    cudaMemcpy(p, dR, (size_t) TM * D * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * D;
                    cudaMemcpy(p, dlo, (size_t) TM * LR * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * LR;
                    cudaMemcpy(p, drs, (size_t) TM * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * HC;
                    cudaMemcpy(p, dio, (size_t) TM * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) TM * HC;
                    cudaMemcpy(p, dmix, (size_t) TM * N * 4, cudaMemcpyDeviceToHost);
                }
                const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
                double us[2] = {1e30, 1e30};
                for (int round = 0; round < 3; ++round)
                    for (int f = 0; f < 2; ++f) {
                        K::fused_gr_set_fast(f);
                        for (int i = 0; i < 20; ++i) K::fused_gr_read_multi(a, T, dxn, s);
                        cudaEventRecord(e0, s);
                        for (int i = 0; i < iters; ++i) K::fused_gr_read_multi(a, T, dxn, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        us[f] = std::fmin(us[f], 1e3 * ms / iters);
                    }
                unsigned long long h = 1469598103934665603ull;   // FNV-1a of the outputs: compare across runs (env switches)
                for (size_t b = 0; b < out[0].size() * 4; ++b) h = (h ^ ((const unsigned char*) out[0].data())[b]) * 1099511628211ull;
                std::printf("T %d apply %d inject %d | old %6.1f us  fast %6.1f us | %s | hash %016llx\n", T, apply, inject,
                            us[0], us[1], same ? "bitwise equal" : "DIFFERS", h);
                if (!same) ++failures;
            }
    // The Q8_0 read.  Its outputs are mixed, the in-place R, inject_out, rs and the q8_1 image of mixed (lo is a workspace
    // the read may leave unwritten): the "out" hash (FNV-1a of those) compares builds and switches bit for bit.
    const std::vector<uint8_t> qd = q8_0_of_bf16(wd, D), qu = q8_0_of_bf16(wu, LR), qi = q8_0_of_bf16(wi, D);
    uint8_t *dqd, *dqu, *dqi, *dqm;
    unsigned* dcnt;
    dmalloc((void**) &dqd, qd.size()); cudaMemcpy(dqd, qd.data(), qd.size(), cudaMemcpyHostToDevice);
    dmalloc((void**) &dqu, qu.size()); cudaMemcpy(dqu, qu.data(), qu.size(), cudaMemcpyHostToDevice);
    dmalloc((void**) &dqi, qi.size()); cudaMemcpy(dqi, qi.data(), qi.size(), cudaMemcpyHostToDevice);
    dmalloc((void**) &dqm, (size_t) TM * (N / 32) * 36);
    dmalloc((void**) &dcnt, (N / 32) * 4);
    cudaMemset(dcnt, 0, (N / 32) * 4);
    // one read of T tokens: q8 the Q8_0 weights (else the bf16 read), inj 0 no inject rows / 1 the bf16 rows (the default) /
    // 2 a Q8_0 copy (STRATA_HC_Q8_INJECT=1), qm the q8_1 image of mixed (STRATA_QFUSE).  o = lo | mixed | R | inject | rs.
    auto read_once = [&](int T, int apply, int inj, bool qm, bool q8, std::vector<float>& o, std::vector<uint8_t>& img) {
        K::FusedGrArgs a[TM];
        for (int t = 0; t < T; ++t) {
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = inj ? dwi : nullptr;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
            if (q8) { a[t].q8_down = dqd; a[t].q8_up = dqu; a[t].q8_inject = inj == 2 ? dqi : nullptr; }
            if (qm) { a[t].q8_mixed = dqm + (size_t) t * (N / 32) * 36; a[t].q8_cnt = dcnt; }
        }
        cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(drs, 0xff, (size_t) TM * HC * 4);
        cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
        cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
        cudaMemset(dqm, 0, (size_t) TM * (N / 32) * 36);
        K::fused_gr_read_multi(a, T, dxn, s);
        {   // a kernel that traps (0.1.66: __ldg on a __shared__ address in the Q8_0 Tensor Core reads, #6714) must fail the bench
            cudaError_t e = cudaStreamSynchronize(s);
            if (e == cudaSuccess) e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::printf("Q8 %s T %d apply %d inject %d: CUDA error %s\n", q8 ? "read" : "reference", T, apply, inj, cudaGetErrorString(e));
                std::printf("fused_gr_bench: %d differing\n", failures + 1);
                std::exit(1);
            }
        }
        o.resize((size_t) T * (LR + N + D + HC + HC));
        float* p = o.data();
        cudaMemcpy(p, dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost); p += (size_t) T * LR;
        cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost); p += (size_t) T * N;
        cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost); p += (size_t) T * D;
        cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) T * HC;
        cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);
        img.resize((size_t) T * (N / 32) * 36);
        cudaMemcpy(img.data(), dqm, img.size(), cudaMemcpyDeviceToHost);
    };
    auto out_hash = [&](int T, const std::vector<float>& o, const std::vector<uint8_t>& img, unsigned long long h) {
        const unsigned char* b = (const unsigned char*) (o.data() + (size_t) T * LR);   // lo excluded
        for (size_t i = 0; i < (o.size() - (size_t) T * LR) * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
        for (uint8_t x : img) h = (h ^ x) * 1099511628211ull;
        return h;
    };
    for (int T = t_lo; T <= t_hi; ++T) {
        // against the bf16 read (the default inject rows and q8_1 image): relative RMS error of lo / mixed / R / inject, and
        // the q8_1 image against mixed (needs the bf16 weights: the sections an arms mask without 1 and 2 skips)
        for (int apply = 0; bf16_sections && apply < 2; ++apply) {
            std::vector<float> o[2];
            std::vector<uint8_t> img[2];
            for (int q = 0; q < 2; ++q) read_once(T, apply, 1, true, q == 1, o[q], img[q]);
            double num = 0, den = 0, nm = 0, dm = 0;
            for (size_t i = 0; i < (size_t) T * LR; ++i) { num += std::pow(o[1][i] - o[0][i], 2); den += std::pow(o[0][i], 2); }
            for (size_t i = (size_t) T * LR; i < (size_t) T * (LR + N); ++i) { nm += std::pow(o[1][i] - o[0][i], 2); dm += std::pow(o[0][i], 2); }
            double rn = 0;   // R (apply), inject and rs must be identical or close
            for (size_t i = (size_t) T * (LR + N); i < o[0].size(); ++i) rn = std::fmax(rn, std::fabs(o[1][i] - o[0][i]));
            // q8_1 image: 36 bytes = half2 (d, sum) + 32 int8; dequantized against mixed
            double qn = 0, qd2 = 0;
            for (int t = 0; t < T; ++t) for (int g = 0; g < N / 32; ++g) {
                const uint8_t* b = &img[1][((size_t) t * (N / 32) + g) * 36];
                uint16_t h; std::memcpy(&h, b, 2);
                const uint32_t sg = (h >> 15) & 1, ex = (h >> 10) & 31, mn = h & 1023;
                const float d = (ex ? std::ldexp(1.0f + mn / 1024.0f, (int) ex - 15) : std::ldexp(mn / 1024.0f, -14)) * (sg ? -1.f : 1.f);
                for (int j = 0; j < 32; ++j) {
                    const float ref = o[1][(size_t) T * LR + (size_t) t * N + g * 32 + j];
                    qn += std::pow(d * (int8_t) b[4 + j] - ref, 2); qd2 += ref * ref;
                }
            }
            std::printf("Q8 vs bf16 T %d apply %d | rel rms lo %.4f mixed %.4f | max |dR,dinject,drs| %.3g | q8_1 image vs mixed rel rms %.4f\n", T, apply,
                        std::sqrt(num / den), std::sqrt(nm / dm), rn, std::sqrt(qn / qd2));
            if (!(std::sqrt(num / den) < 0.01) || !(std::sqrt(nm / dm) < 0.01)) {   // 8-bit rounding is ~0.002; a wrong read is order 1
                std::printf("Q8 vs bf16 T %d apply %d: error too large\n", T, apply);
                ++failures;
            }
        }
        // the Q8_0 read, every input combination: apply x inject none / bf16 / Q8_0 x q8_1 image off / on, as the plain kernels
        // compute it and as the TU106 kernels (STRATA_TU106_HC) do: one hash each (compare across builds and STRATA_* switches),
        // and the two outputs byte for byte
        unsigned long long h[2] = {1469598103934665603ull, 1469598103934665603ull};
        bool same = true;
        for (int apply = 0; apply < 2; ++apply)
            for (int inj = 0; inj < 3; ++inj)
                for (int qm = 0; qm < 2; ++qm) {
                    std::vector<float> o[2];
                    std::vector<uint8_t> img[2];
                    for (int tu = 0; tu < 2; ++tu) {
                        K::fused_gr_set_tu106(tu);
                        read_once(T, apply, inj, qm == 1, true, o[tu], img[tu]);
                        h[tu] = out_hash(T, o[tu], img[tu], h[tu]);
                    }
                    // the outputs are lo (excluded) | mixed | R | inject | rs: name the first differing value's array
                    const float* a = o[0].data() + (size_t) T * LR;
                    const float* b = o[1].data() + (size_t) T * LR;
                    const size_t nf = o[0].size() - (size_t) T * LR;
                    size_t f = 0, fi = 0;
                    while (f < nf && std::memcmp(a + f, b + f, 4) == 0) ++f;
                    while (fi < img[0].size() && img[0][fi] == img[1][fi]) ++fi;
                    if (f < nf || fi < img[0].size()) {
                        same = false;
                        const char* const an[4] = {"mixed", "R", "inject_out", "rs"};
                        const size_t n[4] = {(size_t) T * N, (size_t) T * D, (size_t) T * HC, (size_t) T * HC};
                        if (f < nf) {
                            int ar = 0;
                            while (f >= n[ar]) f -= n[ar++];
                            std::printf("Q8 out T %d apply %d inject %d image %d: DIFFERS in %s value %zu: plain %.9g tu106 %.9g\n", T, apply, inj, qm, an[ar], f, a[f], b[f]);
                        }
                        if (fi < img[0].size())
                            std::printf("Q8 out T %d apply %d inject %d image %d: DIFFERS in the q8_1 image byte %zu: plain %u tu106 %u\n", T, apply, inj, qm, fi,
                                        img[0][fi], img[1][fi]);
                    }
                }
        K::fused_gr_set_tu106(-1);
        if (!same) ++failures;
        std::printf("Q8 out T %d | 12 reads (apply x inject none/bf16/q8 x q8_1 image off/on) | plain %016llx | tu106 %016llx | %s\n", T, h[0], h[1],
                    same ? "bitwise equal" : "DIFFERS");
    }
    if (cold_sets > 1) {
        // the engine reads a different layer's weights every time: rotate over `cold_sets` copies, the arms interleaved
        // (a round runs every arm once, each round in another order)
        const char* re = std::getenv("STRATA_BENCH_ROUNDS");
        const int rounds = std::max(1, re != nullptr ? std::atoi(re) : 3);
        const bool with_q = std::getenv("STRATA_BENCH_QMIXED") != nullptr;   // the q8_1 image of mixed (STRATA_QFUSE)
        // STRATA_BENCH_HOT=down / up: that matrix always from set 0 (in the 4 MB L2 after its last read), the other one
        // rotating: the kernel's time without its weights' DRAM traffic
        const char* hot = std::getenv("STRATA_BENCH_HOT");
        const bool hot_d = hot != nullptr && std::strcmp(hot, "down") == 0, hot_u = hot != nullptr && std::strcmp(hot, "up") == 0;
        const char* we = std::getenv("STRATA_BENCH_WARM");
        const int warm = we != nullptr ? std::atoi(we) : 2000;
        static const char* const names[5] = {"bf16", "bf16 fast", "q8", "q8 tu106=0", "q8 tu106=1"};
        unsigned long long* dst;
        dmalloc((void**) &dst, (size_t) iters * 4 * 8);
        std::vector<unsigned long long> hst((size_t) iters * 4);
        {   // references for the cold numbers, back to back: plain streaming through a down matrix's bytes.  `ca` is
            // a Q8_0 matrix (2.2 MB), `cc` its bf16 rows (4.5 MB)
            void *ca = nullptr, *cb = nullptr, *cc = nullptr;
            dmalloc(&ca, qd.size());
            dmalloc(&cb, qd.size());
            dmalloc(&cc, 2 * qd.size());
            cudaMemcpy(ca, qd.data(), qd.size(), cudaMemcpyHostToDevice);
            auto timed = [&](const char* what, double mb, auto&& op) {
                for (int i = 0; i < 50; ++i) op();
                cudaEventRecord(e0, s);
                for (int i = 0; i < 300; ++i) op();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("reference: %-52s %6.2f us each (%4.0f GB/s)\n", what, 1e3 * ms / 300, mb / (ms / 300));
            };
            timed("2.2 MB device-to-device copy (read + written)", 2.0 * qd.size() / 1048576.0,
                  [&] { cudaMemcpyAsync(cb, ca, qd.size(), cudaMemcpyDeviceToDevice, s); });
            timed("fused_gr_dequant_q8_0 (2.2 MB read, 4.5 MB written)", 3.0 * qd.size() / 1048576.0,
                  [&] { K::fused_gr_dequant_q8_0((const uint8_t*) ca, (uint16_t*) cc, (int64_t) qd.size() / 34, s); });
            timed("fused_gr_quantize_q8_0 (4.5 MB read, 2.2 MB written)", 3.0 * qd.size() / 1048576.0,
                  [&] { K::fused_gr_quantize_q8_0((const uint16_t*) cc, (uint8_t*) cb, (int64_t) qd.size() / 34, s); });
            cudaFree(ca);
            cudaFree(cb);
            cudaFree(cc);
        }
        {   // the engine's profile (STRATA_VERIFY_PROFILE) times a stage from one stamp kernel to the next: what an empty
            // stage costs (stream launches here; the engine replays its windows as graphs)
            for (int i = 0; i < 200; ++i) K::gpu_stamp(dst, 0, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 1000; ++i) K::gpu_stamp(dst, 0, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("stamp kernel back to back with the next: %.2f us each (an empty profiled stage)\n", 1e3 * ms / 1000);
        }
        for (int phase = 0; phase < 2; ++phase) {   // the bf16 arms, then the Q8_0 arms: each with its own copies only
            std::vector<int> am;
            for (int f = 0; f < 5; ++f)
                if (((arms >> f) & 1) && (f >= 2) == (phase == 1)) am.push_back(f);
            if (am.empty()) continue;
            std::vector<void*> mem;
            auto copy = [&](const void* src, size_t bytes) {
                void* p;
                dmalloc(&p, bytes);
                cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
                mem.push_back(p);
                return p;
            };
            std::vector<K::FusedGrArgs> w(cold_sets);   // each set's weights
            for (int c = 0; c < cold_sets; ++c) {
                w[c].w_norm = (const float*) copy(wn.data(), wn.size() * 4);
                w[c].w_inject = (const uint16_t*) copy(wi.data(), wi.size() * 2);
                if (phase == 0) {
                    w[c].w_down = (const uint16_t*) copy(wd.data(), wd.size() * 2);
                    w[c].w_up = (const uint16_t*) copy(wu.data(), wu.size() * 2);
                } else {
                    w[c].q8_down = (const uint8_t*) copy(qd.data(), qd.size());
                    w[c].q8_up = (const uint8_t*) copy(qu.data(), qu.size());
                }
            }
            std::vector<K::FusedGrArgs> as((size_t) cold_sets * TM);
            for (int T = t_lo; T <= t_hi; ++T) {
                std::vector<double> sn[5], sd[5], su[5], ev[5];
                for (int r = 0; r < rounds; ++r)
                    for (size_t j = 0; j < am.size(); ++j) {
                        const int f = am[(j + (size_t) r) % am.size()];
                        K::fused_gr_set_fast(f == 1);
                        K::fused_gr_set_tu106(f == 3 ? 0 : f == 4 ? 1 : -1);
                        for (int c = 0; c < cold_sets; ++c)
                            for (int t = 0; t < T; ++t) {
                                K::FusedGrArgs& a = as[(size_t) c * TM + t];
                                a = w[c];
                                a.R = dR + (size_t) t * D; a.R_out = dR + (size_t) t * D; a.apply = 1;
                                a.bo_prev = dbo + (size_t) t * N; a.inj_prev = dinj + (size_t) t * HC;
                                if (with_q) { a.q8_mixed = dqm + (size_t) t * (N / 32) * 36; a.q8_cnt = dcnt; }
                                a.lo = dlo + (size_t) t * LR; a.rs = drs + (size_t) t * HC;
                                a.inject_out = dio + (size_t) t * HC; a.mixed = dmix + (size_t) t * N;
                            }
                        if (phase == 1 && hot_d)
                            for (int c = 0; c < cold_sets; ++c) for (int t = 0; t < T; ++t) as[(size_t) c * TM + t].q8_down = w[0].q8_down;
                        if (phase == 1 && hot_u)
                            for (int c = 0; c < cold_sets; ++c) for (int t = 0; t < T; ++t) as[(size_t) c * TM + t].q8_up = w[0].q8_up;
                        // the card idles at a low clock between bursts: this arm's read for STRATA_BENCH_WARM launches (~60 ms)
                        // before anything is timed
                        for (int i = 0; i < warm; ++i) K::fused_gr_read_multi(&as[(size_t) (i % cold_sets) * TM], T, dxn, s);
                        for (int i = 0; i < iters; ++i) {
                            K::gpu_stamp(dst, i * 4, s);
                            K::fused_gr_read_multi(&as[(size_t) (i % cold_sets) * TM], T, dxn, s, dst, i * 4 + 1);
                            K::gpu_stamp(dst, i * 4 + 3, s);
                        }
                        cudaEventRecord(e0, s);
                        for (int i = 0; i < iters; ++i) K::fused_gr_read_multi(&as[(size_t) (i % cold_sets) * TM], T, dxn, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        ev[f].push_back(1e3 * ms / iters);
                        cudaMemcpy(hst.data(), dst, hst.size() * 8, cudaMemcpyDeviceToHost);
                        // stamps of a read: 0 before it, 1 before the down kernel, 2 after it, 3 after the read (a stamp kernel
                        // between each; the bf16 read stamps 1 after its norm kernel)
                        for (int i = 1; i < iters; ++i) {
                            const unsigned long long* p = &hst[(size_t) i * 4];
                            sn[f].push_back((double) (p[1] - p[0]) / 1e3);
                            sd[f].push_back((double) (p[2] - p[1]) / 1e3);
                            su[f].push_back((double) (p[3] - p[2]) / 1e3);
                        }
                    }
                auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
                for (int f : am) {
                    std::sort(ev[f].begin(), ev[f].end());
                    char pre[96];
                    if (phase == 1)   // the Q8_0 read: 0 -> 1 is the empty gap before its down kernel, 1 -> 2 the down kernel, 2 -> 3 the up kernel
                        std::snprintf(pre, sizeof pre, "stamps median: down %5.1f up %5.1f us (the kernels, a stamp kernel after each)", med(sd[f]), med(su[f]));
                    else
                        std::snprintf(pre, sizeof pre, "stamps median: norm %5.1f down %5.1f up %5.1f us (incl. a stamp kernel each)", med(sn[f]), med(sd[f]), med(su[f]));
                    std::printf("COLD(%d sets) %-10s T %d | read %6.1f us (events, median of %d rounds, min %5.1f max %5.1f) | %s\n",
                                cold_sets, names[f], T, med(ev[f]), rounds, ev[f].front(), ev[f].back(), pre);
                }
            }
            K::fused_gr_set_fast(-1);
            K::fused_gr_set_tu106(-1);
            for (void* p : mem) cudaFree(p);
        }
    }
    std::printf("fused_gr_bench: %d differing\n", failures);
    return failures ? 1 : 0;
}
