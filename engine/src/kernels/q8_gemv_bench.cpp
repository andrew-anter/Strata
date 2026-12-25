// src/kernels/q8_gemv_bench.cpp - the dense GEMVs of a decode verify window at the compiled q4_lite shapes, from the model
// file itself: every dense projection of the trunk by its type in the file (GDN qkv 2048->8192, gate (z) 2048->4096,
// ssm_out 4096->2048; QSA q|gate 2048->8192, k / v 2048->512 (BF16 in the file, served as Q8_0), attn_output 4096->2048;
// the Q8_0 shared expert), the activation quantizations, and a row slice of the Q6_K head, 1..4 columns (a verify
// window's tokens), through the calls verify.cpp makes (quant_in, then mm: native_mmvq_il where it is supported, else
// native_mmvq; shared_expert_multi), against the card's memory bandwidth.  Each timed call reads another layer's matrix
// (or another copy) so the weights come from DRAM, as a layer's call does; the calls of one arm are captured in a CUDA
// graph (the window is one) and the arms are interleaved round after round in this one process (median and min).
//
//     build/q8_gemv_bench --gguf PATH [--cols 1,2,3,4] [--rounds N] [--only SUBSTR] [--sweep] [--head-rows N] [--bw GB/s]
//
// --sweep adds the existing variants of every call: the interleaved kernels at 1 / 2 / 4 rows a warp x the P1/P2
// variants (STRATA_MMVQ_IL_PF 0, 2-6; one column reads the plain blocks) and dense_i8_tc_mmvq (the int8 tensor-core
// path, other sums).  Every arm's output is compared with the engine call's, bitwise, and a non-bitwise one with an fp64
// host reference (the dequantized weights times the dequantized q8_1 activations): error relative to the reference's rms.
// The head is a slice of --head-rows rows of output.weight (default 49152, 83 MB: the whole 417 MB matrix does not fit
// beside a live server); its per-call time scales with the rows, so the "full" column scales it to 248320.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
constexpr int kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kIQ4_XS = 23, kBF16 = 30, kF32 = 0;
constexpr int kVocab = 248320;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    size_t from = 0;
    for (;;) {
        const size_t c = s.find(',', from);
        v.push_back(std::atoi(s.substr(from, c == std::string::npos ? std::string::npos : c - from).c_str()));
        if (c == std::string::npos) break;
        from = c + 1;
    }
    return v;
}
const char* type_name(int t) {
    switch (t) {
    case kQ8_0: return "Q8_0";
    case kQ4_K: return "Q4_K";
    case kQ5_K: return "Q5_K";
    case kQ6_K: return "Q6_K";
    case kIQ4_XS: return "IQ4_XS";
    default: return "?";
    }
}
float h2f(uint16_t h) { __half x; std::memcpy(&x, &h, 2); return __half2float(x); }
uint16_t f2h(float f) { const __half x = __float2half_rn(f); uint16_t h; std::memcpy(&h, &x, 2); return h; }
float bf2f(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf(float f) {   // round to nearest even (the pack's conversion)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// ---- host dequantization (ggml's reference layouts), for the fp64 reference of a non-bitwise arm ----
const int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// one row of n_in values
void dequant_row(int type, const uint8_t* row, int n_in, double* y) {
    if (type == kQ8_0) {
        for (int b = 0; b < n_in / 32; ++b, row += 34) {
            const double d = h2f(uint16_t(row[0] | row[1] << 8));
            for (int k = 0; k < 32; ++k) y[32 * b + k] = d * (int8_t) row[2 + k];
        }
        return;
    }
    for (int b = 0; b < n_in / 256; ++b) {
        double* o = y + 256 * b;
        if (type == kQ4_K || type == kQ5_K) {
            const int bytes = type == kQ4_K ? 144 : 176;
            const uint8_t* p = row + (size_t) b * bytes;
            const double d = h2f(uint16_t(p[0] | p[1] << 8)), dmin = h2f(uint16_t(p[2] | p[3] << 8));
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;                              // Q5_K only
            const uint8_t* ql = p + (type == kQ4_K ? 16 : 48);
            for (int i = 0; i < 4; ++i) {
                int s1, m1, s2, m2;
                scale_min_k4(2 * i, sc, s1, m1);
                scale_min_k4(2 * i + 1, sc, s2, m2);
                for (int l = 0; l < 32; ++l) {
                    int q1 = ql[32 * i + l] & 0xF, q2 = ql[32 * i + l] >> 4;
                    if (type == kQ5_K) {
                        q1 += (qh[l] >> (2 * i)) & 1 ? 16 : 0;
                        q2 += (qh[l] >> (2 * i + 1)) & 1 ? 16 : 0;
                    }
                    o[64 * i + l] = d * s1 * q1 - dmin * m1;
                    o[64 * i + 32 + l] = d * s2 * q2 - dmin * m2;
                }
            }
        } else if (type == kQ6_K) {
            const uint8_t* p = row + (size_t) b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*) (p + 192);
            const double d = h2f(uint16_t(p[208] | p[209] << 8));
            for (int n = 0; n < 2; ++n) {
                const uint8_t* l0 = ql + 64 * n;
                const uint8_t* h0 = qh + 32 * n;
                const int8_t* s = sc + 8 * n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = ((l0[l] & 0xF) | (((h0[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = ((l0[l + 32] & 0xF) | (((h0[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = ((l0[l] >> 4) | (((h0[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = ((l0[l + 32] >> 4) | (((h0[l] >> 6) & 3) << 4)) - 32;
                    o[128 * n + l] = d * s[is] * q1;
                    o[128 * n + l + 32] = d * s[is + 2] * q2;
                    o[128 * n + l + 64] = d * s[is + 4] * q3;
                    o[128 * n + l + 96] = d * s[is + 6] * q4;
                }
            }
        } else if (type == kIQ4_XS) {
            const uint8_t* p = row + (size_t) b * 136;
            const double d = h2f(uint16_t(p[0] | p[1] << 8));
            const int sh = p[2] | p[3] << 8;
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
                const double dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    o[32 * ib + j] = dl * kIq4nl[qs[16 * ib + j] & 0xf];
                    o[32 * ib + j + 16] = dl * kIq4nl[qs[16 * ib + j] >> 4];
                }
            }
        }
    }
}
size_t row_bytes(int type, int n_in) { return K::native_mmvq_weight_bytes(type, n_in, 1); }

// ggml's quantize_row_q8_0_ref: the engine's BF16 -> Q8_0 serving of attn_k / attn_v (native_dense.cpp q8_0_of_bf16)
std::vector<uint8_t> q8_0_of(const std::vector<float>& x) {
    std::vector<uint8_t> out(x.size() / 32 * 34);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[32 * b + k]));
        const float d = amax / 127.f, id = d != 0 ? 1.f / d : 0.f;
        const uint16_t h = f2h(d);
        out[34 * b] = uint8_t(h & 0xff);
        out[34 * b + 1] = uint8_t(h >> 8);
        for (int k = 0; k < 32; ++k) out[34 * b + 2 + k] = uint8_t(int8_t(std::lround(x[32 * b + k] * id)));
    }
    return out;
}

struct Opt {
    std::string gguf, only;
    std::vector<int> cols = {1, 2, 3, 4};
    int rounds = 7, head_rows = 16384;
    bool sweep = false, tu106_sweep = false;
    double bw = 448.0;
};
Opt g_opt;

// one weight set: the device copies a timed loop rotates through (distinct layers where the file has enough)
struct Weights {
    int type = 0, n_in = 0, n_out = 0;
    size_t bytes = 0;
    std::vector<void*> dev;
    std::vector<std::vector<uint8_t>> host;   // the first copy's bytes (fp64 reference)
    ~Weights() { for (void* p : dev) cudaFree(p); }
};
// upload `blobs` (each one matrix), repeated until the copies hold at least min_bytes (8x the 4 MB L2), at least
// min_copies of them
void upload(Weights& w, const std::vector<std::vector<uint8_t>>& blobs, size_t min_bytes = (size_t) 20 << 20,
            size_t max_bytes = (size_t) 36 << 20, size_t min_copies = 2) {
    w.bytes = blobs.front().size();
    w.host.push_back(blobs.front());
    size_t total = 0;
    for (size_t i = 0; (total < min_bytes || w.dev.size() < min_copies) && total + w.bytes <= std::max(max_bytes, w.bytes); ++i) {
        void* p = nullptr;
        ck(cudaMalloc(&p, w.bytes), "malloc w");
        ck(cudaMemcpy(p, blobs[i % blobs.size()].data(), w.bytes, cudaMemcpyHostToDevice), "copy w");
        w.dev.push_back(p);
        total += w.bytes;
    }
}

struct Arm {
    std::string name;
    std::function<void(int copy, float* y, cudaStream_t s)> run;
};
bool g_declined = false;   // an arm's entry point launched nothing (it is dropped from the timing)
struct ArmResult { double med = 0, mn = 0; std::string bits; };

// the arms' timings, interleaved: per round each arm's graph (`calls` launches over the rotated copies) once
std::vector<ArmResult> time_arms(const std::vector<Arm>& arms, int copies, float* y, cudaStream_t s, int calls) {
    std::vector<cudaGraphExec_t> ex(arms.size());
    for (size_t a = 0; a < arms.size(); ++a) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
        for (int i = 0; i < calls; ++i) arms[a].run(i % copies, y, s);
        ck(cudaStreamEndCapture(s, &g), "end capture");
        ck(cudaGraphInstantiate(&ex[a], g, 0), "instantiate");
        cudaGraphDestroy(g);
        ck(cudaGraphLaunch(ex[a], s), "warm");
    }
    ck(cudaStreamSynchronize(s), "warm sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<std::vector<double>> t(arms.size());
    for (int r = 0; r < g_opt.rounds; ++r)
        for (size_t a = 0; a < arms.size(); ++a) {
            cudaEventRecord(e0, s);
            cudaGraphLaunch(ex[a], s);
            cudaEventRecord(e1, s);
            ck(cudaEventSynchronize(e1), "timed sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            t[a].push_back(1000.0 * ms / calls);
        }
    std::vector<ArmResult> out(arms.size());
    for (size_t a = 0; a < arms.size(); ++a) {
        std::sort(t[a].begin(), t[a].end());
        out[a].med = t[a][t[a].size() / 2];
        out[a].mn = t[a].front();
        cudaGraphExecDestroy(ex[a]);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return out;
}

// the fp64 reference of y = W x for the first copy (dequantized weights, dequantized q8_1 columns)
std::vector<double> reference(const Weights& w, const std::vector<uint8_t>& xq, int T) {
    const int nb = w.n_in / 32;
    std::vector<double> xd((size_t) T * w.n_in);
    for (int c = 0; c < T; ++c)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = xq.data() + ((size_t) c * nb + b) * 36;
            const double d = h2f(uint16_t(blk[0] | blk[1] << 8));
            for (int k = 0; k < 32; ++k) xd[(size_t) c * w.n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    std::vector<double> y((size_t) T * w.n_out), row(w.n_in);
    const size_t rb = row_bytes(w.type, w.n_in);
    for (int r = 0; r < w.n_out; ++r) {
        dequant_row(w.type, w.host[0].data() + (size_t) r * rb, w.n_in, row.data());
        for (int c = 0; c < T; ++c) {
            double acc = 0;
            const double* xc = xd.data() + (size_t) c * w.n_in;
            for (int k = 0; k < w.n_in; ++k) acc += row[k] * xc[k];
            y[(size_t) c * w.n_out + r] = acc;
        }
    }
    return y;
}
// "bitwise" or the error against the fp64 reference, relative to its rms: max / rms of |y - ref|
std::string compare(const std::vector<float>& y, const std::vector<float>& yref, const std::vector<double>* ref64) {
    size_t diff = 0;
    for (size_t i = 0; i < y.size(); ++i) diff += std::memcmp(&y[i], &yref[i], 4) != 0;
    if (diff == 0) return "bitwise";
    char buf[160];
    if (ref64 == nullptr) {
        std::snprintf(buf, sizeof buf, "%zu of %zu differ", diff, y.size());
        return buf;
    }
    auto err = [&](const std::vector<float>& v, double& mx, double& rms) {
        double s2 = 0, r2 = 0;
        mx = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            const double e = std::fabs((double) v[i] - (*ref64)[i]);
            mx = std::max(mx, e);
            s2 += e * e;
            r2 += (*ref64)[i] * (*ref64)[i];
        }
        const double ref_rms = std::sqrt(r2 / v.size());
        mx /= ref_rms;
        rms = std::sqrt(s2 / v.size()) / ref_rms;
    };
    double mx, rms, mx0, rms0;
    err(y, mx, rms);
    err(yref, mx0, rms0);
    std::snprintf(buf, sizeof buf, "%zu/%zu differ; vs fp64 max %.2e rms %.2e (engine max %.2e rms %.2e)", diff, y.size(), mx,
                  rms, mx0, rms0);
    return buf;
}

void print_row(const std::string& what, int T, const std::string& arm, const ArmResult& r, double bytes, double scale = 1.0) {
    const double gbs = bytes / (r.med * 1e3);
    std::printf("  %-30s T=%d %-22s %9.2f us (min %9.2f) %7.1f GB/s %5.1f%%", what.c_str(), T, arm.c_str(), r.med * scale,
                r.mn * scale, gbs, 100.0 * gbs / g_opt.bw);
    std::printf("  %s\n", r.bits.c_str());
}

// the GEMV arms of a dense projection at T columns: old (TU106 switches =0), new (switches =1), then optional sweeps
std::vector<Arm> gemv_arms(const Weights& w, int T, const void* xq, const void* xil) {
    std::vector<Arm> arms;
    const int type = w.type, n_in = w.n_in, n_out = w.n_out;
    const auto& dev = w.dev;
    const bool is_head = (type == kQ6_K && n_out >= 16384);
    auto run_mode = [=, &dev](int dm, int hm, int c, float* y, cudaStream_t s) {
        K::native_mmvq_il_tune(0);
        K::native_mmvq_il_pf(-1);
        K::native_mmvq_set_tu106_dense(dm);
        K::native_mmvq_set_tu106_head(hm);
        if (K::native_mmvq_il_supported(type, T, n_out)) K::native_mmvq_il(type, dev[c], xq, xil, y, n_in, n_out, T, s);
        else K::native_mmvq(type, dev[c], xq, y, n_in, n_out, T, s);
        K::native_mmvq_set_tu106_dense(-1);
        K::native_mmvq_set_tu106_head(-1);
    };
    arms.push_back({"old (sm75 default)", [=](int c, float* y, cudaStream_t s) { run_mode(0, 0, c, y, s); }});
    arms.push_back({"new (tu106)", [=](int c, float* y, cudaStream_t s) { run_mode(1, 1, c, y, s); }});
    if (!g_opt.sweep) return arms;
    if (type != kQ8_0) {
        for (int r : {1, 2, 4})
            for (int pf : {0, 2, 3, 4, 5, 6}) {
                char nm[32];
                std::snprintf(nm, sizeof nm, "il r%d pf%d", r, pf);
                arms.push_back({nm, [=, &dev](int c, float* y, cudaStream_t s) {
                    K::native_mmvq_set_tu106_dense(0);
                    K::native_mmvq_set_tu106_head(0);
                    K::native_mmvq_il_tune(r);
                    K::native_mmvq_il_pf(pf);
                    K::native_mmvq_il(type, dev[c], xq, T >= 2 ? xil : xq, y, n_in, n_out, T, s);
                    K::native_mmvq_il_tune(0);
                    K::native_mmvq_il_pf(-1);
                    K::native_mmvq_set_tu106_dense(-1);
                    K::native_mmvq_set_tu106_head(-1);
                }});
            }
        arms.push_back({"multi (no il)", [=, &dev](int c, float* y, cudaStream_t s) {
            K::native_mmvq_set_tu106_dense(0);
            K::native_mmvq_set_tu106_head(0);
            K::native_mmvq(type, dev[c], xq, y, n_in, n_out, T, s);
            K::native_mmvq_set_tu106_dense(-1);
            K::native_mmvq_set_tu106_head(-1);
        }});
    }
    arms.push_back({"i8tc", [=, &dev](int c, float* y, cudaStream_t s) {
        if (!K::dense_i8_tc_mmvq(type, dev[c], xq, y, n_in, n_out, T, s)) g_declined = true;
    }});
    return arms;
}

// one dense projection case: per T the engine's quantization once, then every arm timed and checked
void run_gemv(const std::string& what, Weights& w, cudaStream_t s, double scale_rows = 1.0) {
    const double bytes = (double) w.bytes;
    std::printf("\n%s: %s %dx%d, %.2f MB, %zu copies\n", what.c_str(), type_name(w.type), w.n_in, w.n_out, bytes / 1e6,
                w.dev.size());
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int maxc = *std::max_element(g_opt.cols.begin(), g_opt.cols.end());
    float *x = nullptr, *y = nullptr, *yt = nullptr;
    void *xq = nullptr, *xil = nullptr;
    ck(cudaMalloc(&x, (size_t) w.n_in * maxc * 4), "x");
    ck(cudaMalloc(&xq, K::native_q8_1_bytes(w.n_in, maxc)), "xq");
    ck(cudaMalloc(&xil, K::native_q8_1_il_bytes(w.n_in, std::max(2, maxc))), "xil");
    ck(cudaMalloc(&y, (size_t) w.n_out * maxc * 4), "y");
    ck(cudaMalloc(&yt, (size_t) w.n_out * maxc * 4), "yt");
    for (int T : g_opt.cols) {
        std::vector<float> xh((size_t) w.n_in * T);
        for (auto& v : xh) v = nd(rng);
        ck(cudaMemcpyAsync(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice, s), "x copy");
        if (T >= 2 && T <= 4) K::native_quantize_q8_1_il(x, xq, xil, w.n_in, T, s);   // verify's quant_in on Turing
        else K::native_quantize_q8_1(x, xq, w.n_in, T, s);
        ck(cudaStreamSynchronize(s), "quant");
        std::vector<Arm> arms = gemv_arms(w, T, xq, xil);
        // bits: each arm on the first copy against the engine's output
        std::vector<float> yref((size_t) w.n_out * T), ya(yref.size());
        std::vector<uint8_t> xqh(K::native_q8_1_bytes(w.n_in, T));
        ck(cudaMemcpy(xqh.data(), xq, xqh.size(), cudaMemcpyDeviceToHost), "xq read");
        std::vector<double> ref64;
        bool have64 = false;
        std::vector<std::string> bits(arms.size());
        for (size_t a = 0; a < arms.size(); ++a) {
            ck(cudaMemsetAsync(yt, 0xff, yref.size() * 4, s), "memset");
            g_declined = false;
            arms[a].run(0, yt, s);
            ck(cudaStreamSynchronize(s), "arm");
            if (g_declined) {
                std::printf("  %-30s T=%d %-22s declined (launched nothing)\n", what.c_str(), T, arms[a].name.c_str());
                arms.erase(arms.begin() + (long) a);
                bits.erase(bits.begin() + (long) a);
                --a;
                continue;
            }
            ck(cudaMemcpy(a == 0 ? yref.data() : ya.data(), yt, yref.size() * 4, cudaMemcpyDeviceToHost), "y read");
            if (a == 0) { bits[a] = "(reference)"; continue; }
            bits[a] = compare(ya, yref, nullptr);
            if (bits[a] != "bitwise") {
                if (!have64) { ref64 = reference(w, xqh, T); have64 = true; }
                bits[a] = compare(ya, yref, &ref64);
            }
        }
        const int calls = std::max<int>(24, (int) w.dev.size() * ((24 + (int) w.dev.size() - 1) / (int) w.dev.size()));
        std::vector<ArmResult> r = time_arms(arms, (int) w.dev.size(), y, s, calls);
        for (size_t a = 0; a < arms.size(); ++a) {
            r[a].bits = bits[a];
            print_row(what, T, arms[a].name, r[a], bytes, scale_rows);
        }
    }
    cudaFree(x); cudaFree(xq); cudaFree(xil); cudaFree(y); cudaFree(yt);
}

// the activation quantizations verify makes (quant_in): one column the plain blocks, 2-4 also the interleaved copy
void run_quant(int n_in, cudaStream_t s) {
    std::printf("\nact quant %d (verify quant_in)\n", n_in);
    const int maxc = *std::max_element(g_opt.cols.begin(), g_opt.cols.end());
    float* x = nullptr;
    void *xq = nullptr, *xil = nullptr;
    ck(cudaMalloc(&x, (size_t) n_in * maxc * 4), "x");
    ck(cudaMemsetAsync(x, 0, (size_t) n_in * maxc * 4, s), "x0");
    ck(cudaMalloc(&xq, K::native_q8_1_bytes(n_in, maxc)), "xq");
    ck(cudaMalloc(&xil, K::native_q8_1_il_bytes(n_in, std::max(2, maxc))), "xil");
    for (int T : g_opt.cols) {
        std::vector<Arm> arms;
        arms.push_back({"engine", [=](int, float*, cudaStream_t st) {
            if (T >= 2 && T <= 4) K::native_quantize_q8_1_il(x, xq, xil, n_in, T, st);
            else K::native_quantize_q8_1(x, xq, n_in, T, st);
        }});
        std::vector<ArmResult> r = time_arms(arms, 1, nullptr, s, 24);
        for (size_t a = 0; a < arms.size(); ++a) print_row("act quant " + std::to_string(n_in), T, arms[a].name, r[a], 0);
    }
    cudaFree(x); cudaFree(xq); cudaFree(xil);
}

// the shared expert, as verify calls it (shared_expert_multi: q8_1 of x, gate, up, swiglu + q8_1, down, the bf16 gate)
void run_shared(const strata::GgufFile& f, cudaStream_t s) {
    std::vector<int> layers;
    for (int l = 0; l < 40; ++l) layers.push_back(l);
    const int n_embd = 2048, n_ff = 512;
    struct Layer { void *g, *u, *d; uint16_t* gi; };
    std::vector<Layer> L;
    size_t total = 0;
    for (int l : layers) {
        if (total >= ((size_t) 20 << 20)) break;
        Layer x{};
        auto up = [&](const char* nm, void** p) {
            const strata::TensorInfo* t = f.find("blk." + std::to_string(l) + "." + nm);
            if (t == nullptr || t->type != kQ8_0) { std::fprintf(stderr, "shared: %s missing or not Q8_0\n", nm); std::exit(1); }
            const size_t b = t->elements() / 32 * 34;
            ck(cudaMalloc(p, b), "malloc shared");
            ck(cudaMemcpy(*p, f.tensor_data(*t), b, cudaMemcpyHostToDevice), "copy shared");
            total += b;
        };
        up("ffn_gate_shexp.weight", &x.g);
        up("ffn_up_shexp.weight", &x.u);
        up("ffn_down_shexp.weight", &x.d);
        const strata::TensorInfo* gi = f.find("blk." + std::to_string(l) + ".ffn_gate_inp_shexp.weight");
        std::vector<uint16_t> gb(n_embd);
        const float* gf = (const float*) f.tensor_data(*gi);
        for (int i = 0; i < n_embd; ++i) gb[i] = f2bf(gf[i]);   // the pack holds it as bf16
        ck(cudaMalloc((void**) &x.gi, n_embd * 2), "malloc gi");
        ck(cudaMemcpy(x.gi, gb.data(), n_embd * 2, cudaMemcpyHostToDevice), "copy gi");
        L.push_back(x);
    }
    const double bytes = 3.0 * n_embd / 32 * 34 * n_ff;
    std::printf("\nshared expert (Q8_0 2048->512 x2, 512->2048; %.2f MB a layer, %zu layers rotated)\n", bytes / 1e6, L.size());
    const int maxc = *std::max_element(g_opt.cols.begin(), g_opt.cols.end());
    float *x = nullptr, *gate = nullptr, *upb = nullptr, *g = nullptr, *out = nullptr;
    void *xq = nullptr, *xil = nullptr;
    ck(cudaMalloc(&x, (size_t) n_embd * maxc * 4), "x");
    ck(cudaMalloc(&gate, (size_t) n_ff * maxc * 4), "gate");
    ck(cudaMalloc(&upb, (size_t) n_ff * maxc * 4), "up");
    ck(cudaMalloc(&g, 64 * 4), "g");
    ck(cudaMalloc(&out, (size_t) n_embd * maxc * 4), "out");
    ck(cudaMalloc(&xq, K::native_q8_1_bytes(n_embd, maxc)), "xq");
    ck(cudaMalloc(&xil, K::native_q8_1_il_bytes(n_embd, std::max(2, maxc))), "xil");
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int T : g_opt.cols) {
        std::vector<float> xh((size_t) n_embd * T);
        for (auto& v : xh) v = nd(rng);
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        std::vector<Arm> arms;
        std::vector<double> arm_bytes;
        auto call_mode = [=, &L](int dm, int c, cudaStream_t st) {
            K::native_mmvq_set_tu106_dense(dm);
            K::NativeSharedWeights nw;
            nw.gate_type = nw.up_type = nw.down_type = kQ8_0;
            nw.gate_data = L[c].g;
            nw.up_data = L[c].u;
            nw.down_data = L[c].d;
            nw.q8_1 = xq;
            nw.q8_1_il = xil;
            K::shared_expert_multi(T, x, nullptr, nw, L[c].gi, gate, upb, g, out, n_embd, n_ff, st);
            K::native_mmvq_set_tu106_dense(-1);
        };
        arms.push_back({"old (sm75 default)", [=](int c, float*, cudaStream_t st) { call_mode(0, c, st); }});
        arm_bytes.push_back(bytes);
        arms.push_back({"new (tu106)", [=](int c, float*, cudaStream_t st) { call_mode(1, c, st); }});
        arm_bytes.push_back(bytes);
        // check bitwise equality of every arm against old (sm75 default)
        std::vector<float> yref((size_t) n_embd * T), ya(yref.size());
        std::vector<std::string> bits(arms.size());
        for (size_t a = 0; a < arms.size(); ++a) {
            ck(cudaMemsetAsync(out, 0xff, yref.size() * 4, s), "memset out");
            arms[a].run(0, nullptr, s);
            ck(cudaStreamSynchronize(s), "shared");
            ck(cudaMemcpy(a == 0 ? yref.data() : ya.data(), out, yref.size() * 4, cudaMemcpyDeviceToHost), "read");
            bits[a] = a == 0 ? "(reference)" : compare(ya, yref, nullptr);
        }
        std::vector<ArmResult> r = time_arms(arms, (int) L.size(), nullptr, s, (int) L.size() * 3);
        for (size_t a = 0; a < arms.size(); ++a) {
            r[a].bits = bits[a];
            print_row("shared expert", T, arms[a].name, r[a], arm_bytes[a]);
        }
    }
    for (auto& l : L) { cudaFree(l.g); cudaFree(l.u); cudaFree(l.d); cudaFree(l.gi); }
    cudaFree(x); cudaFree(gate); cudaFree(upb); cudaFree(g); cudaFree(out); cudaFree(xq); cudaFree(xil);
}
}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) g_opt.gguf = argv[++i];
        else if (a == "--cols" && i + 1 < argc) g_opt.cols = ints(argv[++i]);
        else if (a == "--rounds" && i + 1 < argc) g_opt.rounds = std::atoi(argv[++i]);
        else if (a == "--only" && i + 1 < argc) g_opt.only = argv[++i];
        else if (a == "--head-rows" && i + 1 < argc) g_opt.head_rows = std::atoi(argv[++i]);
        else if (a == "--bw" && i + 1 < argc) g_opt.bw = std::atof(argv[++i]);
        else if (a == "--sweep") g_opt.sweep = true;
        else if (a == "--tu106-sweep") g_opt.tu106_sweep = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (g_opt.gguf.empty()) { std::fprintf(stderr, "q8_gemv_bench: --gguf PATH is required\n"); return 2; }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_gemv_bench: %s (%d SMs), %s, %d rounds, bw %.0f GB/s%s\n", prop.name, prop.multiProcessorCount,
                g_opt.gguf.c_str(), g_opt.rounds, g_opt.bw, g_opt.sweep ? ", --sweep" : "");
    strata::GgufFile f(g_opt.gguf);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    // Brief GPU clock warmup so clocks boost out of P8 before the first timed projection.
    {
        float* wx = nullptr; void* wq = nullptr;
        ck(cudaMalloc(&wx, 4096 * 4 * 4), "wx"); ck(cudaMemsetAsync(wx, 0, 4096 * 4 * 4, s), "wx0");
        ck(cudaMalloc(&wq, K::native_q8_1_bytes(4096, 4)), "wq");
        for (int i = 0; i < 4000; ++i) K::native_quantize_q8_1(wx, wq, 4096, 4, s);
        ck(cudaStreamSynchronize(s), "warmup");
        cudaFree(wx); cudaFree(wq);
    }
    K::shared_expert_set_native_bf16(true);   // --native (generate.cpp)
    auto want = [&](const std::string& what) { return g_opt.only.empty() || what.find(g_opt.only) != std::string::npos; };

    // the dense projections, one case per (suffix, type) of the file's trunk
    struct Proj { const char* what; const char* suffix; };
    const Proj projs[] = {{"GDN qkv", "attn_qkv.weight"}, {"GDN z", "attn_gate.weight"}, {"GDN out", "ssm_out.weight"},
                          {"QSA q", "attn_q.weight"}, {"QSA out", "attn_output.weight"}};
    for (const Proj& p : projs) {
        std::map<int, std::vector<const strata::TensorInfo*>> by_type;
        for (const auto& t : f.tensors())
            if (t.name.compare(0, 4, "blk.") == 0 && t.name.size() > std::strlen(p.suffix) &&
                t.name.compare(t.name.size() - std::strlen(p.suffix), std::string::npos, p.suffix) == 0 &&
                t.name.find(".", 4) == t.name.size() - std::strlen(p.suffix) - 1)
                by_type[(int) t.type].push_back(&t);
        for (auto& [type, ts] : by_type) {
            const int n_in = (int) ts.front()->shape[0], n_out = (int) ts.front()->shape[1];
            const std::string what = std::string(p.what) + " " + std::to_string(n_in) + "->" + std::to_string(n_out) + " " +
                                     type_name(type) + " (" + std::to_string(ts.size()) + "L)";
            if (!want(what)) continue;
            Weights w;
            w.type = type; w.n_in = n_in; w.n_out = n_out;
            std::vector<std::vector<uint8_t>> blobs;
            const size_t b = K::native_mmvq_weight_bytes(type, n_in, n_out);
            for (size_t i = 0; i < ts.size() && i * b < ((size_t) 36 << 20); ++i)
                blobs.emplace_back(f.tensor_data(*ts[i]), f.tensor_data(*ts[i]) + b);
            upload(w, blobs);
            run_gemv(what, w, s);
        }
    }
    // QSA k / v: BF16 in the file, served as Q8_0 (native_dense.cpp, #4741)
    if (want("QSA k/v")) {
        Weights w;
        w.type = kQ8_0; w.n_in = 2048; w.n_out = 512;
        std::vector<std::vector<uint8_t>> blobs;
        for (const auto& t : f.tensors())
            if ((t.name.find(".attn_k.weight") != std::string::npos || t.name.find(".attn_v.weight") != std::string::npos) &&
                t.type == kBF16) {
                const uint16_t* p = (const uint16_t*) f.tensor_data(t);
                std::vector<float> v(t.elements());
                for (size_t i = 0; i < v.size(); ++i) v[i] = bf2f(p[i]);
                blobs.push_back(q8_0_of(v));
            }
        upload(w, blobs);
        run_gemv("QSA k/v 2048->512 Q8_0", w, s);
    }
    if (want("shared")) run_shared(f, s);
    if (want("act quant")) {
        run_quant(2048, s);
        run_quant(4096, s);
    }
    // the head: a slice of its rows (scaled to the vocabulary in the printed times)
    if (want("head")) {
        const strata::TensorInfo* t = f.find("output.weight");
        Weights w;
        w.type = (int) t->type; w.n_in = (int) t->shape[0]; w.n_out = std::min<int>(g_opt.head_rows, (int) t->shape[1]);
        const size_t b = K::native_mmvq_weight_bytes(w.type, w.n_in, w.n_out);
        // one slice: 20x the L2, so every call reads it from DRAM
        std::vector<std::vector<uint8_t>> blobs;
        blobs.emplace_back(f.tensor_data(*t), f.tensor_data(*t) + b);
        upload(w, blobs, 0, b, 1);
        const double scale = (double) kVocab / w.n_out;
        std::printf("\n(head: %d of %d rows; the times below are scaled x%.3f to the whole matrix, GB/s and %% are the slice's)\n",
                    w.n_out, kVocab, scale);
        run_gemv("head " + std::to_string(w.n_in) + "->" + std::to_string(w.n_out) + " slice", w, s, scale);
    }
    cudaStreamDestroy(s);
    return 0;
}
