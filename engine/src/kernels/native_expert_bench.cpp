// src/kernels/native_expert_bench.cpp - the grouped native experts on real GGUF rows: one AMD layout against
// another, bit for bit, and each one's time.
//
//     build/native_expert_bench <shard1.gguf> <layer[,layer...]> <groups> <tokens per group> <ref mode> <mode> [iters]
//     build/native_expert_bench --nibble <shard.gguf> <layer[,layer...]> [--t 1,2,3,4,5,6] [--share 0,50] [--plans 200]
//                               [--trials 7] [--mode -1|0] [--variant -1|0|1]
//
// Modes are STRATA_EXP_MODE values.  A group is one expert (distinct blobs, ~2 MB each, so G >= 8 does not fit
// in L2); its entries read distinct tokens of an 8-token window.  The output must be bitwise equal to the
// reference mode's: the verify window's text depends on it.
//
// --nibble (STRATA_EXPERT_NIBBLE, strata/core/expert_nibble.hpp): the layer's 512 experts as GGUF blobs (P, the
// production kernels) and as 4-bit slots made by the engine's transcoder (N: native_expert_layout_nib); the verify
// window's whole expert step (gate/up + SwiGLU/q8_1 + down) and its gate/up phase alone, per (T, sharing) over
// `--plans` top-10 routings (0% or 50% of a token's experts shared with the previous token's), every plan's out rows
// compared byte for byte first; interleaved trials, medians.  `--mode`: both arms' layout (-1 the card's default, a
// GP100's mode 8; 0 the CUDA layout); `--variant`: the 4-bit gate/up kernel (-1 per format, 0 S, 1 P).
//
//     build/native_expert_bench --window <model.gguf> <layer[,layer...]> [--t 1,2,3,4] [--arms def,m0,m4,m8,tu]
//                               [--plans 8] [--rounds 7] [--pool-mb 64] [--share 40] [--hit 85] [--phases 0|1] [--hot 0|1]
//                               [--cap-groups 0|n] [--burn-ms 400]
//
// --window: a decode verify window's VRAM call on the layer's real expert rows at the compiled geometry.  T tokens
// pick the top n_expert_used experts each, `--share` % of a token's picks taken from the earlier tokens' (so groups
// hold 1..T entries); `--hit` % of the distinct experts are resident (the call's groups), cap = T x top-k as the
// engine passes it.  `--plans` such windows per T; the calls rotate over a pool of `--pool-mb` MB of distinct experts
// of the layer, so every call reads its weights cold from DRAM.  Arms (comma list, the first is the reference):
// def (the card's default kernels), m<n> (STRATA_EXP_MODE=n), tu<n> (STRATA_TU106_EXP=n; 1 on, 0 off).  Every
// plan's out rows of every arm are compared byte for byte with the reference's first; then rounds of all arms
// interleaved (the order rotates), median and min us per call.  `--phases 1` also times gate/up + SwiGLU + q8_1
// (phase 1) and the down (phase 2) alone.  `--cap-groups` n: the call's cap_groups (0: cap) - with `--share 100
// --hit 100`, 1 is the prefill's few-rows call (one group of T entries).  `--burn-ms`: the reference arm's calls
// before each timing, the card idling at a low clock between runs.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;

int nibble_main(int argc, char** argv);
int window_main(int argc, char** argv);

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 2 && std::strcmp(argv[1], "--nibble") == 0) return nibble_main(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--window") == 0) return window_main(argc, argv);
    if (argc < 7) {
        std::fprintf(stderr, "usage: native_expert_bench <shard1.gguf> <layer[,layer]> <groups> <tokens> <ref mode> <mode> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    std::vector<int> layers;
    {
        std::stringstream ss(argv[2]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]), mref = std::atoi(argv[5]), mode = std::atoi(argv[6]);
    const int iters = argc > 7 ? std::atoi(argv[7]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || G < 1) { std::fprintf(stderr, "tokens 1..8, groups >= 1\n"); return 2; }
    // the compiled expert geometry (Flash-Next 2560 / 640, q4_lite 2048 / 512)
    const int64_t H = strata::core::kCompiledGeometry.n_embd, FF_FULL = strata::core::kCompiledGeometry.n_ff, FF = FF_FULL;
    int failures = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        cpu::NativeFmt ff;    // the full expert's geometry, for strides into the GGUF
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, ff, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        const size_t dsz = f.bytes - f.down_off, dsz_full = ff.bytes - ff.down_off;
        const size_t drow = dsz / H, drow_full = dsz_full / H;
        std::vector<uint8_t> blobs((size_t) G * f.bytes);
        for (int g = 0; g < G; ++g) {
            const size_t E = (size_t) ((g * 37 + 5) % strata::core::kCompiledGeometry.n_expert);
            uint8_t* b = blobs.data() + (size_t) g * f.bytes;
            std::memcpy(b, gguf.tensor_data(*t[0]) + E * ff.up_off, f.up_off);
            std::memcpy(b + f.up_off, gguf.tensor_data(*t[1]) + E * ff.up_off, f.up_off);
            for (int64_t r = 0; r < H; ++r)
                std::memcpy(b + f.down_off + r * drow, gguf.tensor_data(*t[2]) + E * dsz_full + r * drow_full, drow);
        }
        std::mt19937 rng(17 + l);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) NTOK * H);
        for (auto& v : x) v = nd(rng);
        const int NE = G * T;
        // BENCH_CAP=n: the launch is sized for n possible groups (the engine passes n_tokens * K), G of them real: what the empty block rows cost
        const int CAP = std::getenv("BENCH_CAP") ? std::max(G, std::atoi(std::getenv("BENCH_CAP"))) : G, CAPE = std::max(NE, CAP);
        std::vector<unsigned long long> ptr(G);
        std::vector<int32_t> start(G + 1), dst(NE), tok(NE);
        const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
        uint8_t* dblob;
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc((void**) &dblob, blobs.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NTOK * H / 32 * 36);
        cudaMalloc(&dscr, K::native_expert_scratch_bytes(CAPE, FF));
        cudaMalloc((void**) &dout, (size_t) NE * H * 4);
        cudaMalloc((void**) &dptr, (size_t) G * 8);
        cudaMalloc((void**) &dstart, (size_t) (G + 1) * 4);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, (size_t) NE * 4);
        cudaMalloc((void**) &dtok, (size_t) NE * 4);
        for (int g = 0; g < G; ++g) {
            ptr[g] = (unsigned long long) (dblob + (size_t) g * f.bytes);
            start[g] = g * T;
            for (int j = 0; j < T; ++j) {
                dst[g * T + j] = g * T + j;
                tok[g * T + j] = (g * 3 + j) % NTOK;
            }
        }
        start[G] = NE;
        cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dptr, ptr.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows((const float*) dx, NTOK, H, dxq, s);
        auto run = [&](int m, int phase) {
            K::native_expert_set_mode(m, phase);
            K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, CAP, CAPE, dxq, dscr, dout, s);
        };
        std::vector<float> ref((size_t) NE * H), got((size_t) NE * H);
        cudaMemsetAsync(dout, 0xff, got.size() * 4, s);
        run(mref, 0);
        cudaMemcpyAsync(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemsetAsync(dout, 0xff, got.size() * 4, s);
        run(mode, 0);
        cudaMemcpyAsync(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("layer %d: CUDA error\n", l); return 1; }
        size_t ndiff = 0;
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                ++ndiff;
                worst = std::fmax(worst, std::fabs((double) ref[i] - got[i]) / (std::fabs((double) ref[i]) + 1e-6));
            }
        auto time = [&](int m, int phase) {
            for (int i = 0; i < 10; ++i) run(m, phase);
            cudaEventRecord(e0, s);
            for (int i = 0; i < iters; ++i) run(m, phase);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return 1e3 * ms / iters;
        };
        const double gu_b = (double) G * 2 * f.up_off, d_b = (double) G * dsz;
        double us[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}};
        for (int round = 0; round < 3; ++round)   // interleaved, the minimum: the clocks wander between runs
            for (int k = 0; k < 2; ++k)
                for (int p = 0; p < 3; ++p) us[k][p] = std::fmin(us[k][p], time(k ? mode : mref, p));
        uint64_t fnv = 1469598103934665603ull;   // FNV-1a of the output bytes: equal hashes across two builds = bitwise equal outputs
        for (size_t i = 0; i < got.size() * 4; ++i) fnv = (fnv ^ reinterpret_cast<const uint8_t*>(got.data())[i]) * 1099511628211ull;
        std::printf("hash %016llx\n", (unsigned long long) fnv);
        std::printf("layer %2d %-7s/%-6s G %d T %d | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s)"
                    " | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s) | %s\n",
                    l, ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type), G, T,
                    mref, us[0][0], us[0][1], gu_b / us[0][1] / 1e3, us[0][2], d_b / us[0][2] / 1e3,
                    mode, us[1][0], us[1][1], gu_b / us[1][1] / 1e3, us[1][2], d_b / us[1][2] / 1e3,
                    ndiff ? "DIFFERS" : "bitwise equal");
        if (ndiff) {
            std::printf("          %zu of %zu outputs differ, worst rel %.2e\n", ndiff, ref.size(), worst);
            ++failures;
        }
        K::native_expert_set_mode(-1, 0);
        cudaFree(dblob); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout); cudaFree(dptr);
        cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    std::printf("native_expert_bench: %d differing\n", failures);
    return failures ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ --nibble
#if STRATA_EXPERT_NIBBLE_BUILT
namespace {

namespace nib = strata::core::nibble;

#define NB_CK(x)                                                                                                    \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

struct NbPlan {
    int ng = 0, ne = 0, t = 0;
    std::vector<int> gid, start, tok, dst;
};

// synthetic routing: t tokens of top-10, `share` % of each token's experts the previous token's; groups by first
// appearance (resident_plan_kernel's order), entries in token order
NbPlan nb_route(std::mt19937& rng, int t, int share) {
    std::vector<int> ids, prev, cur;
    for (int k = 0; k < t; ++k) {
        cur.clear();
        const bool sh = k > 0 && share > 0;
        if (sh) {
            std::vector<int> p = prev;
            std::shuffle(p.begin(), p.end(), rng);
            cur.assign(p.begin(), p.begin() + 10 * share / 100);
        }
        while ((int) cur.size() < 10) {
            const int e = (int) (rng() % 512u);
            if (std::find(cur.begin(), cur.end(), e) != cur.end()) continue;
            if (sh && std::find(prev.begin(), prev.end(), e) != prev.end()) continue;
            cur.push_back(e);
        }
        std::shuffle(cur.begin(), cur.end(), rng);
        ids.insert(ids.end(), cur.begin(), cur.end());
        prev = cur;
    }
    NbPlan p;
    p.t = t;
    std::map<int, std::vector<int>> by;   // expert -> its entries (j = token * 10 + k)
    std::vector<int> first;
    for (int j = 0; j < (int) ids.size(); ++j) {
        if (by.find(ids[j]) == by.end()) first.push_back(ids[j]);
        by[ids[j]].push_back(j);
    }
    for (int e : first) {
        p.gid.push_back(e);
        p.start.push_back(p.ne);
        for (int j : by[e]) {
            p.tok.push_back(j / 10);
            p.dst.push_back(j);
            ++p.ne;
        }
    }
    p.start.push_back(p.ne);
    p.ng = (int) p.gid.size();
    return p;
}

struct NbDev {
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *ng = nullptr, *tok = nullptr, *dst = nullptr;
};
NbDev nb_upload(const NbPlan& p, const uint8_t* base, size_t stride) {
    NbDev d;
    std::vector<unsigned long long> hp(std::max(1, p.ng));
    for (int g = 0; g < p.ng; ++g) hp[g] = (unsigned long long) (base + (size_t) p.gid[g] * stride);
    NB_CK(cudaMalloc((void**) &d.ptr, hp.size() * 8));
    NB_CK(cudaMalloc((void**) &d.start, (size_t) (p.ng + 1) * 4));
    NB_CK(cudaMalloc((void**) &d.ng, 4));
    NB_CK(cudaMalloc((void**) &d.tok, (size_t) std::max(1, p.ne) * 4));
    NB_CK(cudaMalloc((void**) &d.dst, (size_t) std::max(1, p.ne) * 4));
    NB_CK(cudaMemcpy(d.ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    NB_CK(cudaMemcpy(d.start, p.start.data(), (size_t) (p.ng + 1) * 4, cudaMemcpyHostToDevice));
    NB_CK(cudaMemcpy(d.ng, &p.ng, 4, cudaMemcpyHostToDevice));
    if (p.ne) {
        NB_CK(cudaMemcpy(d.tok, p.tok.data(), (size_t) p.ne * 4, cudaMemcpyHostToDevice));
        NB_CK(cudaMemcpy(d.dst, p.dst.data(), (size_t) p.ne * 4, cudaMemcpyHostToDevice));
    }
    return d;
}
void nb_free(NbDev& d) {
    cudaFree(d.ptr);
    cudaFree(d.start);
    cudaFree(d.ng);
    cudaFree(d.tok);
    cudaFree(d.dst);
}

std::vector<int> nb_ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) v.push_back(std::atoi(t.c_str()));
    return v;
}

}  // namespace

int nibble_main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: native_expert_bench --nibble <shard.gguf> <layer[,layer]> [--t 1,2,3,4,5,6] [--share 0,50] "
                             "[--plans 200] [--trials 7] [--mode -1|0] [--variant -1|0|1]\n");
        return 2;
    }
    const std::string shard = argv[2];
    const std::vector<int> layers = nb_ints(argv[3]);
    std::vector<int> Ts = { 1, 2, 3, 4, 5, 6 }, shares = { 0, 50 };
    int plans = 200, trials = 7, mode = -1, variant = -1;
    std::vector<int> vs;   // gu-proto: the nibble gate/up kernels compared with the production one (-1), gate/up only
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--t") Ts = nb_ints(argv[i + 1]);
        else if (a == "--share") shares = nb_ints(argv[i + 1]);
        else if (a == "--plans") plans = std::atoi(argv[i + 1]);
        else if (a == "--trials") trials = std::atoi(argv[i + 1]);
        else if (a == "--mode") mode = std::atoi(argv[i + 1]);
        else if (a == "--variant") variant = std::atoi(argv[i + 1]);
        else if (a == "--vs") vs = nb_ints(argv[i + 1]);
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    std::unique_ptr<strata::GgufModel> model;
    try {
        model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(shard));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "native_expert_bench: %s\n", ex.what());
        return 2;
    }
    cudaDeviceProp prop{};
    NB_CK(cudaGetDeviceProperties(&prop, 0));
    char bus[64] = {};
    NB_CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
    std::printf("device 0: %s, bus %s, cc %d.%d; layout %s, 4-bit kernel %s\n", prop.name, bus, prop.major, prop.minor,
                mode < 0 ? "the card's default" : ("mode " + std::to_string(mode)).c_str(),
                variant < 0 ? "per format" : variant == 1 ? "P" : "S");
    K::native_expert_nib_set_variant(variant);
    const int64_t H = nib::kNEmbd, FF = nib::kNFf;
    constexpr int kTokMax = 8;
    int failures = 0;
    cudaStream_t s;
    NB_CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    NB_CK(cudaEventCreate(&e0));
    NB_CK(cudaEventCreate(&e1));
    // the activations: kTokMax tokens of normal floats, quantized as the verify window quantizes them
    std::mt19937 rng(20261019);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kTokMax * H);
    for (auto& v : x) v = nd(rng);
    void *dx = nullptr, *dxq = nullptr, *dscr = nullptr;
    float* dout = nullptr;
    const int64_t cap = (int64_t) kTokMax * 10;
    NB_CK(cudaMalloc(&dx, x.size() * 4));
    NB_CK(cudaMalloc(&dxq, (size_t) kTokMax * H / 32 * 36));
    NB_CK(cudaMalloc(&dscr, K::native_expert_scratch_bytes(cap, FF)));
    NB_CK(cudaMalloc((void**) &dout, (size_t) cap * H * 4));
    NB_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    K::quantize_q8_1_rows((const float*) dx, kTokMax, H, dxq, s);
    for (int l : layers) {
        const char* roles[3] = { "gate", "up", "down" };
        const strata::TensorInfo* t[3] = {};
        size_t sh[3] = {};
        for (int r = 0; r < 3; ++r) t[r] = model->find("blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight", &sh[r]);
        if (!t[0] || !t[1] || !t[2]) {
            std::printf("layer %d: no expert tensors\n", l);
            ++failures;
            continue;
        }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
            std::printf("layer %d: %s\n", l, err.c_str());
            ++failures;
            continue;
        }
        nib::Config c;
        c.on = true;
        const nib::LayerVram V = nib::plan_layer(l, f, c);
        if (!V.on) {
            std::printf("layer %d: %s is not converted\n", l, ggml_type_name((ggml_type) f.gu_type));
            continue;
        }
        // the 512 blobs (P) and their 4-bit slots (N, the engine's transcoder)
        std::vector<uint8_t> host((size_t) 512 * f.bytes);
        const size_t dn_role = f.bytes - f.down_off;
        for (int e = 0; e < 512; ++e) {
            uint8_t* b = host.data() + (size_t) e * f.bytes;
            std::memcpy(b, model->shard(sh[0]).tensor_data(*t[0]) + (size_t) e * f.up_off, f.up_off);
            std::memcpy(b + f.up_off, model->shard(sh[1]).tensor_data(*t[1]) + (size_t) e * f.up_off, f.up_off);
            std::memcpy(b + f.down_off, model->shard(sh[2]).tensor_data(*t[2]) + (size_t) e * dn_role, dn_role);
        }
        uint8_t *raw = nullptr, *slots = nullptr;
        unsigned long long *dp = nullptr, *dbad = nullptr;
        NB_CK(cudaMalloc((void**) &raw, host.size()));
        NB_CK(cudaMalloc((void**) &slots, (size_t) 512 * V.slot_bytes));
        NB_CK(cudaMalloc((void**) &dp, 512 * 8));
        NB_CK(cudaMalloc((void**) &dbad, 8));
        NB_CK(cudaMemcpy(raw, host.data(), host.size(), cudaMemcpyHostToDevice));
        std::vector<unsigned long long> hp(512);
        for (int e = 0; e < 512; ++e) hp[e] = (unsigned long long) (slots + (size_t) e * V.slot_bytes);
        NB_CK(cudaMemcpy(dp, hp.data(), 512 * 8, cudaMemcpyHostToDevice));
        NB_CK(cudaMemset(dbad, 0, 8));
        for (int b0 = 0; b0 < 512; b0 += 64)
            if (nib::transcode(V, raw + (size_t) b0 * V.raw_bytes, 64, dp + b0, dbad, s) != 0) return 2;
        for (int e = 0; e < 512; ++e)
            NB_CK(cudaMemcpyAsync(slots + (size_t) e * V.slot_bytes + nib::kDownOff, raw + (size_t) e * V.raw_bytes + V.raw_down_off,
                                  V.down_bytes, cudaMemcpyDeviceToDevice, s));
        unsigned long long bad = 0;
        NB_CK(cudaMemcpyAsync(&bad, dbad, 8, cudaMemcpyDeviceToHost, s));
        NB_CK(cudaStreamSynchronize(s));
        if (bad) {
            std::printf("layer %d: %llu items do not round-trip\n", l, bad);
            ++failures;
            continue;
        }
        const auto Lr = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
        const auto Ln = K::native_expert_layout_nib(f.gu_type, f.d_type, H, FF);
        std::printf("layer %2d %-7s/%-6s: 512 experts, blob %zu B, 4-bit slot %llu B\n", l, nib::fmt_name(f.gu_type),
                    ggml_type_name((ggml_type) f.d_type), f.bytes, (unsigned long long) V.slot_bytes);
        // one set of plans: every plan's out rows compared first, then P and N timed interleaved, phase 0 (the whole
        // step) and 1 (gate/up + SwiGLU/q8_1), us per launch (median of the trials)
        auto bench = [&](const std::vector<NbPlan>& ps, int tt, double us[2][2]) -> long long {
            std::vector<NbDev> dr(ps.size()), dn(ps.size());
            for (size_t i = 0; i < ps.size(); ++i) {
                dr[i] = nb_upload(ps[i], raw, f.bytes);
                dn[i] = nb_upload(ps[i], slots, V.slot_bytes);
            }
            const int64_t cp = std::max<int64_t>((int64_t) tt * 10, 1);
            auto launch = [&](int arm, size_t i) {
                const NbDev& d = arm ? dn[i] : dr[i];
                K::native_expert_grouped(arm ? Ln : Lr, d.ptr, d.start, d.ng, d.dst, d.tok, std::max<int64_t>(cp, ps[i].ng),
                                         std::max<int64_t>(cp, ps[i].ne), dxq, dscr, dout, s, 0);
            };
            long long diff = 0;
            std::vector<uint8_t> a((size_t) cap * H * 4), b(a.size());
            K::native_expert_set_mode(mode, 0);
            for (size_t i = 0; i < ps.size(); ++i) {
                const size_t n = (size_t) ps[i].ne * H * 4;
                NB_CK(cudaMemsetAsync(dout, 0xFF, a.size(), s));
                launch(0, i);
                NB_CK(cudaMemcpyAsync(a.data(), dout, n, cudaMemcpyDeviceToHost, s));
                NB_CK(cudaMemsetAsync(dout, 0x00, a.size(), s));
                launch(1, i);
                NB_CK(cudaMemcpyAsync(b.data(), dout, n, cudaMemcpyDeviceToHost, s));
                NB_CK(cudaStreamSynchronize(s));
                diff += std::memcmp(a.data(), b.data(), n) != 0;
            }
            for (int ph = 0; ph < 2; ++ph) {
                K::native_expert_set_mode(mode, ph);
                std::vector<float> tm[2];
                for (int arm = 0; arm < 2; ++arm)
                    for (size_t i = 0; i < std::min<size_t>(ps.size(), 20); ++i) launch(arm, i);
                for (int tr = 0; tr < trials; ++tr)
                    for (int arm = 0; arm < 2; ++arm) {
                        NB_CK(cudaEventRecord(e0, s));
                        for (size_t i = 0; i < ps.size(); ++i) launch(arm, i);
                        NB_CK(cudaEventRecord(e1, s));
                        NB_CK(cudaEventSynchronize(e1));
                        float ms = 0;
                        NB_CK(cudaEventElapsedTime(&ms, e0, e1));
                        tm[arm].push_back(1e3f * ms / (float) ps.size());
                    }
                for (int arm = 0; arm < 2; ++arm) {
                    std::sort(tm[arm].begin(), tm[arm].end());
                    us[ph][arm] = tm[arm][tm[arm].size() / 2];
                }
            }
            K::native_expert_set_mode(mode, 0);
            for (size_t i = 0; i < ps.size(); ++i) {
                nb_free(dr[i]);
                nb_free(dn[i]);
            }
            return diff;
        };
        if (!vs.empty()) {   // gu-proto: nibble production (-1) against each id in --vs, gate/up only (phase 3)
            std::vector<int> arms = { -1 };
            arms.insert(arms.end(), vs.begin(), vs.end());
            for (int v : vs) {
                int regs = 0, loc = 0, occ = 0;
                if (K::native_expert_nib_variant_attr(v, f.gu_type, &regs, &loc, &occ))
                    std::printf("  variant %d: %d registers, %d B local, %d blocks/SM\n", v, regs, loc, occ);
            }
            const size_t fsz = (size_t) cap * FF * 4, fa = (fsz + 255) & ~(size_t) 255;
            for (int tt : Ts) {
                if (tt < 1 || tt > kTokMax) continue;
                for (int share : shares) {
                    std::vector<NbPlan> ps;
                    double G = 0;
                    for (int i = 0; i < plans; ++i) {
                        ps.push_back(nb_route(rng, tt, share));
                        G += ps.back().ng;
                    }
                    std::vector<NbDev> dn(ps.size());
                    for (size_t i = 0; i < ps.size(); ++i) dn[i] = nb_upload(ps[i], slots, V.slot_bytes);
                    const int64_t cp = std::max<int64_t>((int64_t) tt * 10, 1);
                    auto launch = [&](int v, size_t i) {
                        K::native_expert_nib_set_variant(v);
                        K::native_expert_grouped(Ln, dn[i].ptr, dn[i].start, dn[i].ng, dn[i].dst, dn[i].tok,
                                                 std::max<int64_t>(cp, ps[i].ng), std::max<int64_t>(cp, ps[i].ne), dxq, dscr,
                                                 dout, s, 0);
                    };
                    K::native_expert_set_mode(mode, 3);
                    // every plan: each arm's gate and up rows (the plan's entries) byte for byte the production arm's
                    std::vector<long long> drows(arms.size(), 0);
                    std::vector<uint8_t> ref(2 * fsz), got(2 * fsz);
                    for (size_t i = 0; i < ps.size(); ++i) {
                        const size_t n = (size_t) ps[i].ne * FF * 4;
                        // native_expert_grouped's up rows start after cap_entries gate rows (256-aligned)
                        const size_t fi = (size_t) std::max<int64_t>(cp, ps[i].ne) * FF * 4, fai = (fi + 255) & ~(size_t) 255;
                        for (size_t a = 0; a < arms.size(); ++a) {
                            NB_CK(cudaMemsetAsync(dscr, a == 0 ? 0xFF : 0x00, 2 * fa, s));
                            launch(arms[a], i);
                            std::vector<uint8_t>& o = a == 0 ? ref : got;
                            NB_CK(cudaMemcpyAsync(o.data(), dscr, n, cudaMemcpyDeviceToHost, s));
                            NB_CK(cudaMemcpyAsync(o.data() + fsz, (const uint8_t*) dscr + fai, n, cudaMemcpyDeviceToHost, s));
                            NB_CK(cudaStreamSynchronize(s));
                            if (a == 0) continue;
                            for (size_t r = 0; r < (size_t) ps[i].ne; ++r) {
                                drows[a] += std::memcmp(ref.data() + r * FF * 4, got.data() + r * FF * 4, FF * 4) != 0;
                                drows[a] += std::memcmp(ref.data() + fsz + r * FF * 4, got.data() + fsz + r * FF * 4, FF * 4) != 0;
                            }
                        }
                    }
                    long long rows = 0;
                    for (const NbPlan& p : ps) rows += 2LL * p.ne;
                    std::vector<std::vector<float>> tm(arms.size());
                    for (size_t a = 0; a < arms.size(); ++a)
                        for (size_t i = 0; i < std::min<size_t>(ps.size(), 20); ++i) launch(arms[a], i);
                    for (int tr = 0; tr < trials; ++tr)
                        for (size_t a = 0; a < arms.size(); ++a) {
                            NB_CK(cudaEventRecord(e0, s));
                            for (size_t i = 0; i < ps.size(); ++i) launch(arms[a], i);
                            NB_CK(cudaEventRecord(e1, s));
                            NB_CK(cudaEventSynchronize(e1));
                            float ms = 0;
                            NB_CK(cudaEventElapsedTime(&ms, e0, e1));
                            tm[a].push_back(1e3f * ms / (float) ps.size());
                        }
                    K::native_expert_set_mode(mode, 0);
                    K::native_expert_nib_set_variant(variant);
                    std::printf("  T=%d share %2d%% (G %.2f, %lld gate/up rows a plan set), gate/up us per launch (median, min..max of %d):\n",
                                tt, share, G / plans, rows, trials);
                    double base = 0;
                    for (size_t a = 0; a < arms.size(); ++a) {
                        std::sort(tm[a].begin(), tm[a].end());
                        const double med = tm[a][tm[a].size() / 2];
                        if (a == 0) base = med;
                        std::printf("    %4d: %8.2f  (%7.2f..%7.2f)  x%.3f  %s\n", arms[a], med, tm[a].front(), tm[a].back(),
                                    base / med, a == 0 ? "reference" : drows[a] ? ("rows differ: " + std::to_string(drows[a])).c_str() : "bitwise equal");
                    }
                    for (size_t i = 0; i < ps.size(); ++i) nb_free(dn[i]);
                }
            }
            cudaFree(raw);
            cudaFree(slots);
            cudaFree(dp);
            cudaFree(dbad);
            continue;
        }
        for (int tt : Ts) {
            if (tt < 1 || tt > kTokMax) continue;
            for (int share : shares) {
                std::vector<NbPlan> ps;
                double G = 0;
                for (int i = 0; i < plans; ++i) {
                    ps.push_back(nb_route(rng, tt, share));
                    G += ps.back().ng;
                }
                double us[2][2];
                const long long diff = bench(ps, tt, us);
                std::printf("  T=%d share %2d%% (G %.2f): step P %7.2f N %7.2f us x%.3f | gate/up+swiglu P %7.2f N %7.2f us x%.3f | %s\n",
                            tt, share, G / plans, us[0][0], us[0][1], us[0][0] / us[0][1], us[1][0], us[1][1],
                            us[1][0] / us[1][1], diff ? "DIFFERS" : "bitwise equal");
                if (diff) {
                    std::printf("      %lld of %d plans differ\n", diff, plans);
                    ++failures;
                }
            }
        }
        cudaFree(raw);
        cudaFree(slots);
        cudaFree(dp);
        cudaFree(dbad);
    }
    K::native_expert_set_mode(-1, 0);
    K::native_expert_nib_set_variant(-1);
    std::printf("native_expert_bench --nibble: %d failing\n", failures);
    return failures ? 1 : 0;
}
#else
int nibble_main(int, char**) {
    std::fprintf(stderr, "native_expert_bench --nibble: no 4-bit kernels in this build (STRATA_EXPERIMENTAL_SM60, CUDA)\n");
    return 2;
}
#endif

// ------------------------------------------------------------------------------------------------ --window
namespace {

#define WB_CK(x)                                                                                                    \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

struct WPlan {
    int ng = 0, ne = 0;
    std::vector<int32_t> start, tok, dst;   // groups in first-appearance order, a group's entries in token order
};

// T tokens of top-k: token 0 picks k experts, every later token takes share % of its picks from the experts the
// earlier tokens picked and the rest fresh; then each distinct expert is resident (a group of the VRAM call) with
// probability hit % (at least one).  dst = token * k + slot, as the engine's (row of a cap = T * k output).
WPlan w_route(std::mt19937& rng, int T, int k, int n_expert, int share, int hit) {
    std::vector<int> seen, ids;   // ids[t * k + slot]
    for (int t = 0; t < T; ++t) {
        std::vector<int> cur;
        if (t > 0 && share > 0) {
            std::vector<int> p = seen;
            std::shuffle(p.begin(), p.end(), rng);
            cur.assign(p.begin(), p.begin() + std::min<int>((k * share + 50) / 100, (int) p.size()));
        }
        while ((int) cur.size() < k) {
            const int e = (int) (rng() % (unsigned) n_expert);
            if (std::find(cur.begin(), cur.end(), e) != cur.end()) continue;
            if (t > 0 && share > 0 && std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
            cur.push_back(e);
        }
        std::shuffle(cur.begin(), cur.end(), rng);
        for (int e : cur) {
            ids.push_back(e);
            if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
        }
    }
    std::vector<int> keep;
    for (int e : seen)
        if ((int) (rng() % 100u) < hit) keep.push_back(e);
    if (keep.empty()) keep.push_back(seen[0]);
    WPlan p;
    for (int e : keep) {
        p.start.push_back(p.ne);
        for (int j = 0; j < (int) ids.size(); ++j)
            if (ids[j] == e) {
                p.tok.push_back(j / k);
                p.dst.push_back(j);
                ++p.ne;
            }
    }
    p.start.push_back(p.ne);
    p.ng = (int) keep.size();
    return p;
}

struct WArm {
    std::string name;
    int mode = -1, tu = -1;   // tu: STRATA_TU106_EXP (-1: the switch)
};

}  // namespace

int window_main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: native_expert_bench --window <model.gguf> <layer[,layer]> [--t 1,2,3,4] [--arms def,m0,m4,m8,tu0,tu1] "
                             "[--plans 8] [--rounds 7] [--pool-mb 64] [--share 40] [--hit 85] [--phases 0|1] [--hot 0|1] [--cap-groups 0|n]\n");
        return 2;
    }
    const std::string path = argv[2];
    std::vector<int> layers;
    {
        std::stringstream ss(argv[3]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    std::vector<int> Ts = { 1, 2, 3, 4 };
    std::vector<WArm> arms;
    int plans = 8, rounds = 7, pool_mb = 64, share = 40, hit = 85, phases = 0, hot = 0, burn_ms = 400, cap_groups = 0;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        std::vector<std::string> items;
        {
            std::stringstream ss(v);
            std::string t;
            while (std::getline(ss, t, ',')) items.push_back(t);
        }
        if (a == "--t") {
            Ts.clear();
            for (const auto& s : items) Ts.push_back(std::atoi(s.c_str()));
        } else if (a == "--arms") {
            for (const auto& s : items) {
                WArm w;
                w.name = s;
                if (s == "def") {
                } else if (s == "tu") {
                    w.tu = 1;
                } else if (s.rfind("tu", 0) == 0) {
                    w.tu = std::atoi(s.c_str() + 2);
                } else if (s.size() > 1 && s[0] == 'm') {
                    w.mode = std::atoi(s.c_str() + 1);
                } else {
                    std::fprintf(stderr, "arm %s: def, m<n> or tu[<n>]\n", s.c_str());
                    return 2;
                }
                arms.push_back(w);
            }
        } else if (a == "--plans") plans = std::max(1, std::atoi(v.c_str()));
        else if (a == "--rounds") rounds = std::max(1, std::atoi(v.c_str()));
        else if (a == "--pool-mb") pool_mb = std::max(1, std::atoi(v.c_str()));
        else if (a == "--share") share = std::atoi(v.c_str());
        else if (a == "--hit") hit = std::atoi(v.c_str());
        else if (a == "--phases") phases = std::atoi(v.c_str());
        else if (a == "--hot") hot = std::atoi(v.c_str());
        else if (a == "--burn-ms") burn_ms = std::atoi(v.c_str());
        else if (a == "--cap-groups") cap_groups = std::atoi(v.c_str());
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (arms.empty()) arms = { WArm{ "def", -1, -1 }, WArm{ "m0", 0, -1 }, WArm{ "m8", 8, -1 }, WArm{ "tu", -1, 1 } };
    std::unique_ptr<strata::GgufModel> model;
    try {
        model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(path));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "native_expert_bench: %s\n", ex.what());
        return 2;
    }
    const auto& geo = strata::core::kCompiledGeometry;
    const int64_t H = geo.n_embd, FF = geo.n_ff;
    const int TOPK = (int) geo.n_expert_used, NEXP = (int) geo.n_expert;
    int tmax = 1;
    for (int t : Ts) tmax = std::max(tmax, t);
    const int64_t capmax = (int64_t) tmax * TOPK;
    cudaDeviceProp prop{};
    WB_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("# device 0: %s, cc %d.%d, %d SMs, L2 %d KB; n_embd %lld n_ff %lld top-%d of %d; share %d%% hit %d%%, %d plans, %d rounds, pool %d MB, cap_groups %d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024, (long long) H,
                (long long) FF, TOPK, NEXP, share, hit, plans, rounds, pool_mb, cap_groups > 0 ? std::min(cap_groups, tmax * TOPK) : 0);
    {   // the card is the live server's: the bench must stay small
        size_t freemb = 0, totmb = 0;
        WB_CK(cudaMemGetInfo(&freemb, &totmb));
        std::printf("# memory: %zu MiB free of %zu MiB\n", freemb >> 20, totmb >> 20);
    }
    cudaStream_t s;
    WB_CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    WB_CK(cudaEventCreate(&e0));
    WB_CK(cudaEventCreate(&e1));
    std::mt19937 rng(20261212);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) tmax * H);
    for (auto& v : x) v = nd(rng);
    void *dx = nullptr, *dxq = nullptr, *dscr = nullptr;
    float* dout = nullptr;
    WB_CK(cudaMalloc(&dx, x.size() * 4));
    WB_CK(cudaMalloc(&dxq, (size_t) tmax * H / 32 * 36));
    WB_CK(cudaMalloc(&dscr, K::native_expert_scratch_bytes(capmax, FF)));
    WB_CK(cudaMalloc((void**) &dout, (size_t) capmax * H * 4));
    WB_CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    K::quantize_q8_1_rows((const float*) dx, tmax, H, dxq, s);
    long long bad = 0;
    struct Row { std::string pair; int layer, T; double g, e; std::vector<double> us, mins; };
    std::vector<Row> table;
    for (int l : layers) {
        const char* roles[3] = { "gate", "up", "down" };
        const strata::TensorInfo* t[3] = {};
        size_t sh[3] = {};
        for (int r = 0; r < 3; ++r) t[r] = model->find("blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight", &sh[r]);
        if (!t[0] || !t[1] || !t[2]) {
            std::printf("layer %d: no expert tensors\n", l);
            ++bad;
            continue;
        }
        const int gu = (int) t[0]->type, dt = (int) t[2]->type;
        if (!K::native_expert_supported(gu, dt, H, FF)) {
            std::printf("layer %d: %s/%s not supported\n", l, ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dt));
            ++bad;
            continue;
        }
        const auto L = K::native_expert_layout(gu, dt, H, FF);
        const size_t stride = (L.bytes + 255) / 256 * 256;   // ExpertCache::slot_stride
        // (at most 96 MB: the card is the live server's; a blob then comes back after 1.6+ calls, long after it left the 4 MB L2)
        size_t want = std::max<size_t>((size_t) 2 * capmax, ((size_t) pool_mb << 20) / stride);
        if (hot) want = 1;
        const int P = (int) std::min<size_t>((size_t) NEXP, hot ? want : std::min(want, ((size_t) 96 << 20) / stride));
        if (!hot && P < 2 * capmax && P * (size_t) stride < (4u << 22)) std::printf("layer %d: WARNING pool %d experts x %.2f MB is under 4x L2\n", l, P, L.bytes / 1e6);
        std::vector<uint8_t> host((size_t) P * stride, 0);
        const size_t gu_bytes = L.up_off, d_bytes = L.bytes - L.down_off;
        for (int i = 0; i < P; ++i) {
            const size_t E = (size_t) ((i * 37 + 5) % NEXP);   // distinct experts (37 is odd)
            uint8_t* b = host.data() + (size_t) i * stride;
            std::memcpy(b, model->shard(sh[0]).tensor_data(*t[0]) + E * gu_bytes, gu_bytes);
            std::memcpy(b + L.up_off, model->shard(sh[1]).tensor_data(*t[1]) + E * gu_bytes, gu_bytes);
            std::memcpy(b + L.down_off, model->shard(sh[2]).tensor_data(*t[2]) + E * d_bytes, d_bytes);
        }
        uint8_t* pool = nullptr;
        WB_CK(cudaMalloc((void**) &pool, host.size()));
        WB_CK(cudaMemcpy(pool, host.data(), host.size(), cudaMemcpyHostToDevice));
        const std::string pair = std::string(ggml_type_name((ggml_type) gu)) + "/" + ggml_type_name((ggml_type) dt);
        std::printf("# layer %d %s: blob %.2f MB, pool %d experts (%.0f MB)\n", l, pair.c_str(), L.bytes / 1e6, P,
                    (double) P * stride / 1e6);
        for (int T : Ts) {
            if (T < 1) continue;
            const int64_t cap = (int64_t) T * TOPK;
            std::vector<WPlan> ps;
            double mg = 0, me = 0;
            for (int i = 0; i < plans; ++i) {
                ps.push_back(w_route(rng, T, TOPK, NEXP, share, hit));
                mg += ps.back().ng;
                me += ps.back().ne;
            }
            mg /= plans;
            me /= plans;
            // NC calls: call c runs plan c % plans on the pool's experts from (c * cap) on: consecutive calls read
            // different blobs, every blob comes back only after the whole pool (>> L2)
            const int NC = plans * std::max(2, (int) ((P + cap - 1) / cap));
            // a call's record in int32: ptr[cap] (2 each), start[cap + 1], n_groups, dst[cap], tok[cap]; even, so every
            // record's ptr is 8-byte aligned
            const size_t rec = ((size_t) cap * 5 + 2 + 1) & ~(size_t) 1;
            std::vector<int32_t> hrec((size_t) NC * rec, 0);
            for (int c = 0; c < NC; ++c) {
                const WPlan& p = ps[(size_t) (c % plans)];
                int32_t* r = hrec.data() + (size_t) c * rec;
                auto* ptr = reinterpret_cast<unsigned long long*>(r);
                for (int g = 0; g < p.ng; ++g)
                    ptr[g] = (unsigned long long) (pool + (size_t) ((c * cap + g) % P) * stride);
                int32_t* st = r + 2 * cap;
                for (int g = 0; g <= p.ng; ++g) st[g] = p.start[(size_t) g];
                st[cap + 1] = p.ng;   // n_groups
                int32_t* dst = st + cap + 2;
                int32_t* tok = dst + cap;
                for (int e = 0; e < p.ne; ++e) {
                    dst[e] = p.dst[(size_t) e];
                    tok[e] = p.tok[(size_t) e];
                }
            }
            int32_t* drec = nullptr;
            WB_CK(cudaMalloc((void**) &drec, hrec.size() * 4));
            WB_CK(cudaMemcpy(drec, hrec.data(), hrec.size() * 4, cudaMemcpyHostToDevice));
            const WArm* cur = nullptr;
            int cur_phase = 0;
            const int64_t cg = cap_groups > 0 ? std::min<int64_t>(cap_groups, cap) : cap;   // the call's cap_groups
            auto call = [&](int c) {
                int32_t* r = drec + (size_t) c * rec;
                int32_t* st = r + 2 * cap;
                K::native_expert_grouped(L, reinterpret_cast<const unsigned long long*>(r), st, st + cap + 1, st + cap + 2,
                                         st + cap + 2 + cap, cg, cap, dxq, dscr, dout, s, 0);
            };
            auto apply = [&](const WArm& a, int phase) {
                cur = &a;
                cur_phase = phase;
                K::native_expert_set_mode(a.mode, phase);
                K::native_expert_set_tu106(a.tu);
            };
            // every plan, every arm: the entries' out rows byte for byte the reference arm's
            std::vector<long long> dplans(arms.size(), 0), dvals(arms.size(), 0);
            std::vector<double> worst(arms.size(), 0.0);
            std::vector<float> ref((size_t) cap * H), got((size_t) cap * H);
            for (int pi = 0; pi < plans; ++pi) {
                const WPlan& p = ps[(size_t) pi];
                for (size_t a = 0; a < arms.size(); ++a) {
                    apply(arms[a], 0);
                    WB_CK(cudaMemsetAsync(dout, a == 0 ? 0xFF : 0x7F, (size_t) cap * H * 4, s));
                    call(pi);
                    std::vector<float>& o = a == 0 ? ref : got;
                    WB_CK(cudaMemcpyAsync(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost, s));
                    WB_CK(cudaStreamSynchronize(s));
                    if (a == 0) continue;
                    long long d = 0;
                    const int nec = (int) p.start[(size_t) std::min<int64_t>(cg, p.ng)];   // --cap-groups: the call's groups' entries only
                    for (int e = 0; e < nec; ++e) {
                        const size_t row = (size_t) p.dst[(size_t) e] * H;
                        for (int64_t i = 0; i < H; ++i)
                            if (std::memcmp(&ref[row + i], &got[row + i], 4) != 0) {
                                ++d;
                                const double rv = ref[row + i], gv = got[row + i];
                                worst[a] = std::fmax(worst[a], std::fabs(rv - gv) / (std::fabs(rv) + 1e-6));
                            }
                    }
                    dvals[a] += d;
                    dplans[a] += d != 0;
                }
            }
            // timing: rounds of every arm (rotating order), NC calls each
            const int nph = phases ? 3 : 1;
            std::vector<std::vector<std::vector<double>>> tm(arms.size(), std::vector<std::vector<double>>(nph));
            for (int ph = 0; ph < nph; ++ph) {
                {   // clocks first: the card idles at a low clock between runs, so the reference arm runs for burn_ms
                    apply(arms[0], 0);
                    WB_CK(cudaEventRecord(e0, s));
                    for (int c = 0;; ++c) {
                        call(c % NC);
                        if (c % 32 == 31) {
                            WB_CK(cudaEventRecord(e1, s));
                            WB_CK(cudaEventSynchronize(e1));
                            float ms = 0;
                            WB_CK(cudaEventElapsedTime(&ms, e0, e1));
                            if (ms >= (float) burn_ms) break;
                        }
                    }
                }
                // warm-up: every arm gets >= 80 launches of the phase first
                const int warm = std::max(1, (80 + NC - 1) / NC);
                for (size_t a = 0; a < arms.size(); ++a)
                    for (int w = 0; w < warm; ++w) {
                        apply(arms[a], ph);
                        for (int c = 0; c < NC; ++c) call(c);
                    }
                for (int r = 0; r < rounds; ++r)
                    for (size_t j = 0; j < arms.size(); ++j) {
                        const size_t a = (j + (size_t) r) % arms.size();
                        apply(arms[a], ph);
                        WB_CK(cudaEventRecord(e0, s));
                        for (int c = 0; c < NC; ++c) call(c);
                        WB_CK(cudaEventRecord(e1, s));
                        WB_CK(cudaEventSynchronize(e1));
                        float ms = 0;
                        WB_CK(cudaEventElapsedTime(&ms, e0, e1));
                        tm[a][(size_t) ph].push_back(1e3 * ms / NC);
                    }
            }
            WB_CK(cudaGetLastError());
            std::printf("layer %2d %-15s T=%d cap %3lld: groups %.1f entries %.1f (%.1f MB/call)\n", l, pair.c_str(), T,
                        (long long) cap, mg, me, mg * L.bytes / 1e6);
            Row row{ pair, l, T, mg, me, {}, {} };
            double base = 0;
            for (size_t a = 0; a < arms.size(); ++a) {
                double med[3] = {}, mn[3] = {};
                for (int ph = 0; ph < nph; ++ph) {
                    auto v = tm[a][(size_t) ph];
                    std::sort(v.begin(), v.end());
                    med[ph] = v[v.size() / 2];
                    mn[ph] = v.front();
                }
                if (a == 0) base = mn[0];
                row.us.push_back(med[0]);
                row.mins.push_back(mn[0]);
                std::printf("    %-8s min %8.2f us (median %8.2f)  x%.3f  %6.1f GB/s", arms[a].name.c_str(), mn[0], med[0], base / mn[0],
                            mg * L.bytes / mn[0] / 1e3);
                if (phases) std::printf("  | gu+swiglu %7.2f  down %7.2f (medians)", med[1], med[2]);
                if (a == 0) std::printf("  | reference\n");
                else if (dvals[a]) std::printf("  | DIFFERS: %lld values in %lld of %d plans, worst rel %.2e\n", dvals[a], dplans[a], plans, worst[a]);
                else std::printf("  | bitwise equal (%d plans)\n", plans);
                bad += dvals[a] != 0;
            }
            table.push_back(row);
            K::native_expert_set_mode(-1, 0);
            K::native_expert_set_tu106(-1);
            cudaFree(drec);
        }
        cudaFree(pool);
    }
    std::printf("\n# us per call: min/median\n# layer pair T groups entries");
    for (const auto& a : arms) std::printf(" %s", a.name.c_str());
    std::printf("\n");
    for (const Row& r : table) {
        std::printf("%d %s %d %.1f %.1f", r.layer, r.pair.c_str(), r.T, r.g, r.e);
        for (size_t a = 0; a < r.us.size(); ++a) std::printf(" %.1f/%.1f", r.mins[a], r.us[a]);
        std::printf("\n");
    }
    cudaFree(dx);
    cudaFree(dxq);
    cudaFree(dscr);
    cudaFree(dout);
    std::printf("native_expert_bench --window: %lld arm comparisons differ\n", bad);
    return bad ? 1 : 0;
}
