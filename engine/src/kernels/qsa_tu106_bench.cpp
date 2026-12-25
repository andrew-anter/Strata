// src/kernels/qsa_tu106_bench.cpp - the TU106 QSA decode kernels (STRATA_TU106_QSA, core/tu106_qsa.hpp) against the
// Turing kernels they replace: microseconds a call at a long context's verify-window shapes, and memcmp of the outputs
// (GPU, synthetic, no model).
//
// Shapes: the compiled geometry (q4_lite: 16 query heads, 2 KV heads x 256, indexer 4 x 128, blocks of 4 cells), int8 KV,
// top-k 2048 cells (selection cap 2051) of a --max-context 262144 cache holding --ctx cells; the T = 1..4 rows'
// selections are drawn by the engine's own block scores and top-k from nearby indexer queries, and the attention reads
// a resident pool of 1024 slots (--kv-resident 4096) through a page table holding the selected blocks.  Timing: the
// arms interleaved in every round, CUDA events over --iters back-to-back calls, --rounds rounds, median and min; the
// whole attentions and top-k also replayed as graphs of 8 calls (the engine's decode windows are graphs: a graph launch's
// cost is the host's, so one call's time is the graph's over 8).  The pools and page tables come in --copies copies and
// call i reads copy i % copies, so each call reads its K/V cold, as each QSA layer of a window does.
//
//   attn    the chunk pass (attn_chunk_q8_v3_kernel vs attn_chunk_q8_tu_kernel) and the merge (attn_merge_kernel vs
//           attn_merge_v2_kernel), apart and together, at 2051-cell selections and at the drafter's 32768-cell window;
//           partials and outputs memcmp'd at every T
//   topk    the decode top-k: the memset and the six split kernels against the TU106 cooperative kernel (qsa_topk_active_parity
//           covers its ids), streamed and replayed as graphs; ids memcmp'd at every T
//   sweep   the chunk kernels bitwise over widths -1..INT_MAX, page holes, caps 2051 / 2112 / 32768, n_q 1..4 and three
//           selection shapes: the TU kernel, v3 and upstream's attn_chunk_kernel, their partials and both merges' outputs; and
//           the TU kernel reading the cells of hole pages from a pinned host twin of the pool (a streamed layer's overflow)
//           against upstream's kernel with every page resident
//
//   qsa_tu106_bench [--device N] [--ctx 131072] [--iters 50] [--rounds 7] [--copies 4] [--only attn|topk|sweep] [--variants]
//   exit 0 when every comparison is bit-identical (77: no GPU)
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
cudaStream_t st = nullptr;
long long g_cases = 0, g_failed = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_tu106_bench: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
uint16_t f16_scale_q8(uint32_t r) { return (uint16_t) ((9u << 10) | (r & 0x3FFu)); }
// a pinned, mapped host array holding `h`: its device pointer (what a streamed layer's host copy is to the kernels)
template <typename T> T* pin(const std::vector<T>& h, void** raw) {
    ck(cudaHostAlloc(raw, h.size() * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memcpy(*raw, h.data(), h.size() * sizeof(T));
    T* d = nullptr;
    ck(cudaHostGetDevicePointer((void**) &d, *raw, 0), "devptr");
    return d;
}

// one comparison: `what` bit-identical over `bytes` bytes of two device buffers
bool same_bytes(const void* a, const void* b, size_t bytes, const char* what) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    ck(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "compare a");
    ck(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "compare b");
    ++g_cases;
    if (std::memcmp(ha.data(), hb.data(), bytes) == 0) return true;
    ++g_failed;
    size_t first = 0;
    while (first < bytes && ha[first] == hb[first]) ++first;
    if (g_failed <= 20) std::printf("  FAIL %s: first differing byte %zu of %zu\n", what, first, bytes);
    return false;
}

// int8 K/V pools of `pages` pages in the identity layout (codes, fp16 scales) and a page table; with `host`, a twin of the
// same bytes in pinned host memory, what a streamed layer's host copy is to its VRAM slots
struct Pools {
    int8_t *k = nullptr, *v = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr;
    int32_t* table = nullptr;
    int8_t *hk = nullptr, *hv = nullptr;      // a host twin, pinned and mapped: its device pointers
    uint16_t *hks = nullptr, *hvs = nullptr;
    void* hraw[4] = {};                       // ... and the pinned allocations themselves
    k::QsaAttnPools view() const { return view_as(table, false); }
    // through another table; `host`: with the twin, for the cells whose page the table has no slot for
    k::QsaAttnPools view_as(const int32_t* tab, bool host) const {
        k::QsaAttnPools p;
        p.page_table = tab;
        p.k_q = k; p.v_q = v; p.k_scale = ks; p.v_scale = vs;
        if (host) {
            p.host_k_q = hk; p.host_v_q = hv; p.host_k_scale = hks; p.host_v_scale = hvs;
        }
        return p;
    }
    void make(int64_t rows, const std::vector<int32_t>& tab, std::mt19937& rng, bool host = false) {
        std::vector<int8_t> c((size_t) (rows * 256)), c2((size_t) (rows * 256));
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        for (auto& x : c2) x = (int8_t) ((int) (rng() % 255u) - 127);
        std::vector<uint16_t> sc((size_t) (rows * (256 / k::KV_Q8_GROUP))), sc2(sc.size());
        for (auto& x : sc) x = f16_scale_q8(rng());
        for (auto& x : sc2) x = f16_scale_q8(rng());
        k = upload(c);
        v = upload(c2);
        ks = upload(sc);
        vs = upload(sc2);
        table = upload(tab);
        if (host) {   // the same bytes in pinned, mapped host memory
            hk = pin(c, &hraw[0]);
            hv = pin(c2, &hraw[1]);
            hks = pin(sc, &hraw[2]);
            hvs = pin(sc2, &hraw[3]);
        }
    }
    void free() {
        for (void* p : {(void*) k, (void*) v, (void*) ks, (void*) vs, (void*) table}) ck(cudaFree(p), "free pools");
        for (void* p : hraw)
            if (p) ck(cudaFreeHost(p), "free host twin");
    }
};

// `call`'s launches on the bench stream as a replayed graph of `reps` back-to-back calls (call (n % copies) for the n-th)
struct Graph {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t x = nullptr;
    int copies = 1;
    // false: the stream is not capturing afterwards (the launch cannot be captured) and nothing is left behind
    bool capture(const std::function<void(int)>& call, int reps, int copies_) {
        copies = copies_;
        ck(cudaStreamSynchronize(st), "before capture");
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        for (int n = 0; n < reps; ++n) call(n % copies);
        cudaError_t e = cudaStreamEndCapture(st, &g);
        if (e != cudaSuccess) { cudaGetLastError(); g = nullptr; return false; }
        e = cudaGraphInstantiate(&x, g, 0);
        if (e != cudaSuccess) { cudaGetLastError(); cudaGraphDestroy(g); g = nullptr; return false; }
        return true;
    }
    void launch() const { ck(cudaGraphLaunch(x, st), "graph launch"); }
    ~Graph() {
        if (x) cudaGraphExecDestroy(x);
        if (g) cudaGraphDestroy(g);
    }
};

struct Arm {
    std::string name;
    std::function<void(int)> call;   // call i of a timed run
    int per_call = 1;                // the kernel calls one `call` holds (a graph of several)
    std::vector<double> us;
};
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}
// the arms interleaved: every round warms each arm and times `iters` back-to-back calls of it
void time_arms(std::vector<Arm>& arms, int iters, int rounds) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    // the card clocks down between runs (300 MHz): the first arm for ~100 ms brings it up before anything is timed
    for (int i = 0; i < 2000 && !arms.empty(); ++i) arms[0].call(i);
    ck(cudaStreamSynchronize(st), "warm");
    for (int r = 0; r < rounds; ++r)
        for (Arm& a : arms) {
            for (int i = 0; i < 8; ++i) a.call(i);
            ck(cudaStreamSynchronize(st), "warm");
            ck(cudaEventRecord(e0, st), "record");
            for (int i = 0; i < iters; ++i) a.call(i);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            a.us.push_back(1000.0 * ms / (iters * a.per_call));
        }
    ck(cudaEventDestroy(e0), "event");
    ck(cudaEventDestroy(e1), "event");
}
void print_arms(const std::vector<Arm>& arms, const char* head) {
    std::printf("%s\n", head);
    for (const Arm& a : arms)
        std::printf("    %-44s median %8.2f us  min %8.2f us\n", a.name.c_str(), median(a.us),
                    *std::min_element(a.us.begin(), a.us.end()));
}

constexpr int MAXT = 4;
constexpr int kReps = 8;   // the calls a replayed graph holds

struct Setup {
    k::QsaShapes s = k::qsa_real_shapes();
    int64_t NH = 0, HD = 0, NKV = 0, PS = 0, IQ = 0, ID = 0;
    int64_t max_cells = 262144, max_blocks = 0, cap = 0, n_table = 0;
    float *pooled = nullptr, *dead = nullptr, *q_idx = nullptr, *scores = nullptr, *q = nullptr;
    int32_t *steps = nullptr, *ids = nullptr;
    std::vector<int32_t> host_ids, host_steps;

    void init(int64_t ctx, std::mt19937& rng) {
        NH = s.n_head; HD = s.head_dim; NKV = s.n_head_kv; PS = s.page_size; IQ = s.idx_n_head; ID = s.idx_dim;
        max_blocks = max_cells / s.idx_block + 2;   // verify.cpp: max_blocks_
        cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        n_table = max_cells / PS;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        // the pooled keys of the blocks the rows reach (a score row keeps the capacity's stride)
        std::vector<float> hp((size_t) ((ctx / s.idx_block + 2) * ID));
        for (auto& x : hp) x = nd(rng) * 0.09f;
        pooled = upload(hp);
        hp.clear(); hp.shrink_to_fit();
        std::vector<float> hd((size_t) ID);
        for (auto& x : hd) x = nd(rng) * 0.09f;
        dead = upload(hd);
        // the rows' indexer queries: one query perturbed a little per row, so the selections overlap as a window's do
        std::vector<float> hq0((size_t) (IQ * ID)), hqi((size_t) (MAXT * IQ * ID));
        for (auto& x : hq0) x = nd(rng);
        for (int t = 0; t < MAXT; ++t)
            for (int64_t i = 0; i < IQ * ID; ++i) hqi[(size_t) (t * IQ * ID + i)] = hq0[(size_t) i] + 0.15f * nd(rng);
        q_idx = upload(hqi);
        host_steps.assign((size_t) (MAXT * k::kStepCount), 0);
        for (int t = 0; t < MAXT; ++t) {
            const int64_t pos = ctx + t, n_kv = pos + 1;
            int32_t* r = host_steps.data() + (size_t) t * k::kStepCount;
            r[k::kStepPos] = (int32_t) pos;
            r[k::kStepNKv] = (int32_t) n_kv;
            r[k::kStepNBid] = (int32_t) (n_kv / s.idx_block);
            r[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
        }
        steps = upload(host_steps);
        scores = dalloc<float>((size_t) (MAXT * max_blocks));
        ids = dalloc<int32_t>((size_t) (MAXT * cap));
        k::qsa_block_scores(pooled, dead, q_idx, steps, MAXT, max_blocks, s, scores, st);
        k::qsa_block_topk(scores, steps, MAXT, max_blocks, cap, s, ids, st);
        ck(cudaStreamSynchronize(st), "selection");
        host_ids = download(ids, (size_t) (MAXT * cap));
        std::vector<float> hq((size_t) (MAXT * NH * HD));
        for (auto& x : hq) x = nd(rng);
        q = upload(hq);
        // the card is the live server's (under 200 MB free beside the desktop): the selection's inputs go once the ids
        // exist; the scores stay for the top-k
        for (float* p : {pooled, dead, q_idx}) ck(cudaFree(p), "free");
        pooled = dead = q_idx = nullptr;
    }
};

// ---- attn: the chunk pass and the merge at the window's shapes
void bench_attn(Setup& S, int iters, int rounds, int copies, bool variants, std::mt19937& rng) {
    const k::QsaShapes& s = S.s;
    const int64_t width = S.host_steps[k::kStepWidth];
    // the blocks the rows select, into a resident pool of >= 1024 slots (a slot per block: nothing masked)
    std::vector<int32_t> blocks;
    std::vector<std::set<int32_t>> per_row(MAXT);
    for (int t = 0; t < MAXT; ++t)
        for (int64_t j = 0; j < width; ++j) {
            const int32_t b = S.host_ids[(size_t) (t * S.cap + j)] / (int32_t) S.PS;
            per_row[t].insert(b);
            blocks.push_back(b);
        }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    std::printf("  selections: width %lld a row, %zu blocks a row; union of the %d rows %zu blocks\n", (long long) width,
                per_row[0].size(), MAXT, blocks.size());
    const int64_t n_slots = std::max<int64_t>(1024, (int64_t) blocks.size());
    const int64_t rows = n_slots * S.NKV * S.PS;
    std::vector<Pools> pools((size_t) copies);
    for (int c = 0; c < copies; ++c) {
        std::vector<int32_t> perm((size_t) n_slots);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> tab((size_t) S.n_table, -1);
        for (size_t i = 0; i < blocks.size(); ++i) tab[(size_t) blocks[i]] = perm[i];
        pools[(size_t) c].make(rows, tab, rng);
    }
    std::printf("  pools: %d copies of %lld slots (%.1f MB each with the page table)\n", copies, (long long) n_slots,
                (double) (rows * 2 * (256 + 8) + S.n_table * 4) / 1e6);
    const uint64_t stride = k::qsa_decode_attn_scratch_floats(S.cap, s);
    float* scr_a = dalloc<float>((size_t) (stride * MAXT));
    float* scr_b = dalloc<float>((size_t) (stride * MAXT));
    float* out_a = dalloc<float>((size_t) (MAXT * S.NH * S.HD));
    float* out_b = dalloc<float>((size_t) (MAXT * S.NH * S.HD));
    const size_t scr_bytes = (size_t) stride * MAXT * 4, out_bytes = (size_t) (MAXT * S.NH * S.HD) * 4;
    const int n_var = variants ? 2 : 1;

    for (int T = 1; T <= MAXT; ++T) {
        // bitwise at this shape: v3 vs every TU variant, partials and outputs (both merges)
        const k::QsaAttnPools p0 = pools[0].view();
        ck(cudaMemset(scr_a, 0xFF, scr_bytes), "nan");
        k::qsa_decode_attn_chunks_only(S.q, p0, S.ids, S.steps, S.cap, s, scr_a, T, 2, st);
        k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_a, out_a, T, 0, st);
        for (int v = 0; v < n_var; ++v) {
            ck(cudaMemset(scr_b, 0xFF, scr_bytes), "nan");
            k::qsa_decode_attn_chunks_only(S.q, p0, S.ids, S.steps, S.cap, s, scr_b, T, 3 + v, st);
            ck(cudaStreamSynchronize(st), "attn bitwise");
            char what[96];
            std::snprintf(what, sizeof what, "T=%d tu%d partials vs v3", T, v);
            same_bytes(scr_a, scr_b, scr_bytes, what);
            for (int v2 = 0; v2 < 2; ++v2) {
                ck(cudaMemset(out_b, 0x7F, out_bytes), "fill");
                k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_b, out_b, T, v2, st);
                ck(cudaStreamSynchronize(st), "attn bitwise");
                std::snprintf(what, sizeof what, "T=%d tu%d + merge v%d vs v3 + merge v1", T, v, v2 + 1);
                same_bytes(out_a, out_b, (size_t) T * (size_t) (S.NH * S.HD) * 4, what);   // T queries' heads
            }
        }
        std::vector<Arm> arms;
        auto chunks = [&, T](int kernel) {
            return [&, T, kernel](int i) {
                k::qsa_decode_attn_chunks_only(S.q, pools[(size_t) (i % copies)].view(), S.ids, S.steps, S.cap, s, scr_a, T,
                                               kernel, st);
            };
        };
        auto attn_old = [&, T](int i) {
            k::qsa_decode_attn_chunks_only(S.q, pools[(size_t) (i % copies)].view(), S.ids, S.steps, S.cap, s, scr_a, T, 2, st);
            k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_a, out_a, T, 0, st);
        };
        auto attn_new = [&, T](int i) {
            k::qsa_decode_attn_chunks_only(S.q, pools[(size_t) (i % copies)].view(), S.ids, S.steps, S.cap, s, scr_a, T, 3, st);
            k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_a, out_a, T, 1, st);
        };
        arms.push_back({"chunks v3 (old)", chunks(2), 1, {}});
        for (int v = 0; v < n_var; ++v) arms.push_back({"chunks tu" + std::to_string(v) + (v == 0 ? " (new)" : ""), chunks(3 + v), 1, {}});
        arms.push_back({"merge v1 (old)", [&, T](int) { k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_a, out_a, T, 0, st); }, 1, {}});
        arms.push_back({"merge v2 (new)", [&, T](int) { k::qsa_decode_attn_merge_only(S.steps, S.cap, s, scr_a, out_a, T, 1, st); }, 1, {}});
        arms.push_back({"attention v3 + merge v1 (old)", attn_old, 1, {}});
        arms.push_back({"attention tu0 + merge v2 (new)", attn_new, 1, {}});
        // the same two as the engine replays them: graphs of kReps calls
        Graph go, gn;
        if (go.capture(attn_old, kReps, copies))
            arms.push_back({"attention old, graph of 8 calls", [&](int) { go.launch(); }, kReps, {}});
        if (gn.capture(attn_new, kReps, copies))
            arms.push_back({"attention new, graph of 8 calls", [&](int) { gn.launch(); }, kReps, {}});
        time_arms(arms, iters, rounds);
        char head[96];
        std::snprintf(head, sizeof head, "  T=%d (cap %lld, width %lld):", T, (long long) S.cap, (long long) width);
        print_arms(arms, head);
    }
    ck(cudaFree(scr_b), "free");
    ck(cudaFree(out_b), "free");
    for (Pools& p : pools) p.free();

    // the drafter's dense window: one query over 32768 consecutive cells (its ring pool of 8192 pages, one copy)
    {
        const int64_t win = 32768, pages = win / S.PS;
        std::vector<int32_t> tab((size_t) S.n_table);
        for (int64_t b = 0; b < S.n_table; ++b) tab[(size_t) b] = (int32_t) (b % pages);
        Pools ring;
        ring.make(pages * S.NKV * S.PS, tab, rng);
        const int64_t ctx = S.host_steps[k::kStepPos];
        std::vector<int32_t> hid((size_t) win), hst(S.host_steps.begin(), S.host_steps.begin() + k::kStepCount);
        for (int64_t j = 0; j < win; ++j) hid[(size_t) j] = (int32_t) (ctx + 1 - win + j);
        hst[k::kStepWidth] = (int32_t) win;
        int32_t* d_ids = upload(hid);
        int32_t* d_st = upload(hst);
        const uint64_t dstride = k::qsa_decode_attn_scratch_floats(win, s);
        float* da = dalloc<float>((size_t) dstride);
        float* db = dalloc<float>((size_t) dstride);
        ck(cudaMemset(da, 0xFF, (size_t) dstride * 4), "nan");
        k::qsa_decode_attn_chunks_only(S.q, ring.view(), d_ids, d_st, win, s, da, 1, 2, st);
        ck(cudaMemset(db, 0xFF, (size_t) dstride * 4), "nan");
        k::qsa_decode_attn_chunks_only(S.q, ring.view(), d_ids, d_st, win, s, db, 1, 3, st);
        ck(cudaStreamSynchronize(st), "dense");
        same_bytes(da, db, (size_t) dstride * 4, "drafter window tu0 partials vs v3");
        ck(cudaFree(db), "free");
        std::vector<Arm> arms;
        auto old_dense = [&](int) { k::qsa_decode_attn_chunks_only(S.q, ring.view(), d_ids, d_st, win, s, da, 1, 2, st); };
        auto new_dense = [&](int) { k::qsa_decode_attn_chunks_only(S.q, ring.view(), d_ids, d_st, win, s, da, 1, 3, st); };
        arms.push_back({"chunks v3 (old)", old_dense, 1, {}});
        arms.push_back({"chunks tu0 (new)", new_dense, 1, {}});
        if (variants)
            arms.push_back({"chunks tu1", [&](int) { k::qsa_decode_attn_chunks_only(S.q, ring.view(), d_ids, d_st, win, s, da, 1, 4, st); }, 1, {}});
        arms.push_back({"merge v1 (old)", [&](int) { k::qsa_decode_attn_merge_only(d_st, win, s, da, out_a, 1, 0, st); }, 1, {}});
        arms.push_back({"merge v2 (new)", [&](int) { k::qsa_decode_attn_merge_only(d_st, win, s, da, out_a, 1, 1, st); }, 1, {}});
        time_arms(arms, std::max(5, iters / 4), rounds);
        print_arms(arms, "  the drafter's window (1 query, cap 32768, 32768 consecutive cells):");
        ring.free();
        for (void* p : {(void*) d_ids, (void*) d_st, (void*) da}) ck(cudaFree(p), "free");
    }
    ck(cudaFree(out_a), "free");
    ck(cudaFree(scr_a), "free");
}

// ---- scores: decode block_scores_halve_kernel old (grid 256, unroll 1) vs TU106 (grid 144/72, unroll 1/2/3), cold pooled
void bench_scores(Setup& S, int64_t ctx, int iters, int rounds, int copies, std::mt19937& rng) {
    const k::QsaShapes& s = S.s;
    const int64_t nb_alloc = ctx / s.idx_block + 2;
    const size_t p_elems = (size_t) (nb_alloc * S.ID);
    // cap copies so pooled buffers stay under ~90 MB even at 150K context
    const int sc_copies = std::max(1, std::min(copies, (int) (90000000ull / std::max<size_t>(1, p_elems * 4))));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hp(p_elems), hd((size_t) S.ID), hqi((size_t) (MAXT * S.IQ * S.ID));
    for (auto& x : hp) x = nd(rng) * 0.09f;
    for (auto& x : hd) x = nd(rng) * 0.09f;
    for (auto& x : hqi) x = nd(rng);
    std::vector<float*> dp((size_t) sc_copies, nullptr);
    for (int c = 0; c < sc_copies; ++c) dp[(size_t) c] = upload(hp);
    float* dd = upload(hd);
    float* dqi = upload(hqi);
    float* sc_a = dalloc<float>((size_t) (MAXT * S.max_blocks));
    float* sc_b = dalloc<float>((size_t) (MAXT * S.max_blocks));
    std::printf("  scores pooled: %d copies of %.1f MB (ctx %lld, %lld blocks)\n", sc_copies,
                (double) (p_elems * 4) / 1e6, (long long) ctx, (long long) nb_alloc);
    for (int T = 1; T <= MAXT; ++T) {
        const size_t bytes = (size_t) (T * S.max_blocks) * 4;
        ck(cudaMemset(sc_a, 0, bytes), "zero");
        ck(cudaMemset(sc_b, 0, bytes), "zero");
        const bool a = k::qsa_block_scores_variant(dp[0], dd, dqi, S.steps, T, S.max_blocks, s, sc_a, st, 0);
        const bool b = k::qsa_block_scores_variant(dp[0], dd, dqi, S.steps, T, S.max_blocks, s, sc_b, st, 1);
        ck(cudaStreamSynchronize(st), "scores bitwise");
        char head[96], what[96];
        std::snprintf(head, sizeof head, "  T=%d (scores, ctx %lld):", T, (long long) ctx);
        if (!a || !b) { std::printf("%s refused\n", head); continue; }
        std::snprintf(what, sizeof what, "T=%d scores TU106 vs halve-256", T);
        same_bytes(sc_a, sc_b, bytes, what);
        std::vector<Arm> arms;
        arms.push_back({"scores halve g=256 u=1 (old)",
                        [&, T](int i) { k::qsa_block_scores_variant(dp[(size_t) (i % sc_copies)], dd, dqi, S.steps, T, S.max_blocks, s, sc_a, st, 0); },
                        1, {}});
        arms.push_back({"scores TU106 g=144/72 u=1/2/3 (new)",
                        [&, T](int i) { k::qsa_block_scores_variant(dp[(size_t) (i % sc_copies)], dd, dqi, S.steps, T, S.max_blocks, s, sc_a, st, 1); },
                        1, {}});
        time_arms(arms, iters, rounds);
        print_arms(arms, head);
    }
    for (float* p : dp) ck(cudaFree(p), "free");
    for (float* p : {dd, dqi, sc_a, sc_b}) ck(cudaFree(p), "free");
}

// ---- topk: the decode top-k's split kernels against the TU106 cooperative kernel, streamed and replayed as graphs
void bench_topk(Setup& S, int iters, int rounds) {
    for (int T = 1; T <= MAXT; ++T) {
        const size_t bytes = (size_t) (T * S.cap) * 4;
        int32_t* ib = dalloc<int32_t>((size_t) (T * S.cap));
        ck(cudaMemset(S.ids, 0x7F, bytes), "fill");
        ck(cudaMemset(ib, 0x7F, bytes), "fill");
        const bool a = k::qsa_block_topk_variant(S.scores, S.steps, T, S.max_blocks, S.cap, S.ids, st, 0);
        const bool b = k::qsa_block_topk_variant(S.scores, S.steps, T, S.max_blocks, S.cap, ib, st, 1);
        ck(cudaStreamSynchronize(st), "topk bitwise");
        char head[96];
        std::snprintf(head, sizeof head, "  T=%d (max_blocks %lld):", T, (long long) S.max_blocks);
        if (!a || !b) {
            std::printf("%s split kernels %s, cooperative kernel %s: not compared\n", head, a ? "launched" : "refused",
                        b ? "launched" : "refused");
            ck(cudaFree(ib), "free");
            continue;
        }
        char what[96];
        std::snprintf(what, sizeof what, "T=%d topk cooperative vs split ids", T);
        same_bytes(S.ids, ib, bytes, what);
        std::vector<Arm> arms;
        auto split = [&, T](int) { k::qsa_block_topk_variant(S.scores, S.steps, T, S.max_blocks, S.cap, S.ids, st, 0); };
        auto coop = [&, T](int) { k::qsa_block_topk_variant(S.scores, S.steps, T, S.max_blocks, S.cap, S.ids, st, 1); };
        arms.push_back({"topk split: memset + 6 kernels (old)", split, 1, {}});
        arms.push_back({"topk cooperative kernel (new)", coop, 1, {}});
        Graph gs, gc;
        const bool cs = gs.capture(split, kReps, 1), cc = gc.capture(coop, kReps, 1);
        if (cs) arms.push_back({"topk split, graph of 8 calls (old)", [&](int) { gs.launch(); }, kReps, {}});
        if (cc) arms.push_back({"topk cooperative, graph of 8 calls (new)", [&](int) { gc.launch(); }, kReps, {}});
        if (!cs || !cc) std::printf("  graph capture: split %s, cooperative %s\n", cs ? "ok" : "REFUSED", cc ? "ok" : "REFUSED");
        time_arms(arms, iters, rounds);
        print_arms(arms, head);
        ck(cudaFree(ib), "free");
    }
}

// ---- sweep: the chunk kernels bitwise over the shapes qsa_merge_daily_parity covers (int8)
constexpr int64_t kCells = 16384, kHole = 8192;   // the cells the sweep addresses; 64 unresident pages from kHole
void selection(int32_t* ids, int64_t cap, int width, int shape, std::mt19937& rng) {
    const int64_t w = std::max<int64_t>(0, std::min<int64_t>(width, cap));
    if (shape == 0) {   // the drafter's window: consecutive cells, often across the unresident run
        int64_t start;
        if (rng() % 2 == 0) start = std::max<int64_t>(0, kHole - 64 * (int64_t) (rng() % 8));
        else start = (int64_t) (rng() % (uint32_t) (kCells - std::max<int64_t>(std::min<int64_t>(w, kCells - 1), 1)));
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) ((start + j) % kCells);
    } else if (shape == 1) {   // the indexer's: ascending with gaps
        std::vector<int32_t> v((size_t) cap);
        for (auto& x : v) x = (int32_t) (rng() % (uint32_t) kCells);
        std::sort(v.begin(), v.begin() + w);
        std::copy(v.begin(), v.end(), ids);
    } else {   // unordered, with repeats
        for (int64_t j = 0; j < cap; ++j) ids[j] = (int32_t) (rng() % (uint32_t) kCells);
    }
}

void sweep(const k::QsaShapes& s, std::mt19937& rng) {
    const int64_t PS = s.page_size, pages = kCells / PS, NH = s.n_head, HD = s.head_dim;
    std::vector<int32_t> tab((size_t) pages);
    std::iota(tab.begin(), tab.end(), 0);
    std::shuffle(tab.begin(), tab.end(), rng);
    for (auto& x : tab)
        if (rng() % 32u == 0) x = -1;
    for (int64_t i = kHole / PS; i < (kHole + 256) / PS; ++i) tab[(size_t) i] = -1;
    // the same pool in the identity layout: every page resident (the reference), and with the holes above beside a host copy
    std::vector<int32_t> tab_id((size_t) pages), tab_holes((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) {
        tab_id[(size_t) i] = (int32_t) i;
        tab_holes[(size_t) i] = tab[(size_t) i] < 0 ? -1 : (int32_t) i;
    }
    int32_t* d_id = upload(tab_id);
    int32_t* d_holes = upload(tab_holes);
    Pools pl;
    pl.make(pages * s.n_head_kv * PS, tab, rng, true);
    constexpr int kMaxQ = 4;
    const int64_t big = 32768, big_q = 1;   // the drafter's cap at one query (VRAM)
    const uint64_t scr_floats = std::max<uint64_t>(k::qsa_decode_attn_scratch_floats(2112, s) * kMaxQ,
                                                   k::qsa_decode_attn_scratch_floats(big, s) * big_q);
    float* scr[3];
    for (auto& p : scr) p = dalloc<float>((size_t) scr_floats);
    float* out[3];
    for (auto& p : out) p = dalloc<float>((size_t) (kMaxQ * NH * HD));
    float* q = dalloc<float>((size_t) (kMaxQ * NH * HD));
    int32_t* ids = dalloc<int32_t>((size_t) (kMaxQ * big));
    int32_t* steps = dalloc<int32_t>((size_t) (kMaxQ * k::kStepCount));
    const int32_t widths[] = {-1, 0, 1, 63, 64, 65, 1023, 1024, 1025, 2051, 4096, 16383, 16384, 16385, 32768,
                              std::numeric_limits<int32_t>::max()};
    const int n_widths = (int) (sizeof(widths) / sizeof(widths[0]));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const long long failed0 = g_failed, cases0 = g_cases;
    int n_cases = 0;
    for (int64_t cap : {(int64_t) 2051, (int64_t) 2112, big}) {
        for (int n_q = 1; n_q <= (cap == big ? (int) big_q : kMaxQ); ++n_q) {
            for (int wc = 0; wc < n_widths + 3; ++wc) {
                std::vector<int32_t> w;
                for (int i = 0; i < n_q; ++i) w.push_back(wc < n_widths ? widths[wc] : widths[rng() % (uint32_t) n_widths]);
                if (cap % 64 != 0 && std::any_of(w.begin(), w.end(), [cap](int32_t x) { return (int64_t) x > cap; })) continue;
                std::vector<float> hq((size_t) (n_q * NH * HD));
                for (auto& x : hq) x = nd(rng);
                ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
                std::vector<int32_t> hid((size_t) (n_q * cap)), hst((size_t) (n_q * k::kStepCount), 0);
                for (int i = 0; i < n_q; ++i) {
                    selection(hid.data() + (size_t) i * cap, cap, w[(size_t) i], (int) (rng() % 3u), rng);
                    hst[(size_t) i * k::kStepCount + k::kStepWidth] = w[(size_t) i];
                }
                ck(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "ids");
                ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
                const size_t sb = (size_t) k::qsa_decode_attn_scratch_floats(cap, s) * (size_t) n_q * 4;
                const size_t ob = (size_t) (n_q * NH * HD) * 4;
                const int kern[3] = {0, 2, 3};   // upstream attn_chunk_kernel, v3, TU
                for (int a = 0; a < 3; ++a) {
                    ck(cudaMemset(scr[a], 0xFF, sb), "nan");
                    ck(cudaMemset(out[a], 0x7F, ob), "fill");
                    k::qsa_decode_attn_chunks_only(q, pl.view(), ids, steps, cap, s, scr[a], n_q, kern[a], st);
                    k::qsa_decode_attn_merge_only(steps, cap, s, scr[a], out[a], n_q, a == 2 ? 1 : 0, st);
                }
                ck(cudaStreamSynchronize(st), "sweep");
                char what[160];
                std::snprintf(what, sizeof what, "sweep cap %lld n_q %d widths[0] %d: tu partials vs v3", (long long) cap, n_q, w[0]);
                same_bytes(scr[1], scr[2], sb, what);
                std::snprintf(what, sizeof what, "sweep cap %lld n_q %d widths[0] %d: v3 partials vs upstream", (long long) cap, n_q, w[0]);
                same_bytes(scr[0], scr[1], sb, what);
                std::snprintf(what, sizeof what, "sweep cap %lld n_q %d widths[0] %d: tu + merge v2 vs upstream + merge v1", (long long) cap, n_q, w[0]);
                same_bytes(out[0], out[2], ob, what);
                // the cells of blocks without a slot read from the host copy (a streamed layer's overflow): the TU kernel
                // through the holed identity table with the host twin, against upstream's kernel with every page resident
                ck(cudaMemset(scr[0], 0xFF, sb), "nan");
                ck(cudaMemset(out[0], 0x7F, ob), "fill");
                k::qsa_decode_attn_chunks_only(q, pl.view_as(d_id, false), ids, steps, cap, s, scr[0], n_q, 0, st);
                k::qsa_decode_attn_merge_only(steps, cap, s, scr[0], out[0], n_q, 0, st);
                ck(cudaMemset(scr[2], 0xFF, sb), "nan");
                ck(cudaMemset(out[2], 0x7F, ob), "fill");
                k::qsa_decode_attn_chunks_only(q, pl.view_as(d_holes, true), ids, steps, cap, s, scr[2], n_q, 3, st);
                k::qsa_decode_attn_merge_only(steps, cap, s, scr[2], out[2], n_q, 1, st);
                ck(cudaStreamSynchronize(st), "sweep");
                std::snprintf(what, sizeof what, "sweep cap %lld n_q %d widths[0] %d: tu partials from the host copy vs resident upstream", (long long) cap, n_q, w[0]);
                same_bytes(scr[0], scr[2], sb, what);
                std::snprintf(what, sizeof what, "sweep cap %lld n_q %d widths[0] %d: tu from the host copy + merge v2 vs resident upstream + merge v1", (long long) cap, n_q, w[0]);
                same_bytes(out[0], out[2], ob, what);
                ++n_cases;
            }
        }
    }
    std::printf("  sweep: %d cases, %lld comparisons, %lld differ\n", n_cases, g_cases - cases0, g_failed - failed0);
    pl.free();
    for (void* p : {(void*) scr[0], (void*) scr[1], (void*) scr[2], (void*) out[0], (void*) out[1], (void*) out[2], (void*) q,
                    (void*) ids, (void*) steps, (void*) d_id, (void*) d_holes})
        ck(cudaFree(p), "free");
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, iters = 50, rounds = 7, copies = 4;
    int64_t ctx = 131072;
    std::string only;
    bool variants = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--copies") == 0 && i + 1 < argc) copies = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (std::strcmp(argv[i], "--variants") == 0) variants = true;
        else {
            std::fprintf(stderr, "usage: qsa_tu106_bench [--device N] [--ctx 131072] [--iters 50] [--rounds 7] [--copies 4] "
                                 "[--only attn|scores|topk|sweep] [--variants]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    ck(cudaStreamCreate(&st), "stream");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const k::QsaShapes s = k::qsa_real_shapes();
    std::printf("qsa_tu106_bench on device %d (%s, %d.%d, %d SMs, %.0f MiB free): %lld query heads / %lld KV heads x %lld, "
                "context %lld, %d iterations x %d rounds, %d pool copies\n",
                device, prop.name, prop.major, prop.minor, prop.multiProcessorCount, (double) free_b / 1048576.0,
                (long long) s.n_head, (long long) s.n_head_kv, (long long) s.head_dim, (long long) ctx, iters, rounds, copies);
    std::mt19937 rng(20261212u);
    if (only.empty() || only == "attn" || only == "scores" || only == "topk") {
        Setup S;
        S.init(ctx, rng);
        if (only.empty() || only == "attn") bench_attn(S, iters, rounds, copies, variants, rng);
        if (only.empty() || only == "scores") bench_scores(S, ctx, iters, rounds, copies, rng);
        if (only.empty() || only == "topk") bench_topk(S, iters, rounds);
        for (void* p : {(void*) S.scores, (void*) S.q, (void*) S.steps, (void*) S.ids}) ck(cudaFree(p), "free");
    }
    if (only.empty() || only == "sweep") sweep(s, rng);
    std::printf("qsa_tu106_bench: %lld comparisons, %lld differ -> %s\n", g_cases, g_failed,
                g_failed ? "FAIL" : "bit-identical");
    return g_failed ? 1 : 0;
}
