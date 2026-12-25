// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
//   5. a host copy registered in pieces (STRATA_KV_HOST_LAZY=1) stages and ring-restores across a piece's end.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/core/host_ranges.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

#if defined(__linux__)
struct LazyMapping {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    std::vector<uint8_t*> pieces;
};

template <typename T> T* lalloc(size_t n, std::vector<LazyMapping>& owned) {
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t pg = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    const size_t bytes = (n * sizeof(T) + 64 + pg - 1) & ~(pg - 1);
    const size_t piece = ((bytes / 8) + pg - 1) & ~(pg - 1);
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { std::fprintf(stderr, "lazy copy: mmap failed\n"); std::exit(2); }
    uint8_t* h = static_cast<uint8_t*>(m);
    for (size_t i = 0; i < bytes; ++i) h[i] = static_cast<uint8_t>(i * 131 + i / 4096);
    LazyMapping lm{h, bytes, {}};
    for (size_t at = 0; at < bytes; at += piece) {
        const size_t len = std::min(piece, bytes - at);
        ck(cudaHostRegister(h + at, len, cudaHostRegisterPortable | cudaHostRegisterMapped), "register");
        strata::core::note_registered_range(h + at, len);
        lm.pieces.push_back(h + at);
    }
    void* d = nullptr;
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    if (d != static_cast<void*>(h)) {
        std::fprintf(stderr, "lazy copy: the mapped copy is not at its host address\n");
        std::exit(2);
    }
    owned.push_back(std::move(lm));
    return reinterpret_cast<T*>(h);
}
#endif

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    bool lazy = false;
    std::vector<std::pair<const uint8_t*, size_t>> arrays;
#if defined(__linux__)
    std::vector<LazyMapping> lazy_owned;
    ~Pools() {
        for (const auto& lm : lazy_owned) {
            for (uint8_t* pc : lm.pieces) {
                (void) cudaHostUnregister(pc);
                strata::core::forget_registered_range(pc);
            }
            (void) munmap(lm.ptr, lm.bytes);
        }
    }
#endif
    template <typename T> T* take(size_t n, bool host) {
#if defined(__linux__)
        T* q = !host ? dalloc<T>(n) : lazy ? lalloc<T>(n, lazy_owned) : halloc<T>(n);
#else
        T* q = host ? halloc<T>(n) : dalloc<T>(n);
#endif
        arrays.push_back({reinterpret_cast<const uint8_t*>(q), n * sizeof(T)});
        return q;
    }
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = take<int8_t>(rows * s.head_dim, host);
            p.k_scale = take<uint16_t>(rows * 4, host);
            p.v_q4 = take<uint8_t>(b, host);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = take<uint8_t>(b, host);
            p.v_q4 = take<uint8_t>(b, host);
        } else if (fmt == k::kKvInt8) {
            p.k_q = take<int8_t>(rows * s.head_dim, host);
            p.v_q = take<int8_t>(rows * s.head_dim, host);
            p.k_scale = take<uint16_t>(rows * 4, host);
            p.v_scale = take<uint16_t>(rows * 4, host);
        } else {
            p.k_pool = take<uint16_t>(rows * s.head_dim, host);
            p.v_pool = take<uint16_t>(rows * s.head_dim, host);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    uint64_t expected_lookups = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            for (int64_t i = 0; i < width; ++i)
                if (i == 0 || (sel[(size_t) i] / s.page_size) != (sel[(size_t) (i - 1)] / s.page_size)) ++expected_lookups;
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups (expected %llu), %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) expected_lookups,
                (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.lookups != expected_lookups ||
        c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
#if defined(__linux__)
    // 5. STRATA_KV_HOST_LAZY's layout: a host copy registered in 8 ranges stages whole and ring-restores blocks
    //    spanning a registration boundary byte for byte (HIP refuses one copy across two ranges).
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools lazy, stage, ring;
        lazy.lazy = true;
        lazy.alloc(n_blocks, s, fmt, true);
        stage.alloc(n_blocks, s, fmt, false);
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_stage_from_host(stage.attn(ident), lazy.p, fmt, n_blocks, s, nullptr);
        k::kv_ring_restore(ring.attn(rt), lazy.p, fmt, b0, b1, R, s, nullptr);
        ck(cudaDeviceSynchronize(), "lazy");
        int wrong = 0;
        // Also exercise the D2H write direction across the 8 registered host ranges via kv_unstage_to_host.
        // Sentinel-fill lazy_dst before unstage so the memcmp cannot pass vacuously on pre-populated bytes.
        Pools lazy_dst;
        lazy_dst.lazy = true;
        lazy_dst.alloc(n_blocks, s, fmt, true);
        for (const auto& lm : lazy_dst.lazy_owned)
            std::memset(lm.ptr, 0xA5, lm.bytes);
        k::kv_unstage_to_host(stage.attn(ident), lazy_dst.p, fmt, 0, n_blocks, s, nullptr);
        ck(cudaDeviceSynchronize(), "lazy_unstage");
        for (size_t i = 0; i < lazy.arrays.size(); ++i) {
            const size_t bytes = lazy.arrays[i].second, len = bytes / static_cast<size_t>(n_blocks);
            const uint8_t* h = lazy.arrays[i].first;
            std::vector<uint8_t> st(bytes), rg(ring.arrays[i].second);
            ck(cudaMemcpy(st.data(), stage.arrays[i].first, bytes, cudaMemcpyDeviceToHost), "stage");
            ck(cudaMemcpy(rg.data(), ring.arrays[i].first, rg.size(), cudaMemcpyDeviceToHost), "ring");
            wrong += std::memcmp(st.data(), h, bytes) != 0;
            wrong += std::memcmp(lazy_dst.arrays[i].first, h, bytes) != 0;
            for (int64_t b = b0; b < b1; ++b)
                if (std::memcmp(rg.data() + static_cast<size_t>(b % R) * len, h + static_cast<size_t>(b) * len, len) != 0) {
                    ++wrong;
                    break;
                }
        }
        std::printf("  %s lazy host copy in 8 registered ranges: stage + unstage + ring restore %s\n", name,
                    wrong ? "DIFFER" : "identical");
        if (wrong) ++bad;
    }
#endif
    return bad == 0;
}

// 6. Multi-slot grouped resolve (`kv_stream_resolve_groups`), edge widths ({0, 1, 5, 2045} and {2048, 2051}),
//    unaligned row strides (cap = 2051 -> (cap & 3) == 3), mixed formats, and the need == 0 early-exit path.
bool run_groups_and_edges() {
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 12000, n_blocks = (N + 3) / 4, n_slots = 4 * 516 + 200;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);   // 2051: exercises per-row 16B alignment peeling
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    constexpr int NG = 4;
    const int fmts_mixed[NG] = {k::kKvInt8, k::kKvF16, k::kKvQ4, k::kKvHybrid};
    const int fmts_homog[NG] = {k::kKvInt8, k::kKvInt8, k::kKvInt8, k::kKvInt8};

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "g_ident");
    }

    auto count_lookups = [&](const std::vector<int32_t>& hids, int first, int ntok, const std::vector<int32_t>& hst) {
        uint64_t total = 0;
        for (int t = 0; t < ntok; ++t) {
            const int64_t w = hst[(size_t) (first + t) * 4 + 3];
            const int32_t* qi = hids.data() + (size_t) (first + t) * (size_t) cap;
            for (int64_t i = 0; i < w; ++i)
                if (i == 0 || (qi[i] / s.page_size) != (qi[i - 1] / s.page_size)) ++total;
        }
        return total;
    };

    auto run_case = [&](const char* label, const int fmts[NG]) -> bool {
        Pools ref[NG], slots[NG], host[NG];
        k::KvStreamMap m[NG]{};
        for (int g = 0; g < NG; ++g) {
            ref[g].alloc(n_blocks, s, fmts[g], false);
            slots[g].alloc(n_slots, s, fmts[g], false);
            host[g].alloc(n_blocks, s, fmts[g], true);
            m[g].page_table = dalloc<int32_t>(n_blocks);
            m[g].slot_block = dalloc<int32_t>(n_slots);
            m[g].slot_stamp = dalloc<int32_t>(n_slots);
            m[g].slot_ref = dalloc<int32_t>(n_slots);
            m[g].miss_block = dalloc<int32_t>(n_slots);
            m[g].miss_slot = dalloc<int32_t>(n_slots);
            m[g].ctl = dalloc<int32_t>(k::kKvCtlInts);
            m[g].n_blocks = n_blocks;
            m[g].n_slots = n_slots;
            k::kv_stream_reset(m[g], nullptr);
        }
        float* kc = dalloc<float>(H * D);
        float* vc = dalloc<float>(H * D);
        int32_t* step = dalloc<int32_t>(k::kStepCount);
        std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D));
        // Populate host + ref for every group (different data per group).
        for (int64_t pos = 0; pos < N; ++pos) {
            const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
            ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "g_step");
            for (int g = 0; g < NG; ++g) {
                for (auto& x : hk) x = nd(rng) * ((pos % 19 == 0) ? 20.f : 1.f);
                for (auto& x : hv) x = nd(rng);
                ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "g_k");
                ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "g_v");
                append(ref[g], ident, step, kc, vc, s, fmts[g], nullptr);
                append(slots[g], m[g].page_table, step, kc, vc, s, fmts[g], &host[g].p);
            }
        }
        constexpr int TOTAL_Q = 10;   // groups have ntok = {4, 2, 2, 2}
        const int firsts[NG] = {0, 4, 6, 8};
        const int ntoks[NG] = {4, 2, 2, 2};
        // Mix edge widths (0, 1, 5, 2045) in group 0, equal full widths (2051, 2051) in group 1,
        // equal aligned widths (2048, 2048) in group 2, and unaligned unequal widths (2, 7) in group 3.
        const int64_t widths[TOTAL_Q] = {0, 1, 5, 2045, cap, cap, 2048, 2048, 2, 7};
        std::vector<int32_t> hids((size_t) TOTAL_Q * (size_t) cap, 0), hst((size_t) TOTAL_Q * 4, 0);
        for (int t = 0; t < TOTAL_Q; ++t) {
            const int64_t w = widths[t];
            if (w > 0) {
                const std::vector<int32_t> sel = selection(N, w, rng);
                std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            }
            hst[(size_t) t * 4 + 0] = (int32_t) (N - 1);
            hst[(size_t) t * 4 + 1] = (int32_t) N;
            hst[(size_t) t * 4 + 2] = (int32_t) (N / 4);
            hst[(size_t) t * 4 + 3] = (int32_t) w;
        }
        int32_t* ids = dalloc<int32_t>(TOTAL_Q * cap);
        int32_t* steps = dalloc<int32_t>(TOTAL_Q * k::kStepCount);
        float* q = dalloc<float>(TOTAL_Q * NH * D);
        const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dalloc<float>(TOTAL_Q * scr);
        float* out_ref = dalloc<float>(TOTAL_Q * NH * D);
        float* out_str = dalloc<float>(TOTAL_Q * NH * D);
        std::vector<float> hq((size_t) TOTAL_Q * NH * D), a((size_t) TOTAL_Q * NH * D), b2((size_t) TOTAL_Q * NH * D);
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "g_ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "g_steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "g_q");

        k::KvResolveGroups rg{};
        rg.ng = NG;
        for (int g = 0; g < NG; ++g) {
            rg.map[g] = m[g];
            rg.slots[g] = slots[g].attn(m[g].page_table);
            rg.host[g] = host[g].p;
            rg.fmt[g] = fmts[g];
            rg.first[g] = firsts[g];
            rg.ntok[g] = ntoks[g];
        }

        int bad = 0;
        // Pass 1: cold misses; Pass 2: identical selections -> strictly need == 0 (all hits).
        uint64_t prev_misses[NG] = {};
        for (int pass = 0; pass < 2; ++pass) {
            k::kv_stream_resolve_groups(rg, ids, steps, cap, s, nullptr);
            for (int g = 0; g < NG; ++g) {
                const int f = firsts[g], nt = ntoks[g];
                // Skip attention on width=0 query (row 0) by comparing non-zero-width rows.
                for (int t = 0; t < nt; ++t) {
                    if (widths[f + t] == 0) continue;
                    const size_t q_off = (size_t) (f + t) * (size_t) (NH * D);
                    k::qsa_decode_attn_batch(q + q_off, ref[g].attn(ident), ids + (size_t) (f + t) * (size_t) cap,
                                             steps + (size_t) (f + t) * k::kStepCount, cap, s, scratch, out_ref + q_off, 1,
                                             nullptr);
                    k::qsa_decode_attn_batch(q + q_off, slots[g].attn(m[g].page_table),
                                             ids + (size_t) (f + t) * (size_t) cap,
                                             steps + (size_t) (f + t) * k::kStepCount, cap, s, scratch, out_str + q_off, 1,
                                             nullptr);
                }
            }
            ck(cudaDeviceSynchronize(), "g_pass");
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "g_a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "g_b");
            for (int t = 0; t < TOTAL_Q; ++t) {
                if (widths[t] == 0) continue;
                const size_t off = (size_t) t * (size_t) (NH * D);
                if (std::memcmp(a.data() + off, b2.data() + off, (size_t) (NH * D) * 4) != 0) {
                    std::fprintf(stderr, "  groups(%s) pass %d query %d (width=%lld): attention differs\n",
                                 label, pass, t, (long long) widths[t]);
                    ++bad;
                }
            }
            for (int g = 0; g < NG; ++g) {
                const k::KvStreamCounters c = k::kv_stream_counters(m[g]);
                const uint64_t exp_l = count_lookups(hids, firsts[g], ntoks[g], hst) * (uint64_t) (pass + 1);
                if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) (pass + 1) || c.lookups != exp_l) {
                    std::fprintf(stderr, "  groups(%s) pass %d g=%d counters mismatch: calls=%llu lookups=%llu (exp %llu) ovf=%u\n",
                                 label, pass, g, (unsigned long long) c.calls, (unsigned long long) c.lookups,
                                 (unsigned long long) exp_l, c.overflow_count);
                    ++bad;
                }
                if (pass == 0) {
                    if (c.misses == 0) { std::fprintf(stderr, "  groups(%s) pass 0 g=%d had 0 misses\n", label, g); ++bad; }
                    prev_misses[g] = c.misses;
                } else if (c.misses != prev_misses[g]) {
                    std::fprintf(stderr, "  groups(%s) pass 1 g=%d expected 0 new misses, got +%llu\n",
                                 label, g, (unsigned long long) (c.misses - prev_misses[g]));
                    ++bad;
                }
            }
        }
        std::printf("  groups(%s, cap=%lld, edge widths + need==0): %s\n", label, (long long) cap, bad ? "FAIL" : "identical");
        return bad == 0;
    };

    const bool ok1 = run_case("mixed-4fmt", fmts_mixed);
    const bool ok2 = run_case("homog-int8", fmts_homog);
    return ok1 && ok2;
}

// ---- --bench: the decode window's resolve and copy at a long context, STRATA_TU106_QSA_RESOLVE's kernels (core/tu106_qsa.hpp)
// against the ones they replace (both named by `variant`, never the environment).  INT8, a pool of 1024 slots
// (--kv-resident 4096), T rows that share most of their 2048 cells (the base blocks every row takes and a few of its own), a
// host copy of `ctx` cells.  A call is given N misses: before every replay the map is reset from the host to one image (the
// rows' blocks resident but N of them, the other slots filled with blocks nobody selects, the reference bits as a finished
// call leaves them).  An arm is a graph (event, resolve, event, copy, event), as the engine replays it; the events give the
// two kernels' microseconds.  Once per T, N and variant the call is checked: N misses placed, no overflow, the lookups, every
// selected block resident, the map inverting itself, and the N refilled slots byte-identical to the host copy (the slots
// poisoned first).
//
//   kv_stream_parity --bench [--ctx 131072] [--iters 8] [--rounds 5]
struct Pinned {   // a pinned, mapped host array: `h` to fill on the host, `d` for the kernels
    uint8_t* h = nullptr;
    uint8_t* d = nullptr;
    void alloc(size_t bytes, uint64_t salt) {
        ck(cudaHostAlloc((void**) &h, bytes + 64, cudaHostAllocMapped), "hostalloc");
        for (size_t i = 0; i < bytes; ++i) h[i] = (uint8_t) ((i * 2654435761ull + salt * 0x9E3779B97F4A7C15ull) >> 29);
        std::memset(h + bytes, 0, 64);
        ck(cudaHostGetDevicePointer((void**) &d, h, 0), "devptr");
    }
};
template <typename T> std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "fetch");
    return h;
}
double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int bench(int64_t ctx, int iters, int rounds) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t PS = s.page_size, R = s.idx_block, n_blocks = ctx / R + 2, n_slots = 1024;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), rows = s.n_head_kv * PS;
    const int64_t kc = rows * s.head_dim, scl = rows * (s.head_dim / k::KV_Q8_GROUP) * 2;   // a block's code / scale run
    std::mt19937 rng(20261212u);
    Pinned hk, hv, hks, hvs;
    hk.alloc((size_t) n_blocks * kc, 1); hv.alloc((size_t) n_blocks * kc, 2);
    hks.alloc((size_t) n_blocks * scl, 3); hvs.alloc((size_t) n_blocks * scl, 4);
    Pools slots;
    slots.alloc(n_slots, s, k::kKvInt8, false);
    k::KvHostPools host;
    host.k_q = (int8_t*) hk.d; host.v_q = (int8_t*) hv.d;
    host.k_scale = (uint16_t*) hks.d; host.v_scale = (uint16_t*) hvs.d;
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    int32_t* ids = dalloc<int32_t>(4 * cap);
    int32_t* steps = dalloc<int32_t>(4 * k::kStepCount);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    const k::QsaAttnPools view = slots.attn(m.page_table);
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots), stamp((size_t) n_slots, 0), ref((size_t) n_slots);
    int bad = 0;
    const double block_b = (double) (2 * kc + 2 * scl);
    std::printf("kv_stream_parity --bench: context %lld, %lld slots, a block %.0f B; %d replays x %d rounds an arm; "
                "us a call, medians\n", (long long) ctx, (long long) n_slots, block_b, iters, rounds);

    struct Arm {
        const char* name;
        int variant, ctas;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t x = nullptr;
        std::vector<double> res, cop, tot, gtot;
        Arm(const char* n, int v, int c) : name(n), variant(v), ctas(c) {}
    };
    cudaEvent_t ev[3] = {};
    for (auto& e : ev) ck(cudaEventCreate(&e), "event");
    bool warmed = false;
    for (int T = 1; T <= 4; ++T)
        for (int64_t N : {0, 16, 64, 128, 208, 320}) {
            // the rows: 450 blocks every row takes, the rest its own (half recent), one partial block, the tail's cells
            const int64_t n_bid0 = (ctx + 1) / R;
            std::uniform_int_distribution<int64_t> any(0, n_bid0 - 1), recent(std::max<int64_t>(0, n_bid0 - 2048), n_bid0 - 1);
            std::set<int64_t> base, uni;
            while ((int64_t) base.size() < 450) base.insert(rng() % 2 ? recent(rng) : any(rng));
            std::vector<int32_t> hid((size_t) (T * cap), -1), hst((size_t) (T * k::kStepCount), 0);
            int64_t lookups = 0;
            for (int t = 0; t < T; ++t) {
                const int64_t n_kv = ctx + t + 1, n_bid = n_kv / R, tail = n_kv - n_bid * R;
                const int64_t full = (cap - tail) / R, part = (cap - tail) % R, want = full + (part ? 1 : 0);
                std::set<int64_t> blocks = base;
                while ((int64_t) blocks.size() < want) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
                const int64_t partial = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
                int64_t j = (int64_t) t * cap;
                for (int64_t b : blocks) {
                    const int64_t take = b == partial ? part : R;
                    for (int64_t c = 0; c < take; ++c) hid[(size_t) j++] = (int32_t) (b * R + c);
                    ++lookups;
                }
                if (tail) {   // the tail block's cells
                    for (int64_t c = 0; c < tail; ++c) hid[(size_t) j++] = (int32_t) (n_bid * R + c);
                    ++lookups;
                    blocks.insert(n_bid);
                }
                if (j - t * cap != cap) { std::fprintf(stderr, "bench: a row of %lld cells, not %lld\n", (long long) (j - t * cap), (long long) cap); return 1; }
                uni.insert(blocks.begin(), blocks.end());
                hst[(size_t) (t * k::kStepCount + k::kStepPos)] = (int32_t) (ctx + t);
                hst[(size_t) (t * k::kStepCount + k::kStepNKv)] = (int32_t) n_kv;
                hst[(size_t) (t * k::kStepCount + k::kStepNBid)] = (int32_t) n_bid;
                hst[(size_t) (t * k::kStepCount + k::kStepWidth)] = (int32_t) cap;
            }
            // the image: the union of the rows resident but the N blocks `missed`, the other slots filled with unselected blocks
            std::vector<int64_t> all(uni.begin(), uni.end()), missed;
            std::shuffle(all.begin(), all.end(), rng);
            missed.assign(all.begin(), all.begin() + N);
            std::set<int64_t> E(missed.begin(), missed.end());
            std::set<int64_t> used = uni;
            std::vector<int64_t> resident;
            for (int64_t b : uni)
                if (!E.count(b)) resident.push_back(b);
            while ((int64_t) resident.size() < n_slots) {
                const int64_t b = (int64_t) (rng() % (uint32_t) (n_blocks - 1));
                if (used.insert(b).second) resident.push_back(b);
            }
            std::shuffle(resident.begin(), resident.end(), rng);
            std::fill(pt.begin(), pt.end(), -1);
            for (int64_t i = 0; i < n_slots; ++i) {
                pt[(size_t) resident[(size_t) i]] = (int32_t) i;
                sb[(size_t) i] = (int32_t) resident[(size_t) i];
                ref[(size_t) i] = uni.count(resident[(size_t) i]) ? 1 : 0;
            }
            ck(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
            Arm arms[4] = {{"old  resolve + copy<<<96,128>>>", 0, 96}, {"TU   resolve + copy<<<36,128>>>", 1, 36},
                           {"TU   resolve + copy<<<72,128>>>", 1, 72}, {"TU   resolve + copy<<<96,128>>>", 1, 96}};
            for (Arm& a : arms) {
                ck(cudaStreamSynchronize(st), "idle");
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
                k::kv_stream_resolve_only(m, ids, steps, T, cap, s, st, a.variant);
                k::kv_stream_copy_only(m, view, host, k::kKvInt8, s, st, a.variant, a.ctas);
                ck(cudaStreamEndCapture(st, &a.g), "end capture");
                ck(cudaGraphInstantiate(&a.x, a.g, 0), "instantiate");
            }
            const int32_t zero_hand = 0;
            auto prep = [&] {
                ck(cudaMemcpyAsync(m.page_table, pt.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice, st), "pt");
                ck(cudaMemcpyAsync(m.slot_block, sb.data(), (size_t) n_slots * 4, cudaMemcpyHostToDevice, st), "sb");
                ck(cudaMemcpyAsync(m.slot_stamp, stamp.data(), (size_t) n_slots * 4, cudaMemcpyHostToDevice, st), "stamp");
                ck(cudaMemcpyAsync(m.slot_ref, ref.data(), (size_t) n_slots * 4, cudaMemcpyHostToDevice, st), "ref");
                ck(cudaMemcpyAsync(m.ctl + 1, &zero_hand, sizeof(zero_hand), cudaMemcpyHostToDevice, st), "hand");
            };
            // one call through `a`: the counters, the map, and the bytes the copy put into the N refilled slots
            auto check_call = [&](Arm& a) {
                const k::KvStreamCounters before = k::kv_stream_counters(m);
                prep();
                ck(cudaMemsetAsync(slots.p.k_q, 0xEE, (size_t) n_slots * kc, st), "poison");
                ck(cudaMemsetAsync(slots.p.v_q, 0xEE, (size_t) n_slots * kc, st), "poison");
                ck(cudaMemsetAsync(slots.p.k_scale, 0xEE, (size_t) n_slots * scl, st), "poison");
                ck(cudaMemsetAsync(slots.p.v_scale, 0xEE, (size_t) n_slots * scl, st), "poison");
                ck(cudaGraphLaunch(a.x, st), "launch");
                ck(cudaStreamSynchronize(st), "sync");
                int n_bad = 0;
                const k::KvStreamCounters after = k::kv_stream_counters(m);
                if (after.overflow || after.misses - before.misses != (uint64_t) N ||
                    after.lookups - before.lookups != (uint64_t) lookups || after.calls != before.calls + 1) {
                    std::printf("  FAIL T=%d N=%lld %s: misses %llu, lookups %llu (of %lld), calls %llu, overflow %d\n", T,
                                (long long) N, a.name, (unsigned long long) (after.misses - before.misses),
                                (unsigned long long) (after.lookups - before.lookups), (long long) lookups,
                                (unsigned long long) (after.calls - before.calls), (int) after.overflow);
                    ++n_bad;
                }
                const std::vector<int32_t> dpt = fetch(m.page_table, (size_t) n_blocks), dsb = fetch(m.slot_block, (size_t) n_slots);
                for (int64_t b : uni)
                    if (dpt[(size_t) b] < 0 || dpt[(size_t) b] >= n_slots || dsb[(size_t) dpt[(size_t) b]] != b) {
                        if (n_bad < 4) std::printf("  FAIL T=%d N=%lld %s: block %lld not resident after the call\n", T, (long long) N, a.name, (long long) b);
                        ++n_bad;
                        break;
                    }
                for (int64_t i = 0; i < n_slots; ++i)
                    if (dsb[(size_t) i] >= 0 && dpt[(size_t) dsb[(size_t) i]] != i) {
                        if (n_bad < 4) std::printf("  FAIL T=%d N=%lld %s: slot %lld not in the table\n", T, (long long) N, a.name, (long long) i);
                        ++n_bad;
                        break;
                    }
                const std::vector<uint8_t> dk = fetch((const uint8_t*) slots.p.k_q, (size_t) n_slots * kc),
                                      dv = fetch((const uint8_t*) slots.p.v_q, (size_t) n_slots * kc);
                const std::vector<uint8_t> dks = fetch((uint8_t*) slots.p.k_scale, (size_t) n_slots * scl), dvs = fetch((uint8_t*) slots.p.v_scale, (size_t) n_slots * scl);
                for (int64_t b : E) {
                    const size_t sl = (size_t) dpt[(size_t) b];
                    if (std::memcmp(dk.data() + sl * kc, hk.h + (size_t) b * kc, (size_t) kc) != 0 ||
                        std::memcmp(dv.data() + sl * kc, hv.h + (size_t) b * kc, (size_t) kc) != 0 ||
                        std::memcmp(dks.data() + sl * scl, hks.h + (size_t) b * scl, (size_t) scl) != 0 ||
                        std::memcmp(dvs.data() + sl * scl, hvs.h + (size_t) b * scl, (size_t) scl) != 0) {
                        if (n_bad < 4) std::printf("  FAIL T=%d N=%lld %s: block %lld's slot holds other bytes than the host copy\n", T, (long long) N, a.name, (long long) b);
                        ++n_bad;
                        break;
                    }
                }
                return n_bad;
            };
            bad += check_call(arms[0]) + check_call(arms[2]);
            if (!warmed) {
                for (int w = 0; w < 200; ++w) { prep(); ck(cudaGraphLaunch(arms[0].x, st), "warm"); }
                ck(cudaStreamSynchronize(st), "warm");
                warmed = true;
            }
            for (int r = 0; r < rounds; ++r)
                for (Arm& a : arms)
                    for (int i = 0; i < iters; ++i) {
                        prep();
                        ck(cudaEventRecord(ev[0], st), "event");
                        k::kv_stream_resolve_only(m, ids, steps, T, cap, s, st, a.variant);
                        ck(cudaEventRecord(ev[1], st), "event");
                        k::kv_stream_copy_only(m, view, host, k::kKvInt8, s, st, a.variant, a.ctas);
                        ck(cudaEventRecord(ev[2], st), "event");
                        ck(cudaEventSynchronize(ev[2]), "sync");
                        float us[3];
                        ck(cudaEventElapsedTime(&us[0], ev[0], ev[1]), "elapsed");
                        ck(cudaEventElapsedTime(&us[1], ev[1], ev[2]), "elapsed");
                        ck(cudaEventElapsedTime(&us[2], ev[0], ev[2]), "elapsed");
                        a.res.push_back(1000.0 * us[0]);
                        a.cop.push_back(1000.0 * us[1]);
                        a.tot.push_back(1000.0 * us[2]);
                        prep();
                        ck(cudaEventRecord(ev[0], st), "event");
                        ck(cudaGraphLaunch(a.x, st), "launch");
                        ck(cudaEventRecord(ev[1], st), "event");
                        ck(cudaEventSynchronize(ev[1]), "sync");
                        float gms = 0.0f;
                        ck(cudaEventElapsedTime(&gms, ev[0], ev[1]), "elapsed");
                        a.gtot.push_back(1000.0 * gms);
                    }
            std::printf("  T=%d, %lld misses (%.0f KB; the rows' union %zu blocks, %lld lookups):\n", T, (long long) N,
                        N * block_b / 1024.0, uni.size(), (long long) lookups);
            for (const Arm& a : arms)
                std::printf("    %-34s res %6.2f  copy %6.2f  sum %6.2f  graph %6.2f  (%.1f GB/s)\n", a.name,
                            med(a.res), med(a.cop), med(a.tot), med(a.gtot),
                            N > 0 ? N * block_b / (med(a.cop) * 1000.0) : 0.0);
            for (Arm& a : arms) {
                ck(cudaGraphExecDestroy(a.x), "exec");
                ck(cudaGraphDestroy(a.g), "graph");
            }
        }
    for (auto& e : ev) ck(cudaEventDestroy(e), "event");
    std::printf("kv_stream_parity --bench: %d failures\n", bad);
    for (void* p : {(void*) m.page_table, (void*) m.slot_block, (void*) m.slot_stamp, (void*) m.slot_ref, (void*) m.miss_block,
                    (void*) m.miss_slot, (void*) m.ctl, (void*) ids, (void*) steps})
        ck(cudaFree(p), "free");
    for (void* p : {(void*) slots.p.k_q, (void*) slots.p.v_q, (void*) slots.p.k_scale, (void*) slots.p.v_scale}) ck(cudaFree(p), "free");
    for (Pinned* p : {&hk, &hv, &hks, &hvs}) ck(cudaFreeHost(p->h), "free host");
    ck(cudaStreamDestroy(st), "stream");
    return bad == 0;
}
}  // namespace

int main(int argc, char** argv) {
    int64_t ctx = 131072;
    int iters = 8, rounds = 5;
    bool b = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) b = true;
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: kv_stream_parity [--bench [--ctx 131072] [--iters 8] [--rounds 5]]\n");
            return 2;
        }
    }
    if (b) return bench(ctx, iters, rounds) ? 0 : 1;
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), c = run(k::kKvF16), d = run(k::kKvQ4), e = run(k::kKvHybrid);
    const bool g = run_groups_and_edges();
    if (!a || !c || !d || !e || !g) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
