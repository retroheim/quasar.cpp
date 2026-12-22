// tests for the tiered expert residency foundations: catalog, I/O backends, RAM tier, blob tier, manager

#include "llama-expert-residency.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32) && defined(LLAMA_SHARED)
// llama-expert-cache.cpp is compiled into this test and logs through llama_log_internal, which libllama does not export on Windows
void llama_log_internal(ggml_log_level, const char *, ...);
void llama_log_internal(ggml_log_level, const char *, ...) {}
#endif

#if !defined(_WIN32)
#   include <unistd.h>
#endif

namespace fs = std::filesystem;

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

// the expected bytes of every expert part, keyed by tensor name
struct model_data {
    std::vector<std::string>                       paths;
    std::map<std::string, std::vector<uint8_t>>    tensors; // full tensor bytes
    std::map<std::string, uint64_t>                expert_nbytes;
};

struct tensor_spec {
    std::string name;
    ggml_type   type;
    int64_t     ne[4];
};

// write tensors (split across n_split files) with random contents
static model_data write_model(const fs::path & dir, const std::string & stem, const std::vector<tensor_spec> & specs, int n_split, uint32_t seed) {
    model_data md;
    std::mt19937 rng(seed);

    std::vector<ggml_context *> ctxs;
    std::vector<gguf_context *> gctxs;

    for (int s = 0; s < n_split; ++s) {
        ggml_init_params ip = { /*.mem_size =*/ 256ull << 20, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
        ctxs.push_back(ggml_init(ip));
        gctxs.push_back(gguf_init_empty());
        if (n_split > 1) {
            gguf_set_val_u16(gctxs.back(), "split.no",    (uint16_t) s);
            gguf_set_val_u16(gctxs.back(), "split.count", (uint16_t) n_split);
        }
        gguf_set_val_str(gctxs.back(), "general.architecture", "test");
    }

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto & sp = specs[i];
        const int    s  = (int) (i % n_split);
        ggml_tensor * t = ggml_new_tensor(ctxs[s], sp.type, 4, sp.ne);
        ggml_set_name(t, sp.name.c_str());
        auto * p = (uint8_t *) t->data;
        for (size_t b = 0; b < ggml_nbytes(t); ++b) {
            p[b] = (uint8_t) rng();
        }
        md.tensors[sp.name].assign(p, p + ggml_nbytes(t));
        const int dim = ggml_n_dims(t) - 1;
        md.expert_nbytes[sp.name] = t->nb[dim];
        gguf_add_tensor(gctxs[s], t);
    }

    for (int s = 0; s < n_split; ++s) {
        std::string path;
        if (n_split > 1) {
            char buf[1024];
            snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", (dir / stem).string().c_str(), s + 1, n_split);
            path = buf;
        } else {
            path = (dir / (stem + ".gguf")).string();
        }
        CHECK(gguf_write_to_file(gctxs[s], path.c_str(), false));
        md.paths.push_back(path);
        gguf_free(gctxs[s]);
        ggml_free(ctxs[s]);
    }
    return md;
}

// a 4-layer MoE: layer 0 dense, layers 1-3 with 8 experts in several quant types
static std::vector<tensor_spec> moe_specs() {
    const int64_t n_embd = 1024, n_ff = 256, n_expert = 8;
    std::vector<tensor_spec> s;
    s.push_back({ "token_embd.weight",     GGML_TYPE_F16,  { n_embd, 64, 1, 1 } });
    s.push_back({ "blk.0.ffn_up.weight",   GGML_TYPE_Q8_0, { n_embd, n_ff, 1, 1 } });
    s.push_back({ "blk.0.ffn_down.weight", GGML_TYPE_Q8_0, { n_ff, n_embd, 1, 1 } });

    const ggml_type types[3] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_PQ2_0 };
    for (int il = 1; il <= 3; ++il) {
        const ggml_type t = types[il - 1];
        const std::string blk = "blk." + std::to_string(il) + ".";
        s.push_back({ blk + "ffn_gate_inp.weight", GGML_TYPE_F32, { n_embd, n_expert, 1, 1 } });
        s.push_back({ blk + "ffn_down_exps.weight", t, { n_ff, n_embd, n_expert, 1 } });
        if (il == 3) {
            // merged gate+up, as some converters write it
            s.push_back({ blk + "ffn_gate_up_exps.weight", t, { n_embd, 2*n_ff, n_expert, 1 } });
        } else {
            s.push_back({ blk + "ffn_gate_exps.weight", t, { n_embd, n_ff, n_expert, 1 } });
            s.push_back({ blk + "ffn_up_exps.weight",   t, { n_embd, n_ff, n_expert, 1 } });
        }
        if (il == 2) {
            // a 2D per-expert bias: the expert is the last dimension
            s.push_back({ blk + "ffn_up_exps.bias", GGML_TYPE_F32, { n_ff, n_expert, 1, 1 } });
        }
    }
    return s;
}

static bool check_expert(const model_data & md, const llama_expert_layer & layer, llama_expert_ref & ref) {
    if (!ref.wait()) {
        return false;
    }
    if (ref.n_parts() != layer.parts.size()) {
        return false;
    }
    for (size_t k = 0; k < layer.parts.size(); ++k) {
        const auto & part = layer.parts[k];
        const auto & full = md.tensors.at(part.name);
        const uint64_t n  = md.expert_nbytes.at(part.name);
        if (ref.nbytes(k) != n) {
            return false;
        }
        if (memcmp(ref.data(k), full.data() + (size_t) ref.expert() * n, n) != 0) {
            return false;
        }
    }
    return true;
}

// the size of an expert in T1 when loaded from the GGUF, as the manager lays it out
static uint64_t gguf_entry_size(const llama_expert_layer & layer, int32_t e) {
    uint64_t total = 0;
    for (const auto & p : layer.parts) {
        uint64_t a_off, a_len;
        llama_expert_io_align_range(p.offset + (uint64_t) e * p.expert_stride, p.expert_nbytes, a_off, a_len);
        total += a_len;
    }
    return total;
}

static void test_catalog(const model_data & md, const model_data & md_split) {
    const auto cat = llama_expert_catalog::from_files(md.paths);
    CHECK(cat.layers.size() == 3);
    CHECK(cat.layer(0) == nullptr);
    CHECK(cat.layer(4) == nullptr);
    for (int il = 1; il <= 3; ++il) {
        const auto * l = cat.layer(il);
        CHECK(l != nullptr);
        if (!l) continue;
        CHECK(l->n_expert == 8);
        CHECK(l->parts.size() == (il == 2 ? 4u : il == 3 ? 2u : 3u));
        for (const auto & p : l->parts) {
            CHECK(p.expert_nbytes == md.expert_nbytes.at(p.name));
            CHECK(p.expert_stride == p.expert_nbytes);
        }
    }
    CHECK(cat.layer(2)->find_part("ffn_up_exps.bias") >= 0);
    CHECK(cat.layer(3)->find_part("ffn_gate_up_exps.weight") >= 0);
    CHECK(cat.layer(1)->find_part("ffn_gate_inp.weight") < 0); // the router is not an expert tensor

    // splits: the same model in 3 files resolves from the first one
    const auto paths = llama_expert_catalog::split_paths(md_split.paths[0]);
    CHECK(paths == md_split.paths);
    const auto cat_split = llama_expert_catalog::from_files(paths);
    CHECK(cat_split.layers.size() == 3);
    CHECK(cat_split.total_bytes() == cat.total_bytes());
    bool multi_file = false;
    for (const auto & l : cat_split.layers) {
        for (const auto & p : l.parts) {
            multi_file |= p.file != 0;
        }
    }
    CHECK(multi_file);
}

// a read past the end of the file succeeds when the bytes the caller needs arrived (the aligned tail), and fails
// with -EIO when the file ends inside them (a truncated model file)
static void test_io_short_read(const fs::path & dir, llama_expert_io_backend backend) {
    const fs::path path = dir / "short-read.bin";
    std::vector<uint8_t> data(5000);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (uint8_t) (i * 7 + 3);
    }
    {
        FILE * f = fopen(path.string().c_str(), "wb");
        CHECK(f != nullptr);
        if (f == nullptr) {
            return;
        }
        fwrite(data.data(), 1, data.size(), f);
        fclose(f);
    }

    auto io = llama_expert_io::create(backend, 1, 8);
    CHECK(io != nullptr);
    const int fd = llama_expert_io_open(path.string(), false);
    CHECK(fd >= 0);
    if (!io || fd < 0) {
        return;
    }

    const auto run = [&](size_t nbytes_min) {
        std::vector<uint8_t> buf(8192, 0);
        llama_expert_io_read rd;
        rd.fd         = fd;
        rd.offset     = 0;
        rd.nbytes     = buf.size();
        rd.dst        = buf.data();
        rd.nbytes_min = nbytes_min;
        std::atomic<int>  err  { 1 };
        std::atomic<bool> done { false };
        io->submit({ rd }, [&](int e) { err = e; done = true; });
        while (!done) {
            std::this_thread::yield();
        }
        if (err == 0) {
            CHECK(memcmp(buf.data(), data.data(), data.size()) == 0);
        }
        return err.load();
    };

    CHECK(run(0)    == 0);    // no minimum: as before
    CHECK(run(5000) == 0);    // every needed byte is in the file
    CHECK(run(6000) == -EIO); // the file ends inside the data

    llama_expert_io_close(fd);
}

static void test_cold_and_hot(const model_data & md, llama_expert_io_backend backend) {
    llama_expert_residency_params params;
    params.ram_size   = 64ull << 20;
    params.io_backend = backend;
    llama_expert_residency mgr(llama_expert_catalog::from_files(md.paths), params);
    printf("  io backend: %s\n", mgr.io_name());

    for (const auto & layer : mgr.catalog().layers) {
        std::vector<int32_t> ids(layer.n_expert);
        for (int32_t e = 0; e < layer.n_expert; ++e) ids[e] = e;
        auto refs = mgr.request(layer.il, ids.data(), ids.size());
        for (auto & r : refs) {
            CHECK(r.valid());
            CHECK(check_expert(md, layer, r));
            CHECK(r.source() == LLAMA_EXPERT_TIER_GGUF);
        }
    }
    auto s = mgr.stats();
    CHECK(s.loads_gguf == 24);
    CHECK(s.failures == 0);

    // everything is in T1 now
    for (const auto & layer : mgr.catalog().layers) {
        auto r = mgr.request(layer.il, 3);
        CHECK(check_expert(md, layer, r));
    }
    s = mgr.stats();
    CHECK(s.hits_ram == 3);
    CHECK(s.loads_gguf == 24);

    // prefetch then request
    llama_expert_residency_params p2 = params;
    llama_expert_residency mgr2(llama_expert_catalog::from_files(md.paths), p2);
    const int32_t ids[3] = { 1, 5, 7 };
    mgr2.prefetch(2, ids, 3);
    mgr2.flush();
    auto refs = mgr2.request(2, ids, 3);
    for (auto & r : refs) {
        CHECK(check_expert(md, *mgr2.catalog().layer(2), r));
    }
    s = mgr2.stats();
    CHECK(s.prefetches == 3);
    CHECK(s.hits_ram == 3);
    CHECK(s.prefetch_used == 3);

    // a queue of prefetches with one load in flight at a time: queued ones that are cancelled never load, already
    // queued or loaded experts are not queued twice
    llama_expert_residency mgr3(llama_expert_catalog::from_files(md.paths), p2);
    mgr3.set_prefetch_limit(1);
    const int32_t q[4] = { 0, 2, 4, 6 };
    CHECK(mgr3.prefetch(1, q, 4) == 4);
    CHECK(mgr3.prefetch(1, q, 4) == 0);
    const int32_t c[2] = { 4, 6 };
    const size_t n_cancel = mgr3.cancel_prefetch(1, c, 2);
    CHECK(n_cancel <= 2);
    mgr3.flush();
    for (int i = 0; i < 4; ++i) {
        mgr3.pump_prefetch();
        mgr3.flush();
    }
    s = mgr3.stats();
    CHECK(s.prefetch_queued == 4);
    CHECK(s.prefetch_cancelled == n_cancel);
    CHECK(s.prefetches == 4 - n_cancel);
    // a demanded prefetched expert counts as used, the request does not load it again
    auto r0 = mgr3.request(1, 0);
    CHECK(r0.valid() && r0.ready());
    s = mgr3.stats();
    CHECK(s.prefetch_used == 1);
    CHECK(s.loads_gguf == 4 - n_cancel);
}

static void test_blob_tier(const model_data & md, const fs::path & blob_dir, llama_expert_io_backend backend) {
    const auto cat = llama_expert_catalog::from_files(md.paths);
    const auto & layer = *cat.layer(1);

    llama_expert_residency_params params;
    params.ram_size   = gguf_entry_size(layer, 0) * 2 + 3 * LLAMA_EXPERT_IO_ALIGN * 2; // about two experts
    params.blob_dir   = blob_dir.string();
    params.blob_size  = 64ull << 20;
    params.io_backend = backend;
    llama_expert_residency mgr(cat, params);

    // walk all experts once: each load evicts an older one into the blob tier
    for (int32_t e = 0; e < layer.n_expert; ++e) {
        auto r = mgr.request(layer.il, e);
        CHECK(check_expert(md, layer, r));
    }
    mgr.flush();
    auto s = mgr.stats();
    CHECK(s.evictions_ram >= 5);
    CHECK(s.writes_blob >= 5);
    CHECK(s.blob_entries >= 5);

    // the early experts come back from the blob tier
    for (int32_t e = 0; e < 4; ++e) {
        auto r = mgr.request(layer.il, e);
        CHECK(check_expert(md, layer, r));
        CHECK(r.source() == LLAMA_EXPERT_TIER_BLOB);
    }
    s = mgr.stats();
    CHECK(s.loads_blob >= 4);
    CHECK(s.failures == 0);
}

// hybrid recency + router-score eviction of the RAM tier: within the window of least recently used entries, the one
// with the lowest (decayed) score goes first; window 1 is plain SLRU
static void test_scored_eviction() {
    auto layout_of = [](uint64_t n) {
        return llama_expert_layout::compact({ n });
    };
    const uint64_t n = 64*1024;
    const llama_expert_layout lay = layout_of(n);

    for (int window : { 1, 8 }) {
        llama_expert_ram_cache cache(lay.total*3, nullptr);
        cache.set_score_policy(window, 0.5f);
        std::vector<llama_expert_key> evicted;
        auto on_evict = [&](const llama_expert_ram_cache::entry & e) { evicted.push_back(e.key); };
        for (int32_t i = 0; i < 3; ++i) {
            auto * e = cache.insert(llama_expert_make_key(0, i), lay, on_evict);
            CHECK(e != nullptr);
            e->state = llama_expert_ram_cache::READY;
        }
        // expert 0 is the least recently used, but it carries the most router weight
        cache.add_score(cache.find(llama_expert_make_key(0, 0)), 2.0f);
        cache.add_score(cache.find(llama_expert_make_key(0, 1)), 0.1f);
        cache.add_score(cache.find(llama_expert_make_key(0, 2)), 1.0f);
        auto * e3 = cache.insert(llama_expert_make_key(0, 3), lay, on_evict);
        CHECK(e3 != nullptr);
        CHECK(evicted.size() == 1);
        if (evicted.size() == 1) {
            CHECK(evicted[0] == llama_expert_make_key(0, window == 1 ? 0 : 1));
        }
        // scores age with the ticks
        auto * e2 = cache.find(llama_expert_make_key(0, 2));
        cache.tick();
        cache.tick();
        CHECK(std::fabs(cache.score(*e2) - 0.25f) < 1e-6f);
        // pinned entries are never victims, even with the lowest score
        if (window > 1) {
            e3->state = llama_expert_ram_cache::READY;
            e3->refs  = 1;
            evicted.clear();
            CHECK(cache.insert(llama_expert_make_key(0, 4), lay, on_evict) != nullptr);
            CHECK(evicted.size() == 1 && evicted[0] != llama_expert_make_key(0, 3));
            e3->refs = 0;
        }
    }
}

static void test_budget_and_pins(const model_data & md) {
    const auto cat = llama_expert_catalog::from_files(md.paths);
    const auto & layer = *cat.layer(2);

    uint64_t t_max = 0;
    for (int32_t e = 0; e < layer.n_expert; ++e) t_max = std::max(t_max, gguf_entry_size(layer, e));
    const uint64_t t0 = gguf_entry_size(layer, 0);
    const uint64_t t1 = gguf_entry_size(layer, 1);

    llama_expert_residency_params params;
    params.ram_size = t0 + t1 + (t_max - std::min(t0, t1));
    llama_expert_residency mgr(cat, params);

    auto r0 = mgr.request(layer.il, 0);
    auto r1 = mgr.request(layer.il, 1);
    CHECK(r0.wait() && r1.wait());

    // both pinned: no room for a third
    auto r2 = mgr.request(layer.il, 2);
    CHECK(!r2.valid());
    CHECK(mgr.stats().failures == 1);

    // unpin one, the third fits by evicting it
    r0.release();
    auto r2b = mgr.request(layer.il, 2);
    CHECK(r2b.valid());
    CHECK(check_expert(md, layer, r2b));
    CHECK(check_expert(md, layer, r1)); // still pinned and intact
    CHECK(mgr.stats().evictions_ram == 1);
    CHECK(mgr.stats().ram_used <= params.ram_size);
}

static void test_concurrency(const model_data & md, const fs::path & blob_dir, llama_expert_io_backend backend) {
    const auto cat = llama_expert_catalog::from_files(md.paths);
    const uint64_t total = cat.total_bytes();

    llama_expert_residency_params params;
    params.ram_size   = total * 3 / 4; // room for every thread's pins, but not for everything
    params.blob_dir   = blob_dir.string();
    params.blob_size  = total / 3; // smaller than what gets evicted, so blobs get evicted too
    params.io_backend = backend;
    llama_expert_residency mgr(cat, params);

    std::atomic<int> bad { 0 };
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(1234 + t);
            for (int it = 0; it < 300; ++it) {
                const auto & layer = cat.layers[rng() % cat.layers.size()];
                int32_t ids[2] = { (int32_t) (rng() % layer.n_expert), (int32_t) (rng() % layer.n_expert) };
                if ((rng() & 3) == 0) {
                    mgr.prefetch(layer.il, ids, 2);
                    continue;
                }
                auto refs = mgr.request(layer.il, ids, 2);
                for (auto & r : refs) {
                    if (!r.valid() || !check_expert(md, layer, r)) {
                        bad++;
                    }
                }
            }
        });
    }
    for (auto & th : threads) th.join();
    mgr.flush();

    const auto s = mgr.stats();
    printf("  concurrency: %llu requests, %llu RAM hits, %llu blob loads, %llu GGUF loads, %llu RAM evictions, %llu blob writes, %llu blob evictions\n",
            (unsigned long long) s.requests, (unsigned long long) s.hits_ram, (unsigned long long) s.loads_blob,
            (unsigned long long) s.loads_gguf, (unsigned long long) s.evictions_ram, (unsigned long long) s.writes_blob,
            (unsigned long long) s.evictions_blob);
    CHECK(bad == 0);
    CHECK(s.failures == 0);
    CHECK(s.ram_used <= params.ram_size);
    CHECK(s.blob_used <= s.blob_capacity);
}

int main() {
    test_scored_eviction();
    printf("scored eviction\n");
#if defined(_WIN32)
    printf("skipped on Windows\n");
    return 0;
#else
    const fs::path dir = fs::temp_directory_path() / ("llama-expert-test-" + std::to_string((long long) getpid()));
    fs::create_directories(dir);
    const fs::path blob_dir = dir / "blobs";
    fs::create_directories(blob_dir);

    const auto specs    = moe_specs();
    const auto md       = write_model(dir, "moe",       specs, 1, 42);
    const auto md_split = write_model(dir, "moe-split", specs, 3, 42);

    printf("catalog\n");
    test_catalog(md, md_split);

    std::vector<llama_expert_io_backend> backends = { LLAMA_EXPERT_IO_PREAD };
    if (llama_expert_io::has_uring() && llama_expert_io::create(LLAMA_EXPERT_IO_URING, 1, 8)) {
        backends.push_back(LLAMA_EXPERT_IO_URING);
    } else {
        printf("io_uring backend not available, testing pread only\n");
    }

    for (auto backend : backends) {
        const char * name = backend == LLAMA_EXPERT_IO_URING ? "io_uring" : "pread";
        printf("short read (%s)\n", name);
        test_io_short_read(dir, backend);
        printf("cold/hot (%s)\n", name);
        test_cold_and_hot(md, backend);
        test_cold_and_hot(md_split, backend);
        printf("blob tier (%s)\n", name);
        test_blob_tier(md, blob_dir, backend);
        printf("concurrency (%s)\n", name);
        test_concurrency(md, blob_dir, backend);
    }

    printf("budget and pins\n");
    test_budget_and_pins(md);

    std::error_code ec;
    fs::remove_all(dir, ec);

    if (n_failed > 0) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
#endif
}
