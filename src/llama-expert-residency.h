#pragma once

#include "llama-expert-cache.h"
#include "llama-expert-catalog.h"
#include "llama-expert-io.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Tiered expert residency manager [EXPERIMENTAL]
//
// Decides where the routed experts of a MoE model live and moves them between tiers:
//   T1 host RAM (byte budget, SLRU)  <-  T2 blob cache on a fast SSD (experts evicted from T1)  <-  T3 the GGUF itself
// A request pins the experts it names in T1, loading the missing ones asynchronously (T2 first, then T3).
// Experts evicted from T1 are written to T2 in the background.
//
// P1 scope: host tiers only. Device (VRAM) tiers, graph integration and prediction come in later phases.

struct llama_expert_residency_params {
    uint64_t    ram_size  = 0;  // T1 budget in bytes, required
    std::string blob_dir;       // T2 directory, empty = no T2
    uint64_t    blob_size = 0;  // T2 capacity in bytes

    llama_expert_io_backend io_backend = LLAMA_EXPERT_IO_AUTO;
    int                     io_threads = 4;   // pread backend workers
    unsigned                io_depth   = 64;  // max reads in flight
    bool                    direct_io  = true;

    uint64_t max_pending_write_bytes = 512ull << 20; // T2 write queue limit, evictions beyond it are not written

    std::shared_ptr<llama_expert_host_allocator> allocator; // T1 memory, nullptr = aligned host memory

    // referenced mode: the host address of a model tensor by name (expert 0 of an expert-sliced tensor), nullptr if
    // it is not in host memory. When set, T1 entries reference the model's own expert bytes instead of copying them
    // (no second copy in RAM, no O_DIRECT re-read past the page cache), and a load of an mmap'd expert becomes kernel
    // readahead. Only valid when T1 does not have to be device-accessible pinned memory (no GPU reads it through
    // pointer tables).
    std::function<const uint8_t * (const std::string & name)> host_tensor_data;

    // the model's file mappings [base, base + size): referenced experts inside them are file-backed, so evicting one
    // can drop its pages from the process (MADV_DONTNEED); anywhere else (weights read into RAM) it must not
    std::vector<std::pair<const uint8_t *, size_t>> file_mappings;
};

struct llama_expert_residency_stats {
    uint64_t requests       = 0; // experts requested (pinned)
    uint64_t prefetches     = 0; // prefetch loads started
    uint64_t hits_ram       = 0; // request found the expert READY in T1
    uint64_t joins          = 0; // request found the expert still loading
    uint64_t loads_blob     = 0; // loads served from T2
    uint64_t loads_gguf     = 0; // loads served from T3
    uint64_t bytes_blob     = 0;
    uint64_t bytes_gguf     = 0;
    uint64_t failures       = 0; // requests that could not get T1 space, or failed reads
    uint64_t evictions_ram  = 0;
    uint64_t writes_blob    = 0;
    uint64_t bytes_written  = 0;
    uint64_t write_drops    = 0; // evictions not written to T2 (queue full, no space, write error)
    uint64_t evictions_blob = 0;

    uint64_t prefetch_queued    = 0; // prefetch requests queued
    uint64_t prefetch_cancelled = 0; // removed from the queue before their load started
    uint64_t prefetch_dropped   = 0; // no T1 room when their turn came
    uint64_t prefetch_used      = 0; // prefetched experts demanded later
    uint64_t prefetch_wasted    = 0; // prefetched experts evicted without being demanded
    uint64_t prefetch_wasted_bytes = 0;

    uint64_t ram_used      = 0;
    uint64_t ram_budget    = 0;
    size_t   ram_entries   = 0;
    uint64_t blob_used     = 0;
    uint64_t blob_capacity = 0;
    size_t   blob_entries  = 0;
};

class llama_expert_residency;

// a pinned expert: while the reference lives, the expert stays in T1
class llama_expert_ref {
public:
    llama_expert_ref() = default;
    ~llama_expert_ref();

    llama_expert_ref(llama_expert_ref && other) noexcept;
    llama_expert_ref & operator=(llama_expert_ref && other) noexcept;
    llama_expert_ref(const llama_expert_ref &) = delete;
    llama_expert_ref & operator=(const llama_expert_ref &) = delete;

    // block until the expert is loaded; false if it could not be loaded
    bool wait();

    bool valid() const { return entry_ != nullptr; }
    bool ready() const;

    int32_t il()     const;
    int32_t expert() const;

    // after wait() returned true: the bytes of part k, in the order of llama_expert_layer::parts
    size_t          n_parts()        const;
    const uint8_t * data  (size_t k) const;
    uint64_t        nbytes(size_t k) const;

    // the tier the expert was loaded from
    llama_expert_tier source() const;

    void release();

private:
    friend class llama_expert_residency;

    llama_expert_residency *        mgr_   = nullptr;
    llama_expert_ram_cache::entry * entry_ = nullptr;
    llama_expert_key                key_   = 0;
};

class llama_expert_residency {
public:
    // throws std::runtime_error if the files cannot be opened or the I/O backend is not available
    llama_expert_residency(llama_expert_catalog catalog, const llama_expert_residency_params & params);
    ~llama_expert_residency();

    const llama_expert_catalog & catalog() const;

    const char * io_name() const;

    const llama_expert_residency_params & params() const;

    // pin the given experts of layer il, starting loads for the ones not in T1
    // a reference is invalid (valid() == false) if T1 has no room left for that expert
    std::vector<llama_expert_ref> request(int32_t il, const int32_t * ids, size_t n_ids);
    llama_expert_ref              request(int32_t il, int32_t expert);

    // pin expert `expert` of layer il only if it is already READY in T1: no load is started and the LRU order is not
    // changed; the reference is invalid otherwise
    llama_expert_ref try_pin(int32_t il, int32_t expert);

    // queue loads of experts into T1 without pinning them; they land in the probation segment and stay there until a
    // request demands them. At most `prefetch_limit` prefetch loads are in flight, demand loads never wait for the
    // queue. Returns the number of experts queued (not in T1 and not queued yet).
    size_t prefetch(int32_t il, const int32_t * ids, size_t n_ids);

    // drop queued prefetches of these experts whose load has not started; returns how many were dropped
    size_t cancel_prefetch(int32_t il, const int32_t * ids, size_t n_ids);

    // start queued prefetch loads while there is room in flight (prefetch() and request() also do this)
    void pump_prefetch();

    void set_prefetch_limit(int n);

    // eviction score: add the router weight w[i] (1 if w is null) of each selection to the expert's T1 entry, if it is
    // in T1; tick() ages every score by one step (LLAMA_EXPERT_T1_SCORE_DECAY, window LLAMA_EXPERT_T1_SCORE_WINDOW)
    void add_scores(int32_t il, const int32_t * ids, const float * w, size_t n);
    void tick();

    // wait until no load or T2 write is in flight
    void flush();

    llama_expert_residency_stats stats() const;

private:
    friend class llama_expert_ref;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

// build the residency manager for a model file (and its splits); returns nullptr if the model has no routed experts
std::unique_ptr<llama_expert_residency> llama_expert_residency_init(const std::vector<std::string> & paths, const llama_expert_residency_params & params);
