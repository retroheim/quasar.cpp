#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

// Cost model of the tiered expert residency [EXPERIMENTAL]
//
// Picks how an expert that is not in a device's T0 slot pool gets computed in a batch:
//   ZERO_COPY - the GPU reads the expert's T1 copy over PCIe (pinned host memory, pointer table entry)
//   UPLOAD    - copy the expert into a T0 slot first, then compute from VRAM; pays off over the uses that follow
//   CPU       - the CPU computes the expert from T1, on the hybrid miss path of the layer
// Experts that are not even in T1 always take the CPU miss path in the batch that selects them (their load has to
// finish anyway); the model only decides for experts that T1 already holds.
//
// The constants come from a short startup microbenchmark (llama_expert_cost_measure), cached to a file.

enum llama_expert_route {
    LLAMA_EXPERT_ROUTE_ZERO_COPY,
    LLAMA_EXPERT_ROUTE_UPLOAD,
    LLAMA_EXPERT_ROUTE_CPU,
};

const char * llama_expert_route_name(llama_expert_route r);

struct llama_expert_cost_device {
    std::string name;
    double      link_gbps      = 22.0; // host -> device copy rate, pinned memory
    double      zero_copy_gbps = 18.0; // device kernels reading pinned host memory
    uint32_t    mmq_cols       = 64;   // tokens per tile column: the matmul reads the weights once per tile column
};

struct llama_expert_cost_type {
    ggml_type type          = GGML_TYPE_COUNT;
    double    cpu_gbps      = 30.0;   // CPU weight streaming rate for one token (memory bound)
    double    cpu_s_per_btk = 8e-12;  // additional CPU seconds per weight byte per token (compute bound)
};

struct llama_expert_cost_constants {
    std::vector<llama_expert_cost_device> devices;
    std::vector<llama_expert_cost_type>   types;

    double t2_gbps = 2.0;  // blob cache read rate (Optane)
    double t3_gbps = 5.0;  // GGUF read rate (NVMe)

    // fixed cost of a layer that runs any expert on the CPU miss path (activations and ids cross PCIe, the scheduler
    // synchronizes), amortized over the experts a layer selects
    double cpu_layer_overhead_s = 60e-6;

    bool measured = false;

    const llama_expert_cost_device * device(const std::string & name) const;
    const llama_expert_cost_type   * type  (ggml_type t)              const;
};

class llama_expert_cost_model {
public:
    llama_expert_cost_model() = default;
    explicit llama_expert_cost_model(llama_expert_cost_constants c) : c_(std::move(c)) {}

    const llama_expert_cost_constants & constants() const { return c_; }

    // seconds to compute one expert of nbytes (all parts) of type t for n_tokens tokens
    double cost_zero_copy(const std::string & dev, uint64_t nbytes, uint32_t n_tokens) const;
    double cost_cpu      (ggml_type t, uint64_t nbytes, uint32_t n_tokens, uint32_t n_used) const;
    // one-time upload, then compute from VRAM: spread over the expected number of batches that will select it
    double cost_upload   (const std::string & dev, uint64_t nbytes, double expected_uses) const;

    // the cheapest route for an expert that is in T1 but not in T0
    //   n_tokens      - expected tokens that select it in a batch (>= 1)
    //   expected_uses - expected number of future batches that select it (heat)
    //   can_upload    - a T0 slot is available for it
    llama_expert_route decide(const std::string & dev, ggml_type t, uint64_t nbytes, uint32_t n_tokens, uint32_t n_used,
            double expected_uses, bool can_upload) const;

    // a missing expert in a prefill graph: upload it into a scratch slot now and compute it on the device (one use,
    // the copy is the cost), or compute it on the CPU from T1; returns UPLOAD or CPU
    //   n_tokens - tokens of the ubatch that select this expert
    llama_expert_route decide_in_batch(const std::string & dev, ggml_type t, uint64_t nbytes, uint32_t n_tokens,
            uint32_t n_used) const;

private:
    llama_expert_cost_constants c_;
};

struct llama_expert_cost_bench_params {
    std::vector<ggml_backend_dev_t> devices;    // GPUs that read pointer tables
    std::vector<ggml_type>          types;      // expert weight types of the model
    int64_t                         ne0 = 4096; // expert row length to benchmark the CPU with
    int                             n_threads = 4;
    std::string                     gguf_path;  // T3 sample, empty = keep the default
    std::string                     blob_dir;   // T2 sample, empty = keep the default
};

// measure the constants, or load them from the cache file when it has an entry for the same devices, types and thread
// count. LLAMA_EXPERT_COST_SKIP=1 returns the defaults without measuring, LLAMA_EXPERT_COST_REFRESH=1 measures again.
// cache_path: empty = $XDG_CACHE_HOME/llama.cpp/expert-cost.txt (or ~/.cache/...)
llama_expert_cost_constants llama_expert_cost_measure(const llama_expert_cost_bench_params & params, const std::string & cache_path = "");

// the cache file format, exposed for tests
std::string                 llama_expert_cost_key        (const llama_expert_cost_bench_params & params);
bool                        llama_expert_cost_cache_load (const std::string & path, const std::string & key, llama_expert_cost_constants & out);
bool                        llama_expert_cost_cache_store(const std::string & path, const std::string & key, const llama_expert_cost_constants & c);
