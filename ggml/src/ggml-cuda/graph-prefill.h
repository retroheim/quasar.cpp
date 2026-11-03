#pragma once

// Capture-always CUDA graphs for prefill (multi-token) ubatches.
//
// Mechanism ported from alesha-pro/llama.cpp (ds4-longctx, DSV4_PREFILL_GRAPHS), generalized:
// prefill graphs never pass the CUDA graph warmup gate (input-slot rotation and growing KV views
// change node properties every ubatch), so they always ran as individual kernel launches. With
// capture-always the launches are recorded host-side and submitted with one cudaGraphLaunch, which
// cuts launch overhead and contention on multi-GPU hosts. Every capture is used once, immediately.
//
// Header-only and CUDA-free so the detection and env parsing can be unit tested on CPU.

#include "ggml.h"

#include <cstdint>
#include <cstdlib>

// graph key reserved for prefill captures: one graph and one executable per device, so ragged batch
// tails cannot grow the graph map, and prefill can never overwrite (and later replay as) a decode graph
static constexpr uint64_t GGML_CUDA_GRAPH_KEY_PREFILL = 0x1;

// GGML_CUDA_PREFILL_GRAPHS: unset or <= 0 = off (default), 1 = on for ubatches of >= 64 tokens,
// N > 1 = on for ubatches of >= N tokens. DSV4_PREFILL_GRAPHS is accepted as an alias.
static inline int64_t ggml_cuda_prefill_graphs_parse_min_tokens(const char * env) {
    if (env == nullptr || env[0] == '\0') {
        return 0;
    }
    const long long n = std::atoll(env);
    if (n <= 0) {
        return 0;
    }
    return n == 1 ? 64 : (int64_t) n;
}

// a graph is a prefill graph when one of its matmuls runs over at least min_tokens tokens
static inline bool ggml_cuda_graph_is_prefill(const struct ggml_cgraph * cgraph, int64_t min_tokens) {
    if (min_tokens <= 0) {
        return false;
    }
    const int n_nodes = ggml_graph_n_nodes(const_cast<struct ggml_cgraph *>(cgraph));
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor * node = ggml_graph_node(const_cast<struct ggml_cgraph *>(cgraph), i);
        if (node->op == GGML_OP_MUL_MAT_ID && node->ne[2] >= min_tokens) {
            return true;
        }
        if (node->op == GGML_OP_MUL_MAT && node->ne[1] >= min_tokens) {
            return true;
        }
    }
    return false;
}
