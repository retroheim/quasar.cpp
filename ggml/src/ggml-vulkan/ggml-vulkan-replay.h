#pragma once

// Command-buffer replay for repeated graphs (decode steps): the first repeat of a graph is
// recorded into persistent command buffers with their own descriptor sets, and later
// identical graphs re-submit those buffers instead of recording ~thousands of dispatches.
// A graph is identical when every node and source has the same op, op params, type, shape,
// strides and buffer address, and the context's preallocated buffers are unchanged.
// Opt-in with GGML_VK_GRAPH_REPLAY=1: on an RX 9070 XT decode is GPU-bound (recording already
// overlaps execution), so replay cuts host CPU per token ~5x but does not raise tokens/s.

#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.hpp>

#include "ggml-backend.h"

struct ggml_backend_vk_context;
struct vk_context_struct;

// filled by ggml_vk_submit while a graph is being captured
struct vk_graph_capture_log {
    std::vector<vk::CommandBuffer> buffers;
    // number of buffers submitted up to and including the submit that signaled almost_ready_fence (0 = none)
    size_t almost_ready_split = 0;
    vk::Semaphore transfer_semaphore;
    vk::Fence almost_ready_fence;
    bool bad = false;
};

// called by ggml_vk_submit for contexts of a capture pool
void ggml_vk_replay_log_submit(vk_graph_capture_log & log, const vk_context_struct & subctx, vk::Fence fence);

using ggml_vk_graph_compute_fn = ggml_status (*)(ggml_backend_t, ggml_cgraph *);

// graph_compute entry: replays, captures or falls through to impl
ggml_status ggml_vk_replay_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_vk_graph_compute_fn impl);
// after the compute fence has been waited on: captures are no longer in flight
void ggml_vk_replay_on_sync(ggml_backend_vk_context * ctx);
// backend teardown
void ggml_vk_replay_destroy(ggml_backend_vk_context * ctx);
bool ggml_vk_replay_enabled();
