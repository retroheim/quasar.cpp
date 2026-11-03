#include "ggml-vulkan-common.h"
#include "ggml-vulkan-replay.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

// One recorded graph: persistent command buffers plus the descriptor sets they bind.
struct vk_graph_capture {
    uint64_t hash = 0;
    std::vector<uint64_t> key;

    vk_command_pool pool;
    std::vector<vk::DescriptorPool> descriptor_pools;
    std::vector<vk::DescriptorSet> descriptor_sets;
    std::vector<std::vector<vk::DescriptorBufferInfo>> descriptor_set_bindings;
    uint64_t descriptor_set_bindings_destroy_count = 0;

    vk_graph_capture_log log;

    // context buffers the recording binds; any change invalidates it
    vk::Buffer prealloc[4] = {};
    size_t prealloc_size[4] = {};

    uint64_t last_used = 0;
    bool in_flight = false;
};

struct vk_replay_state {
    std::vector<std::unique_ptr<vk_graph_capture>> captures;
    // captures dropped while possibly still executing; destroyed after the next sync
    std::vector<std::unique_ptr<vk_graph_capture>> retired;
    // how often each graph hash has been seen without a capture
    std::unordered_map<uint64_t, uint32_t> seen;
    std::vector<uint64_t> key_scratch;
    uint64_t buffer_destroy_count = 0;
    uint64_t clock = 0;

    uint64_t n_replay = 0, n_capture = 0, n_record = 0, n_fail = 0;
};

static constexpr size_t VK_REPLAY_MAX_CAPTURES = 8;
// capture a graph the second time it is seen, replay it from the third time on
static constexpr uint32_t VK_REPLAY_CAPTURE_AFTER = 1;

bool ggml_vk_replay_enabled() {
    static const bool enabled = getenv("GGML_VK_GRAPH_REPLAY") != nullptr && atoi(getenv("GGML_VK_GRAPH_REPLAY")) != 0;
    return enabled;
}

static bool ggml_vk_replay_stats_enabled() {
    static const bool enabled = getenv("GGML_VK_REPLAY_STATS") != nullptr;
    return enabled;
}

void ggml_vk_replay_log_submit(vk_graph_capture_log & log, const vk_context_struct & subctx, vk::Fence fence) {
    // host-side staging copies and memsets are executed by the recorder around the submit; a
    // replay would skip them
    if (!subctx.in_memcpys.empty() || !subctx.out_memcpys.empty() || !subctx.memsets.empty()) {
        log.bad = true;
    }
    for (const auto & seq : subctx.seqs) {
        for (const auto & submission : seq) {
            for (const auto & w : submission.wait_semaphores) {
                // the transfer-queue wait is re-added at replay time with the current value
                if (w.s != log.transfer_semaphore) {
                    log.bad = true;
                }
            }
            if (!submission.signal_semaphores.empty()) {
                log.bad = true;
            }
            log.buffers.push_back(submission.buffer->buf);
        }
    }
    if (fence) {
        if (fence == log.almost_ready_fence && log.almost_ready_split == 0) {
            log.almost_ready_split = log.buffers.size();
        } else {
            log.bad = true;
        }
    }
}

static inline uint64_t ggml_vk_replay_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

static void ggml_vk_replay_push_tensor(std::vector<uint64_t> & key, const ggml_tensor * t) {
    key.push_back((uint64_t) (uintptr_t) t->data);
    key.push_back((uint64_t) (uintptr_t) t->buffer);
    key.push_back((uint64_t) t->type | ((uint64_t) t->op << 16) | ((uint64_t) (uint32_t) t->flags << 32));
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        key.push_back((uint64_t) t->ne[i]);
        key.push_back((uint64_t) t->nb[i]);
    }
}

static uint64_t ggml_vk_replay_build_key(const ggml_cgraph * cgraph, std::vector<uint64_t> & key) {
    key.clear();
    key.push_back((uint64_t) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        ggml_vk_replay_push_tensor(key, node);
        uint64_t params[GGML_MAX_OP_PARAMS / sizeof(uint64_t)];
        memcpy(params, node->op_params, sizeof(params));
        key.insert(key.end(), params, params + GGML_MAX_OP_PARAMS / sizeof(uint64_t));
        uint64_t src_mask = 0;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                src_mask |= 1ULL << j;
            }
        }
        key.push_back(src_mask);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                ggml_vk_replay_push_tensor(key, node->src[j]);
            }
        }
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint64_t v : key) {
        h = ggml_vk_replay_mix(h, v);
    }
    return h;
}

static void ggml_vk_replay_snapshot(const ggml_backend_vk_context * ctx, vk::Buffer (&bufs)[4], size_t (&sizes)[4]) {
    const vk_buffer * src[4] = { &ctx->prealloc_x, &ctx->prealloc_y, &ctx->prealloc_split_k, &ctx->prealloc_add_rms_partials };
    for (int i = 0; i < 4; i++) {
        bufs[i]  = *src[i] ? (*src[i])->buffer : vk::Buffer{};
        sizes[i] = *src[i] ? (*src[i])->size : 0;
    }
}

static bool ggml_vk_replay_snapshot_matches(const ggml_backend_vk_context * ctx, const vk_graph_capture & cap) {
    vk::Buffer bufs[4];
    size_t sizes[4];
    ggml_vk_replay_snapshot(ctx, bufs, sizes);
    for (int i = 0; i < 4; i++) {
        if (bufs[i] != cap.prealloc[i] || sizes[i] != cap.prealloc_size[i]) {
            return false;
        }
    }
    return true;
}

static void ggml_vk_replay_free_capture(ggml_backend_vk_context * ctx, vk_graph_capture & cap) {
    vk::Device dev = ctx->device->device;
    for (auto & p : cap.descriptor_pools) {
        dev.destroyDescriptorPool(p);
    }
    cap.descriptor_pools.clear();
    cap.descriptor_sets.clear();
    if (cap.pool.pool) {
        cap.pool.destroy(dev);
    }
}

static void ggml_vk_replay_retire(ggml_backend_vk_context * ctx, std::unique_ptr<vk_graph_capture> cap) {
    if (cap->in_flight) {
        ctx->replay->retired.push_back(std::move(cap));
    } else {
        ggml_vk_replay_free_capture(ctx, *cap);
    }
}

static void ggml_vk_replay_drop_all(ggml_backend_vk_context * ctx) {
    vk_replay_state & st = *ctx->replay;
    for (auto & cap : st.captures) {
        ggml_vk_replay_retire(ctx, std::move(cap));
    }
    st.captures.clear();
    st.seen.clear();
}

// submit whatever the backend recorded before the graph (async uploads into the compute context)
static void ggml_vk_replay_flush_pending(ggml_backend_vk_context * ctx) {
    if (ggml_vk_submit_transfer_ctx(ctx)) {
        ctx->submit_pending = true;
    }
    if (!ctx->compute_ctx.expired()) {
        vk_context compute_ctx = ctx->compute_ctx.lock();
        ggml_vk_ctx_end(compute_ctx);
        for (auto & cpy : compute_ctx->in_memcpys) {
            memcpy(cpy.dst, cpy.src, cpy.n);
        }
        ggml_vk_submit(compute_ctx, {});
        ctx->submit_pending = true;
        ctx->compute_ctx.reset();
    }
}

static void ggml_vk_replay_submit(ggml_backend_vk_context * ctx, vk_graph_capture & cap) {
    const auto & bufs = cap.log.buffers;
    size_t split = cap.log.almost_ready_split;
    if (ctx->almost_ready_fence_pending) {
        split = 0;
    }

    vk::Semaphore wait_sem;
    uint64_t wait_val = 0;
    if (ctx->device->async_use_transfer_queue && ctx->transfer_semaphore_last_submitted < ctx->transfer_semaphore.value) {
        wait_sem = ctx->transfer_semaphore.s;
        wait_val = ctx->transfer_semaphore.value;
        ctx->transfer_semaphore_last_submitted = ctx->transfer_semaphore.value;
    }
    vk::PipelineStageFlags stage = ctx->compute_cmd_pool.q->stage_flags;

    auto submit_range = [&](size_t begin, size_t end, vk::Fence fence, bool wait) {
        if (begin >= end) {
            return;
        }
        vk::TimelineSemaphoreSubmitInfo tl_info{ wait ? 1u : 0u, wait ? &wait_val : nullptr, 0, nullptr };
        vk::SubmitInfo si{
            wait ? 1u : 0u, wait ? &wait_sem : nullptr, wait ? &stage : nullptr,
            (uint32_t) (end - begin), bufs.data() + begin,
            0, nullptr,
        };
        if (wait) {
            si.setPNext(&tl_info);
        }
        ctx->compute_cmd_pool.q->handle->submit({ si }, fence);
    };

    const bool wait = (bool) wait_sem;
    if (split > 0) {
        submit_range(0, split, ctx->almost_ready_fence, wait);
        ctx->almost_ready_fence_pending = true;
        submit_range(split, bufs.size(), {}, false);
    } else {
        submit_range(0, bufs.size(), {}, wait);
    }
    ctx->submit_pending = true;
}

ggml_status ggml_vk_replay_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_vk_graph_compute_fn impl) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *) backend->context;

    if (!ggml_vk_replay_enabled() || !ctx->device->support_async || ctx->device->serialize_submissions ||
            vk_instance.debug_utils_support || cgraph->n_nodes == 0) {
        return impl(backend, cgraph);
    }
    if (!ctx->replay) {
        ctx->replay = new vk_replay_state();
    }
    vk_replay_state & st = *ctx->replay;

    const uint64_t destroy_count = ctx->device->buffer_destroy_count.load(std::memory_order_acquire);
    if (destroy_count != st.buffer_destroy_count) {
        ggml_vk_replay_drop_all(ctx);
        st.buffer_destroy_count = destroy_count;
    }

    const uint64_t hash = ggml_vk_replay_build_key(cgraph, st.key_scratch);

    for (size_t i = 0; i < st.captures.size(); i++) {
        vk_graph_capture & cap = *st.captures[i];
        if (cap.hash != hash || cap.key != st.key_scratch) {
            continue;
        }
        if (!ggml_vk_replay_snapshot_matches(ctx, cap)) {
            ggml_vk_replay_retire(ctx, std::move(st.captures[i]));
            st.captures.erase(st.captures.begin() + i);
            break;
        }
        if (cap.in_flight) {
            // previous submission of these buffers not known to be complete yet
            break;
        }
        ggml_vk_replay_flush_pending(ctx);
        ggml_vk_replay_submit(ctx, cap);
        cap.in_flight = true;
        cap.last_used = ++st.clock;
        st.n_replay++;
        if (ggml_vk_replay_stats_enabled() && st.n_replay % 500 == 0) {
            fprintf(stderr, "ggml_vulkan: graph replay: %llu replays, %llu captures, %llu recorded, %llu rejected\n",
                (unsigned long long) st.n_replay, (unsigned long long) st.n_capture,
                (unsigned long long) st.n_record, (unsigned long long) st.n_fail);
        }
        return GGML_STATUS_SUCCESS;
    }

    uint32_t & seen = st.seen[hash];
    if (seen < VK_REPLAY_CAPTURE_AFTER) {
        seen++;
        st.n_record++;
        return impl(backend, cgraph);
    }
    seen = 0;

    // capture: run the normal recorder against a private command pool and descriptor storage
    ggml_vk_replay_flush_pending(ctx);

    auto cap = std::make_unique<vk_graph_capture>();
    cap->hash = hash;
    cap->key = st.key_scratch;
    cap->pool.init(ctx->device, ctx->compute_cmd_pool.q);
    cap->log.transfer_semaphore = ctx->transfer_semaphore.s;
    cap->log.almost_ready_fence = ctx->almost_ready_fence;
    cap->pool.capture = &cap->log;

    auto swap_state = [&]() {
        std::swap(ctx->compute_cmd_pool.pool, cap->pool.pool);
        std::swap(ctx->compute_cmd_pool.cmd_buffers, cap->pool.cmd_buffers);
        std::swap(ctx->compute_cmd_pool.capture, cap->pool.capture);
        std::swap(ctx->descriptor_pools, cap->descriptor_pools);
        std::swap(ctx->descriptor_sets, cap->descriptor_sets);
        std::swap(ctx->descriptor_set_bindings, cap->descriptor_set_bindings);
        std::swap(ctx->descriptor_set_bindings_destroy_count, cap->descriptor_set_bindings_destroy_count);
    };

    const uint32_t saved_set_idx = ctx->descriptor_set_idx;
    const uint32_t saved_set_req = ctx->pipeline_descriptor_set_requirements;
    ctx->descriptor_set_idx = 0;
    ctx->pipeline_descriptor_set_requirements = 0;
    swap_state();

    ggml_status status = impl(backend, cgraph);

    // anything the recorder left open belongs to this graph
    if (!ctx->compute_ctx.expired()) {
        vk_context compute_ctx = ctx->compute_ctx.lock();
        ggml_vk_ctx_end(compute_ctx);
        ggml_vk_submit(compute_ctx, {});
        ctx->submit_pending = true;
        ctx->compute_ctx.reset();
    }

    swap_state();
    // graph_cleanup resets these after the sync; restore so ctx's own sets are not skipped
    ctx->descriptor_set_idx = saved_set_idx;
    ctx->pipeline_descriptor_set_requirements = saved_set_req;

    cap->in_flight = true;
    const bool ok = status == GGML_STATUS_SUCCESS && !cap->log.bad && !cap->log.buffers.empty() &&
        ctx->device->buffer_destroy_count.load(std::memory_order_acquire) == st.buffer_destroy_count;

    if (!ok) {
        st.n_fail++;
        ggml_vk_replay_retire(ctx, std::move(cap));
        return status;
    }

    ggml_vk_replay_snapshot(ctx, cap->prealloc, cap->prealloc_size);
    cap->last_used = ++st.clock;
    st.n_capture++;

    if (st.captures.size() >= VK_REPLAY_MAX_CAPTURES) {
        auto lru = std::min_element(st.captures.begin(), st.captures.end(),
            [](const auto & a, const auto & b) { return a->last_used < b->last_used; });
        ggml_vk_replay_retire(ctx, std::move(*lru));
        st.captures.erase(lru);
    }
    st.captures.push_back(std::move(cap));
    return status;
}

void ggml_vk_replay_on_sync(ggml_backend_vk_context * ctx) {
    if (!ctx->replay) {
        return;
    }
    for (auto & cap : ctx->replay->captures) {
        cap->in_flight = false;
    }
    for (auto & cap : ctx->replay->retired) {
        ggml_vk_replay_free_capture(ctx, *cap);
    }
    ctx->replay->retired.clear();
}

void ggml_vk_replay_destroy(ggml_backend_vk_context * ctx) {
    if (!ctx->replay) {
        return;
    }
    if (ggml_vk_replay_stats_enabled()) {
        const vk_replay_state & st = *ctx->replay;
        fprintf(stderr, "ggml_vulkan: graph replay: %llu replays, %llu captures, %llu recorded, %llu rejected\n",
            (unsigned long long) st.n_replay, (unsigned long long) st.n_capture,
            (unsigned long long) st.n_record, (unsigned long long) st.n_fail);
    }
    for (auto & cap : ctx->replay->captures) {
        ggml_vk_replay_free_capture(ctx, *cap);
    }
    for (auto & cap : ctx->replay->retired) {
        ggml_vk_replay_free_capture(ctx, *cap);
    }
    delete ctx->replay;
    ctx->replay = nullptr;
}
