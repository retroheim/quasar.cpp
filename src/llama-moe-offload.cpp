#include "llama-moe-offload.h"

#include "llama-impl.h"
#include "llama-moe-cache.h"
#include "llama-expert-runtime.h"

#include "ggml.h"

//
// upstream MoE cache: slot maps copied by the scheduler copy callback
//

namespace {

class moe_offload_cache : public llama_moe_offload {
public:
    explicit moe_offload_cache(llama_moe_cache & cache) : cache(cache) {}

    const char * name() const override { return "moe_cache"; }

    // the slot lookup of upstream's llama_moe_cache::build_lookup: the slots of the selected experts, and with a CPU share
    // the ids of the misses the CPU computes from the host experts
    layer begin_layer(const build_ctx & b, int il, ggml_tensor * selected, ggml_tensor * /*weights*/,
            ggml_tensor * /*x*/, int /*gating_op*/, bool weight_before_ffn,
            ggml_tensor * w_up, ggml_tensor * w_gate, ggml_tensor * w_down, ggml_tensor * w_gate_up, bool biases) override {
        GGML_ASSERT(b.g != nullptr);
        const llama_moe_cache_lookup lookup = cache.build_lookup(*b.g, { il, w_up, w_gate, w_down, w_gate_up, weight_before_ffn, biases }, selected);
        layer l;
        l.slots   = lookup.slots;
        l.cpu_ids = lookup.cpu_ids;
        l.il      = il;
        return l;
    }

    ggml_tensor * mul_mat_id(const build_ctx & b, const layer * l, ggml_tensor * w, ggml_tensor * cur,
            ggml_tensor * /*ids*/, const std::function<void(ggml_tensor *)> & set_prec) override {
        if (l == nullptr || l->slots == nullptr) {
            return nullptr;
        }
        // the experts in the MoE cache are selected by their slots; the CPU part reads the host experts by its ids
        ggml_tensor * res = ggml_mul_mat_id(b.ctx, l->cached ? cache.get_experts(w) : w, cur, l->slots);
        set_prec(res);
        return res;
    }

    // upstream's llama_moe_cache::build_experts: the cached experts, plus the misses of the CPU share from the host experts
    ggml_tensor * build_experts(const build_ctx & b, const layer & l, const build_experts_fn & build) override {
        if (l.slots == nullptr) {
            return build(&l);
        }
        struct trampoline {
            const layer *            base;
            const build_experts_fn * build;
        } tr = { &l, &build };
        const llama_moe_cache_lookup lookup = { l.il, l.slots, l.cpu_ids };
        return cache.build_experts(*b.g, lookup, /*cur =*/ nullptr, /*selected_experts =*/ nullptr,
                [](ggml_tensor * /*cur*/, ggml_tensor * /*ids*/, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    const trampoline & t = *static_cast<const trampoline *>(user_data);
                    layer part = *t.base;
                    part.slots  = mm_ids;
                    part.cached = cached;
                    return (*t.build)(&part);
                }, &tr);
    }

    const ggml_tensor * alias(const ggml_tensor * w) const override {
        return cache.get_experts(w);
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) override {
        return cache.copy(backend, src, dst, graph);
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) override {
        return cache.copy_experts(backend, w, dst, e, last);
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        return cache.memory_breakdown();
    }

    stats_t stats() const override {
        size_t hits = 0, misses = 0, cpu = 0, bytes = 0;
        cache.get_stats(hits, misses, cpu, bytes);
        stats_t st;
        st.selections     = hits + misses;
        st.device_hits    = hits;
        st.cpu_experts    = cpu;
        st.bytes_uploaded = bytes;
        return st;
    }

private:
    llama_moe_cache & cache;
};

//
// tiered expert residency: pointer tables, with a CPU branch for the experts no device holds
//

class moe_offload_runtime : public llama_moe_offload {
public:
    explicit moe_offload_runtime(llama_expert_runtime & rt) : rt(rt) {}

    const char * name() const override { return "expert_residency"; }

    layer begin_layer(const build_ctx & b, int il, ggml_tensor * selected, ggml_tensor * weights,
            ggml_tensor * x, int gating_op, bool /*weight_before_ffn*/,
            ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, bool /*biases*/) override {
        layer l;

        // record the selection of a bound layer (promotion heat, eviction score, lookahead, stream-mode fetch)
        ggml_tensor * ids_obs = rt.observe_ids(b.ctx, il, selected, weights, x, gating_op);
        if (ids_obs == nullptr) {
            return l;
        }
        b.cb(ids_obs, "ffn_moe_ids_obs", il);
        ggml_build_forward_expand(b.gf, ids_obs);
        if (ggml_tensor * w_obs = rt.weights_node(il)) {
            b.cb(w_obs, "ffn_moe_weights_obs", il);
            ggml_build_forward_expand(b.gf, w_obs);
        }

        l.bound = true;

        // slot-remap flavor (no pointer tables on this device): the ids of the two branches, for small graphs only
        rt.remap_ids(b.ctx, il, selected, &l.slots, &l.slots_host);
        return l;
    }

    ggml_tensor * mul_mat_id(const build_ctx & b, const layer * l, ggml_tensor * w, ggml_tensor * cur,
            ggml_tensor * ids, const std::function<void(ggml_tensor *)> & set_prec) override {
        llama_expert_binding bnd;
        if ((l != nullptr && !l->bound) || !rt.bind(b.ctx, w, bnd)) {
            return nullptr;
        }

        // Each branch must run where its table is valid: the device branch on the device of its placeholder (the
        // entries are T0 slots and pinned T1 addresses for that device), the stream-mode CPU branch on the CPU (its
        // NULL entries mean "skip", which only the CPU MUL_MAT_ID understands). The placeholders are not WEIGHTS
        // buffers, so the scheduler would place these nodes by their neighbours (and op offload could move a CPU
        // branch to a GPU); pin them explicitly.
        const auto pin = [&](ggml_tensor * t, ggml_backend_dev_t dev) {
            if (b.sched == nullptr || dev == nullptr) {
                return;
            }
            for (int i = 0; i < ggml_backend_sched_get_n_backends(b.sched); ++i) {
                ggml_backend_t be = ggml_backend_sched_get_backend(b.sched, i);
                if (be != nullptr && ggml_backend_get_device(be) == dev) {
                    ggml_backend_sched_set_tensor_backend(b.sched, t, be);
                    return;
                }
            }
        };
        const auto pin_buf = [&](ggml_tensor * t, const ggml_tensor * placeholder) {
            if (placeholder != nullptr && placeholder->buffer != nullptr) {
                pin(t, ggml_backend_buft_get_device(ggml_backend_buffer_get_type(placeholder->buffer)));
            }
        };
        const auto pin_cpu = [&](ggml_tensor * t) {
            pin(t, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        };

        if (bnd.host_experts != nullptr) {
            if (l == nullptr || l->slots == nullptr || l->slots_host == nullptr) {
                return nullptr; // a large graph: the model tensors, offloaded like without residency
            }
            // T0 branch: the slot array, ids remapped to slots; zero-copy branch: the model's pinned experts read by the
            // device over PCIe, ids of the experts T0 does not hold. Each branch writes zeros for the other one's slots.
            ggml_tensor * res_t0 = ggml_mul_mat_id(b.ctx, bnd.experts, cur, l->slots);
            set_prec(res_t0);
            ggml_tensor * res_zc = ggml_mul_mat_id(b.ctx, bnd.host_experts, cur, l->slots_host);
            set_prec(res_zc);
            return ggml_add(b.ctx, res_t0, res_zc);
        }

        // resident mode, prompt-size graph: the model tensors, offloaded like without residency (see use_model_tensors)
        if (bnd.cpu_table == nullptr && bnd.n_waves <= 1 && rt.use_model_tensors(ids->ne[1])) {
            return nullptr;
        }

        // device branch: the experts are read through the layer's pointer table (T0 slot or pinned T1)
        ggml_tensor * res = ggml_mul_mat_id(b.ctx, bnd.experts, cur, ids);
        ggml_mul_mat_id_set_expert_table(res, bnd.table);
        set_prec(res);
        if (bnd.cpu_table != nullptr || bnd.n_waves > 1) {
            pin_buf(res, bnd.experts); // stream mode only: resident mode places these by its usual rules
        }

        ggml_tensor * res_cpu = nullptr;
        if (bnd.cpu_table != nullptr) {
            // stream mode: the CPU computes the selected experts the device branch does not have; every row is
            // non-zero in exactly one of the two branches
            res_cpu = ggml_mul_mat_id(b.ctx, bnd.cpu_experts, cur, ids);
            ggml_mul_mat_id_set_expert_table(res_cpu, bnd.cpu_table);
            set_prec(res_cpu);
            pin_cpu(res_cpu);
        } else if (bnd.n_waves > 1) {
            // the missing experts do not fit in T1 at once: the CPU branch runs in waves of disjoint experts
            ggml_tensor * prev = nullptr;
            for (int k = 0; k < bnd.n_waves; ++k) {
                ggml_tensor * mm = ggml_mul_mat_id(b.ctx, bnd.cpu_experts, cur, ids);
                ggml_mul_mat_id_set_expert_table(mm, rt.cpu_wave_table(b.ctx, w, k, prev));
                set_prec(mm);
                pin_cpu(mm);
                res_cpu = res_cpu ? ggml_add(b.ctx, res_cpu, mm) : mm;
                prev = mm;
            }
            rt.cpu_wave_done(w, prev);
        }

        return res_cpu ? ggml_add(b.ctx, res, res_cpu) : res;
    }

    const ggml_tensor * alias(const ggml_tensor * w) const override {
        ggml_tensor * experts = nullptr;
        ggml_tensor * table   = nullptr;
        return rt.bind(w, &experts, &table) ? experts : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) override {
        return rt.copy_experts(backend, w, dst, e, last);
    }

    void begin_batch(uint32_t n_tokens) override {
        rt.begin_batch(n_tokens);
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        return rt.memory_breakdown();
    }

    void end_ubatch(ggml_backend_sched_t sched) override {
        rt.end_ubatch(sched);
    }

    stats_t stats() const override {
        const llama_expert_runtime_stats s = rt.stats();
        stats_t st;
        st.selections     = s.selections;
        st.device_hits    = s.hits_t0 + s.hits_zc;
        st.cpu_experts    = s.cpu_experts;
        st.bytes_uploaded = s.bytes_uploaded;
        return st;
    }

private:
    llama_expert_runtime & rt;
};

} // namespace

std::unique_ptr<llama_moe_offload> llama_moe_offload_from_cache(llama_moe_cache & cache) {
    return std::make_unique<moe_offload_cache>(cache);
}

std::unique_ptr<llama_moe_offload> llama_moe_offload_from_runtime(llama_expert_runtime & rt) {
    return std::make_unique<moe_offload_runtime>(rt);
}

void llama_moe_offload_log_stats(const llama_moe_offload & off) {
    const llama_moe_offload::stats_t st = off.stats();
    if (st.selections == 0) {
        return;
    }
    LLAMA_LOG_INFO("llama_moe_offload: %s: selections = %llu, device hits = %llu (%.2f%%), cpu experts = %llu, uploaded = %.2f MiB\n",
            off.name(), (unsigned long long) st.selections, (unsigned long long) st.device_hits,
            100.0*st.device_hits/st.selections, (unsigned long long) st.cpu_experts, st.bytes_uploaded/1024.0/1024.0);
}
