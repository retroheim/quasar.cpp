#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-kv-policy.h"
#include "llama-kv-stream-config.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-expert-runtime.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return the *effective* K/V cache tensor types currently in use by the memory object.
    // this can differ from what was requested via llama_context_params.type_k/type_v because
    // some memory implementations silently rewrite the requested type (e.g. TurboQuant
    // auto-asymmetric upgrades K to q8_0 for high-GQA-ratio models - see llama_kv_cache ctor).
    // returns GGML_TYPE_COUNT if the memory object has no single meaningful K/V type
    // (e.g. pure recurrent memory, or a composite cache like DSV4 whose sub-caches can
    // legitimately hold different types).
    enum ggml_type get_kv_type_k() const;
    enum ggml_type get_kv_type_v() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    // LLAMA_MTP_PREFILL_LEAN: unmasked nextn rows alternate between two host buffers, so the rows of the previous
    // decode stay readable (without waiting for the current one) until the next decode
    int64_t get_embeddings_nextn_gen() const { return nextn_gen; }
    const float * get_embeddings_nextn_gen_data(int64_t gen);

    float * get_embeddings_layer_inp(uint32_t lid);

    // multi-layer hidden-state tap (EAGLE3 / dspark target-feature reuse).
    // get_embeddings_capture_ith returns the concatenated [n_capture * n_embd] row
    // for output position i, captured layers laid out in capture order.
    float *  get_embeddings_capture();
    float *  get_embeddings_capture_ith(int32_t i);
    uint32_t get_n_capture() const;
    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);
    void set_decode_phase(enum llama_decode_phase phase);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);

    // register the ordered set of intermediate layers to capture. pass an empty
    // list to disable. the concatenation order follows the order of layer_ids.
    void set_capture_layers(const std::vector<int32_t> & layer_ids);

    // dspark drafter: stage the target-tap context window consumed by the next
    // decode() call. feat is [n_ctx_rows * n_embd_cap] row-major (row i is
    // position pos[i]'s raw concatenated multi-layer tap feature, pre dspark.fc).
    // pass n_ctx_rows <= 0 (or feat == nullptr) to clear the staged context.
    void set_dspark_ctx(const float * feat, int64_t n_ctx_rows, int64_t n_embd_cap, const int32_t * pos);

    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);

    // ARC-LAB: chained MTP drafts (llama-ext.h llama_mtp_chain_support / llama_set_mtp_chain / llama_get_mtp_chain_ids)
    int32_t         mtp_chain_support() const;
    void            prepare_mtp_chain();
    void            set_mtp_chain(uint32_t n_steps);
    const int32_t * get_mtp_chain_ids();
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    llama_kv_policy kv_policy;  // TurboQuant / attention-rotation policy, resolved once

    struct kv_stream_phase_arena_owner {
        struct layout {
            size_t kv_bytes = 0;
            size_t compute_offset = 0;
            size_t compute_bytes = 0;
            uint32_t ring_slots = 0;
            uint32_t resident_pages_per_layer = 0;
            std::vector<size_t> backend_sizes;
        };

        void * arena = nullptr;
        void (*free_fn)(void *) = nullptr;
        bool (*set_compute_fn)(void *, size_t, size_t) = nullptr;
        ggml_backend_buffer_type_t (*buffer_type_fn)(void *) = nullptr;
        bool (*graph_reset_fn)(ggml_backend_t) = nullptr;
        ggml_backend_dev_t device = nullptr;
        ggml_backend_buffer_type_t buffer_type = nullptr;
        size_t arena_bytes = 0;
        size_t page_bytes = 0;
        size_t conversion_bytes = 0;
        uint32_t layer_count = 0;
        uint32_t minimum_ring_slots = 8;
        size_t backend_index = SIZE_MAX;
        size_t max_nodes = 0;
        size_t current_kv_bytes = 0;
        size_t current_compute_offset = 0;
        size_t current_compute_bytes = 0;
        uint32_t current_ring_slots = 0;
        llama_kv_stream_decode_ring decode_ring;
        bool decode = false;
        bool configured = false;
        layout prefill;
        layout token_generation;
        uint32_t verify_max = 1;
        uint32_t decode_reserve_tokens = 1;

        ~kv_stream_phase_arena_owner() {
            if (arena != nullptr) {
                free_fn(arena);
            }
        }
    };

    bool kv_stream_switch_phase(bool decode, uint32_t active_tokens, uint32_t query_tokens);

    // Declared before memory and scheduler so their arena leases are released first.
    kv_stream_phase_arena_owner kv_stream_phase_arena;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    // dspark drafter: staged target-tap context window for the next decode call.
    // see llama_dspark_ctx in llama-graph.h for why this needs its own side channel
    // instead of riding batch.token/embd.
    llama_dspark_ctx dspark_ctx;
    llama_moe_cache_ptr moe_cache;

    // tiered expert residency, device side (pointer tables, T0) [EXPERIMENTAL]
    std::unique_ptr<llama_expert_runtime> expert_rt;

    // the MoE offload the graphs use: expert residency when on, else the MoE cache, else none
    // declared after both so it is destroyed first
    std::unique_ptr<llama_moe_offload> moe_offload;

    friend const llama_expert_runtime * llama_get_expert_runtime(const llama_context * ctx);

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    // concatenated multi-layer hidden states (2-dimensional array:
    // [n_outputs][n_capture_layers * n_embd]). populated only when
    // cparams.n_capture_layers > 0 and the model graph filled t_h_capture.
    buffer_view<float> embd_capture = { nullptr, 0 };

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        // with pipeline parallelism, upload all the experts of the next MoE ops of the graph
        bool upload_all = false;

        // not reset: a graph was computed since the last synchronization of the scheduler, before and with this graph
        bool prev_in_flight = false;
        bool in_flight      = false;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
            upload_all = false;
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // the Hadamard transforms this context's graphs consult: the model's own, plus the target's when the model
    // borrows its token embeddings or output head through ctx_other (those tensors keep the target's folding)
    llama_hadamard hdmd;

    // The optional device table uses draft indices for trimmed heads and token IDs for full heads.
    ggml_tensor *           mtp_chain_embd = nullptr;
    ggml_context_ptr        mtp_chain_ctx;
    ggml_backend_buffer_ptr mtp_chain_buf;
    bool                    mtp_chain_embd_tried = false;
    std::vector<int32_t>    mtp_chain_vocab;   // draft-head index -> token id (empty: no draft head, indices are tokens)
    std::vector<int32_t>    mtp_chain_out;
    std::vector<int32_t>    mtp_chain_tok;     // mtp_chain_out mapped to token ids

    // ARC-LAB: graphs kept per batch shape, each with its own scheduler, so a batch whose shape (rows, sequences, chain
    // steps) and KV lengths match an earlier one reuses its built and allocated graph: no build, split or allocation, and
    // the other decodes keep their own reusable graph in gf_res_prev. Used by chained MTP drafts and by the small batches
    // of a speculative target
    struct graph_cache_entry {
        ggml_backend_sched_ptr sched;
        std::array<llm_graph_result_ptr, 2> res;
        llm_graph_result * active = nullptr;
        uint64_t last_use = 0; // graph_cache_uses at the last lookup, the smallest one is evicted
    };
    std::map<uint64_t, graph_cache_entry> graph_cache;
    uint64_t            graph_cache_uses = 0;
    graph_cache_entry * graph_cache_cur = nullptr; // the entry whose scheduler + graphs are swapped in
    bool                graph_cache_tgt = true;    // false after a failed allocation
    graph_cache_entry * graph_cache_find(const llama_ubatch & ubatch);
    void                graph_cache_swap(graph_cache_entry * entry); // nullptr: back to the context's own
    uint32_t                mtp_chain_n_out = 0;

    // ARC-LAB: LLAMA_MTP_DRAFT_TIMING=1: per chain decode, whether its cached graph was reused (else why not) and the
    // host time of process_ubatch's parts; printed to stderr every 64 chain decodes
    struct mtp_chain_reuse_stats {
        int                        n = 0, reused = 0;
        double                     build_ms = 0, set_ms = 0, compute_ms = 0;
        std::map<std::string, int> miss;
        void report();
    };
    mtp_chain_reuse_stats mtp_chain_rs;

    // LLAMA_HOST_TIMING=N: every N decode() calls, log where host time goes (graph reuse/build/alloc,
    // set_inputs, compute launch+wait, and the rest of decode), plus graph reuse miss reasons
    struct host_timing_stats {
        int                        n_decode = 0, n_ubatch = 0, reused = 0;
        int64_t                    n_tokens = 0;
        double                     decode_ms = 0, build_ms = 0, alloc_ms = 0, set_ms = 0, compute_ms = 0;
        double                     sync_ms = 0, gap_ms = 0;  // device wait in synchronize(); host time from sync to next decode
        int                        n_sync = 0, n_gap = 0;
        std::map<std::string, int> miss;
        std::map<int, int>         ubatch_sizes;
        void report(const char * tag);
    };
    host_timing_stats host_ts;
    int               host_timing_every = 0;
    int64_t           host_t_sync_end   = 0;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;
    // LLAMA_MTP_PREFILL_LEAN double buffer for unmasked nextn rows (see get_embeddings_nextn_gen_data)
    ggml_backend_buffer_ptr buf_nextn_alt;
    int64_t   nextn_gen      = 0;        // decodes that produced unmasked nextn rows
    float   * nextn_cur      = nullptr;  // rows of decode nextn_gen
    float   * nextn_prev     = nullptr;  // rows of decode nextn_gen - 1 (nullptr: gone)
    ggml_backend_t       nextn_backend = nullptr;
    ggml_backend_event_t nextn_ev[2]   = { nullptr, nullptr };
    bool      nextn_ev_set[2] = { false, false };
    const void * nextn_buf_seen = nullptr; // buf_output at the previous decode (a reallocation drops the old rows)

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;
    bool sync_pending       = true;  // ARC-LAB: work queued since the last synchronize (LLAMA_SYNC_TRIM)

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;
    enum llama_decode_phase decode_phase =
        LLAMA_DECODE_PHASE_AUTOMATIC;

    // the compute buffers fit the worst-case graph of sched_reserve, reserved with this number of sequences [TAG_PIPELINE_RESERVE]
    bool     worst_case_reserved = false;
    uint32_t n_seqs_worst_case   = 1;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
