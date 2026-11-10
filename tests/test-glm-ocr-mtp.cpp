// NextN/MTP draft head of dense glm4 (GLM-OCR), ported from ik_llama.cpp PR #2814 (c8873ad5b, Iwan Kawrakow and contributors, MIT)
// No GLM-OCR checkpoint with the MTP layer was available, so this runs on synthetic GGUF files with random weights and the shape of GLM-OCR
// (a) the file loads with and without the NextN layer, (b) the MTP graph builds and runs, (c) the main model logits do not change by one bit, (d) with -b the draft head agrees with the CPU
// It says nothing about the accept rate on real text, see docs/quasar/IK-PORT-GLM-OCR-MTP.md
//
// test-glm-ocr-mtp [-b <backend>] [-d <dir>] [-s <seed>] [-k] [--dump] [--kv-f32] [--no-fa] [--q8] [-v]
//   -b        also run on this ggml backend device (CUDA0, ...) and compare with the CPU, default CPU only
//   -d        directory for the generated GGUF files, default the system temp directory
//   -k        keep the files for other engines, default delete
//   --dump    keep the files and write the inputs and logits for scripts/ik-compat/ik-mtp-dump.cpp
//   --kv-f32  F32 K and V cache instead of F16 (needs --no-fa for other engines)
//   --no-fa   no flash attention
//   --q8      Q8_0 matrices (the norms stay F32) instead of F32

// asserts must stay active in Release builds
#undef NDEBUG

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

// staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by the MTP driver)
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

// GLM-OCR shaped: head_dim != n_embd / n_head
constexpr uint32_t N_EMBD    = 128;
constexpr uint32_t N_HEAD    = 4;
constexpr uint32_t N_HEAD_KV = 2;
constexpr uint32_t HEAD_DIM  = 64;
constexpr uint32_t N_FF      = 192;
constexpr uint32_t N_TRUNK   = 2;   // layers of the main model, the NextN layer comes after them
constexpr uint32_t N_ROT     = 32;  // partial rotary, half of the head
constexpr uint32_t N_CTX     = 256;
constexpr int32_t  N_TOK     = 24;  // tokens per run

struct synth_cfg {
    const char * name;
    bool mrope;        // rope.dimension_sections, M-RoPE like the GLM-OCR vision files
    bool tied;         // no output.weight
    bool nextn;        // trailing NextN layer with its tensors
    bool nextn_shared; // nextn.embed_tokens / shared_head_head / shared_head_norm as copies of the trunk tensors
    bool nextn_stub;   // nextn_predict_layers = 1 and block_count counts the layer, but its tensors are not in the file
    bool nextn_all = false; // nextn_predict_layers == block_count, no trunk
};

struct vocab_data {
    std::vector<std::string> tokens;
    std::vector<float>       scores;
    std::vector<int32_t>     types;
};

static vocab_data make_vocab() {
    vocab_data v;
    v.tokens = { "<unk>", "<s>", "</s>" };
    v.types  = { 2, 3, 3 };
    for (int i = 0; i < 256; ++i) {
        char buf[16];
        snprintf(buf, sizeof(buf), "<0x%02X>", i);
        v.tokens.push_back(buf);
        v.types.push_back(6);
    }
    #define SP "\xe2\x96\x81" // the SentencePiece space
    const char * pieces[] = { SP, SP "the", SP "of", SP "and", SP "to", "ing", "ion", "er", "th", "he", "in" };
#undef SP
    for (const char * p : pieces) {
        v.tokens.push_back(p);
        v.types.push_back(1);
    }
    for (char c = 'a'; c <= 'z'; ++c) {
        v.tokens.push_back(std::string(1, c));
        v.types.push_back(1);
    }
    v.scores.assign(v.tokens.size(), 0.0f);
    for (size_t i = 259; i < v.scores.size(); ++i) {
        v.scores[i] = -float(i - 259);
    }
    return v;
}

static const vocab_data & vocab() {
    static const vocab_data v = make_vocab();
    return v;
}

static uint32_t n_vocab() {
    return (uint32_t) vocab().tokens.size();
}

// a normal draw keyed on the tensor name, so that the trunk tensors are the same in every file of one seed
static std::vector<float> draw(const std::string & name, size_t n, uint64_t seed, float mean, float stdev) {
    std::mt19937_64 gen(seed ^ std::hash<std::string>{}(name));
    std::normal_distribution<float> dis(mean, stdev);
    std::vector<float> v(n);
    for (float & x : v) {
        x = dis(gen);
    }
    return v;
}

static bool g_q8 = false; // matrices as Q8_0, norms stay F32

static bool write_gguf(const std::string & path, const synth_cfg & cfg, uint64_t seed) {
    const uint32_t n_layer_all = N_TRUNK + ((cfg.nextn || cfg.nextn_stub) ? 1 : 0);
    const char * arch = "glm4";
    auto key = [&](const char * k) { return std::string(arch) + "." + k; };

    ggml_init_params ip = { ggml_tensor_overhead() * 512, nullptr, /*no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();

    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_str(g, "general.name", "synthetic-glm-ocr");
    gguf_set_val_u32(g, key("context_length").c_str(),                   N_CTX);
    gguf_set_val_u32(g, key("embedding_length").c_str(),                 N_EMBD);
    gguf_set_val_u32(g, key("block_count").c_str(),                      n_layer_all);
    gguf_set_val_u32(g, key("feed_forward_length").c_str(),              N_FF);
    gguf_set_val_u32(g, key("attention.head_count").c_str(),             N_HEAD);
    gguf_set_val_u32(g, key("attention.head_count_kv").c_str(),          N_HEAD_KV);
    gguf_set_val_u32(g, key("attention.key_length").c_str(),             HEAD_DIM);
    gguf_set_val_u32(g, key("attention.value_length").c_str(),           HEAD_DIM);
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32(g, key("rope.dimension_count").c_str(),             N_ROT);
    gguf_set_val_f32(g, key("rope.freq_base").c_str(),                   10000.0f);
    if (cfg.nextn || cfg.nextn_stub || cfg.nextn_all) {
        gguf_set_val_u32(g, key("nextn_predict_layers").c_str(), cfg.nextn_all ? n_layer_all : 1);
    }
    if (cfg.mrope) {
        // sums to N_ROT / 2, text positions are (p, p, p, 0)
        const int32_t sections[4] = { 8, 4, 4, 0 };
        gguf_set_arr_data(g, key("rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    }

    // llama tokenizer, only needed so that other engines accept the file
    {
        const vocab_data & v = vocab();
        std::vector<const char *> toks;
        for (const auto & t : v.tokens) {
            toks.push_back(t.c_str());
        }
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks.data(), toks.size());
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, v.scores.data(), v.scores.size());
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, v.types.data(), v.types.size());
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
        gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", true);
    }

    std::deque<std::vector<uint8_t>> keep; // the bytes must outlive gguf_write_to_file
    std::map<std::string, std::vector<float>> values; // what the copies of the trunk tensors are made from

    auto add = [&](const std::string & name, std::vector<int64_t> ne, std::vector<float> data, bool is_matrix) {
        const ggml_type type = is_matrix && g_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        GGML_ASSERT((size_t) ggml_nelements(t) == data.size());
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        if (type == GGML_TYPE_F32) {
            memcpy(bytes.data(), data.data(), bytes.size());
        } else {
            GGML_ASSERT(ggml_quantize_chunk(type, data.data(), bytes.data(), 0, ne[1], ne[0], nullptr) == bytes.size());
        }
        keep.push_back(std::move(bytes));
        values[name] = std::move(data);
        gguf_add_tensor(g, t);
        gguf_set_tensor_data(g, name.c_str(), keep.back().data());
    };
    auto mat = [&](const std::string & name, int64_t n_in, int64_t n_out) {
        add(name, { n_in, n_out }, draw(name, (size_t) (n_in * n_out), seed, 0.0f, 0.1f), true);
    };
    auto norm = [&](const std::string & name) {
        add(name, { (int64_t) N_EMBD }, draw(name, N_EMBD, seed, 1.0f, 0.1f), false);
    };

    mat ("token_embd.weight", N_EMBD, n_vocab());
    norm("output_norm.weight");
    if (!cfg.tied) {
        mat("output.weight", N_EMBD, n_vocab());
    }

    auto block = [&](uint32_t il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        norm(p + "attn_norm.weight");
        mat (p + "attn_q.weight",      N_EMBD, (int64_t) HEAD_DIM * N_HEAD);
        mat (p + "attn_k.weight",      N_EMBD, (int64_t) HEAD_DIM * N_HEAD_KV);
        mat (p + "attn_v.weight",      N_EMBD, (int64_t) HEAD_DIM * N_HEAD_KV);
        mat (p + "attn_output.weight", (int64_t) HEAD_DIM * N_HEAD, N_EMBD);
        norm(p + "post_attention_norm.weight");
        norm(p + "ffn_norm.weight");
        mat (p + "ffn_up.weight",      N_EMBD, 2 * (int64_t) N_FF); // gate and up fused
        mat (p + "ffn_down.weight",    N_FF, N_EMBD);
        norm(p + "post_ffw_norm.weight");
    };
    for (uint32_t il = 0; il < N_TRUNK; ++il) {
        block(il);
    }

    if (cfg.nextn) {
        const std::string p = "blk." + std::to_string(N_TRUNK) + ".";
        block(N_TRUNK);
        mat (p + "nextn.eh_proj.weight", 2 * (int64_t) N_EMBD, N_EMBD);
        norm(p + "nextn.enorm.weight");
        norm(p + "nextn.hnorm.weight");
        if (cfg.nextn_shared) {
            add(p + "nextn.embed_tokens.weight",     { (int64_t) N_EMBD, (int64_t) n_vocab() }, values["token_embd.weight"], true);
            add(p + "nextn.shared_head_head.weight", { (int64_t) N_EMBD, (int64_t) n_vocab() }, values[cfg.tied ? "token_embd.weight" : "output.weight"], true);
            add(p + "nextn.shared_head_norm.weight", { (int64_t) N_EMBD }, values["output_norm.weight"], false);
        }
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// ---- engine side ----

static bool g_verbose = false;

static void log_cb(ggml_log_level level, const char * text, void *) {
    static bool print = true; // continuation lines follow the decision of the line they continue
    if (level != GGML_LOG_LEVEL_CONT) {
        print = g_verbose || level >= GGML_LOG_LEVEL_WARN;
    }
    if (print) {
        fputs(text, stderr);
    }
}

static llama_model * load_model(const std::string & path, ggml_backend_dev_t dev, bool load_mtp) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : -1;
    mp.load_mtp     = load_mtp;
    return llama_model_load_from_file(path.c_str(), mp);
}

static bool g_kv_f32 = false;
static bool g_no_fa  = false;

static llama_context * make_ctx(llama_model * model, llama_context_type type, llama_context * other) {
    llama_context_params cp = llama_context_default_params();
    if (g_kv_f32) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    if (g_no_fa) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    cp.n_ctx           = N_CTX;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.ctx_type        = type;
    cp.ctx_other       = other;
    return llama_init_from_model(model, cp);
}

struct trunk_out {
    std::vector<float> logits; // N_TOK x n_vocab
    std::vector<float> h;      // N_TOK x n_embd, empty when the context does not export the NextN hidden state
};

static const std::vector<llama_token> & tokens() {
    static std::vector<llama_token> t = [] {
        std::mt19937 gen(1234);
        std::uniform_int_distribution<> dis(3, (int) n_vocab() - 1);
        std::vector<llama_token> v(N_TOK);
        for (auto & x : v) {
            x = dis(gen);
        }
        return v;
    }();
    return t;
}

// all rows are outputs unless only_last
static trunk_out run_trunk(llama_context * ctx, bool nextn_embd, bool only_last = false) {
    llama_set_embeddings_nextn(ctx, nextn_embd, /*masked =*/ false);

    common_batch batch(ctx);
    for (int32_t i = 0; i < N_TOK; ++i) {
        batch.add(tokens()[i], i, 0, !only_last || i == N_TOK - 1);
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

    trunk_out out;
    for (int32_t i = only_last ? N_TOK - 1 : 0; i < N_TOK; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        GGML_ASSERT(l != nullptr);
        out.logits.insert(out.logits.end(), l, l + n_vocab());
        if (nextn_embd) {
            const float * h = llama_get_embeddings_nextn_ith(ctx, i);
            GGML_ASSERT(h != nullptr);
            out.h.insert(out.h.end(), h, h + N_EMBD);
        }
    }
    return out;
}

// the same tokens one decode at a time, for the noise floor of "one batch == token by token"
static std::vector<float> run_trunk_incremental(llama_context * ctx) {
    std::vector<float> logits;
    common_batch batch(ctx);
    for (int32_t i = 0; i < N_TOK; ++i) {
        batch.clear();
        batch.add(tokens()[i], i, 0, true);
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * l = llama_get_logits_ith(ctx, 0);
        GGML_ASSERT(l != nullptr);
        logits.insert(logits.end(), l, l + n_vocab());
    }
    return logits;
}

struct draft_out {
    std::vector<float> logits; // N_TOK x n_vocab
    std::vector<float> h;      // N_TOK x n_embd, the hidden state of the draft head itself
};

// What the MTP driver of common/speculative.cpp does: token k is paired with the hidden state of token k - 1
// (zeros for the first one)
static std::vector<float> paired_h(const std::vector<float> & h_trunk) {
    std::vector<float> p((size_t) N_TOK * N_EMBD, 0.0f);
    memcpy(p.data() + N_EMBD, h_trunk.data(), (size_t) (N_TOK - 1) * N_EMBD * sizeof(float));
    return p;
}

// all rows are outputs here. incremental: one decode per token. embd_rows: the token rows go in as embeddings
// (N_TOK x n_embd), at the same positions, as the rows of an image do
static draft_out run_draft(llama_context * ctx, const std::vector<float> & h_trunk, bool incremental,
        const std::vector<float> * embd_rows = nullptr) {
    llama_set_embeddings_nextn(ctx, true, /*masked =*/ true);

    const std::vector<float> pairs = paired_h(h_trunk);

    draft_out out;
    common_batch batch(ctx);

    auto add_row = [&](int32_t k) {
        int32_t idx;
        if (embd_rows) {
            const llama_pos pos[4] = { k, k, k, 0 }; // (t, y, x, z) of a text position
            idx = batch.add_embd({ embd_rows->data() + (size_t) k * N_EMBD, 1, N_EMBD }, pos, 0, true);
        } else {
            idx = batch.add(tokens()[k], k, 0, true);
        }
        GGML_ASSERT(batch.set_embd_state(idx, { pairs.data() + (size_t) k * N_EMBD, 1, N_EMBD }));
        return idx;
    };
    auto read_row = [&](int32_t idx) {
        const float * l = llama_get_logits_ith(ctx, idx);
        const float * h = llama_get_embeddings_nextn_ith(ctx, idx);
        GGML_ASSERT(l != nullptr && h != nullptr);
        out.logits.insert(out.logits.end(), l, l + n_vocab());
        out.h.insert(out.h.end(), h, h + N_EMBD);
    };

    if (incremental) {
        for (int32_t k = 0; k < N_TOK; ++k) {
            batch.clear();
            add_row(k);
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            read_row(0);
        }
    } else {
        for (int32_t k = 0; k < N_TOK; ++k) {
            add_row(k);
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        for (int32_t k = 0; k < N_TOK; ++k) {
            read_row(k);
        }
    }
    return out;
}

// ---- dump for other engines: scripts/ik-compat/ik-mtp-dump.cpp reads these ----

template <typename T>
static void put(FILE * f, const std::vector<T> & v) {
    GGML_ASSERT(fwrite(v.data(), sizeof(T), v.size(), f) == v.size());
}

// <base>.pairs.bin: int32 n_tok, int32 n_embd, int32 tokens[n_tok], float h[n_tok][n_embd] (the row paired with each token)
// <base>.ours.bin:  int32 n_tok, int32 n_vocab, float trunk_logits[n_tok][n_vocab], float draft_logits[n_tok][n_vocab]
static void dump_run(const std::string & base, const trunk_out & trunk, const draft_out & draft) {
    const std::vector<float> pairs = paired_h(trunk.h);
    FILE * f = fopen((base + ".pairs.bin").c_str(), "wb");
    GGML_ASSERT(f != nullptr);
    const std::vector<int32_t> hdr = { N_TOK, (int32_t) N_EMBD };
    put(f, hdr);
    put(f, std::vector<int32_t>(tokens().begin(), tokens().end()));
    put(f, pairs);
    fclose(f);

    f = fopen((base + ".ours.bin").c_str(), "wb");
    GGML_ASSERT(f != nullptr);
    put(f, std::vector<int32_t>{ N_TOK, (int32_t) n_vocab() });
    put(f, trunk.logits);
    put(f, draft.logits);
    fclose(f);
}

// ---- comparison helpers ----

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size() && !a.empty());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return den > 0.0 ? num / den : (num > 0.0 ? INFINITY : 0.0);
}

static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && !a.empty() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static bool all_finite(const std::vector<float> & a) {
    return !a.empty() && std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); });
}

static double spread(const std::vector<float> & a) {
    const auto mm = std::minmax_element(a.begin(), a.end());
    return (double) *mm.second - (double) *mm.first;
}

static int g_fail = 0;

// activations are quantized to 8 bits in front of every Q8_0 matmul, on the CPU and on the GPU, in different ways
static double tol_backend() { return g_q8 ? 5e-4 : 1e-6; }
static double tol_head()    { return g_q8 ? 1e-3 : 1e-9; }
// a rounding difference of 1e-8 in front of a quantization step can move one element by a whole step
static double tol_batch()   { return g_q8 ? 1e-4 : 1e-7; }

// value: nmse or spread to print next to the check, NAN for none
static void check(bool ok, const char * what, const char * variant, double value = NAN) {
    printf("  [%s] %s", ok ? "OK  " : "FAIL", what);
    if (!std::isnan(value)) {
        printf(" (%.2e)", value);
    }
    printf("\n");
    if (!ok) {
        fprintf(stderr, "FAIL %s: %s\n", variant, what);
        g_fail++;
    }
}

// owns what one engine run needs
struct session {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    llama_context * mtp   = nullptr;

    session(const std::string & path, ggml_backend_dev_t dev, bool load_mtp, bool want_mtp_ctx) {
        model = load_model(path, dev, load_mtp);
        GGML_ASSERT(model != nullptr && "failed to load the model");
        ctx = make_ctx(model, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr);
        GGML_ASSERT(ctx != nullptr && "failed to create the context");
        if (want_mtp_ctx) {
            mtp = make_ctx(model, LLAMA_CONTEXT_TYPE_MTP, ctx);
            GGML_ASSERT(mtp != nullptr && "failed to create the MTP context");
        }
    }
    ~session() {
        if (mtp) { llama_free(mtp); }
        llama_free(ctx);
        llama_model_free(model);
    }
};

struct cpu_ref {
    trunk_out trunk;
    draft_out draft;
};

static void run_variant(const synth_cfg & vcfg, const std::string & dir, uint64_t seed, bool keep_files, bool dump,
        ggml_backend_dev_t cpu, ggml_backend_dev_t gpu) {
    printf("variant %s\n", vcfg.name);

    synth_cfg a = vcfg;  a.nextn = false; a.nextn_shared = false; a.nextn_stub = false;
    synth_cfg b = vcfg;  b.nextn = true;  b.nextn_shared = false; b.nextn_stub = false;
    synth_cfg s = vcfg;  s.nextn = true;  s.nextn_shared = true;  s.nextn_stub = false;
    synth_cfg t = vcfg;  t.nextn = false; t.nextn_shared = false; t.nextn_stub = true;

    const std::string base = dir + "/glm-ocr-mtp-" + vcfg.name + (g_q8 ? "-q8" : "");
    const std::string pa = base + "-trunk.gguf";
    const std::string pb = base + "-nextn.gguf";
    const std::string ps = base + "-nextn-shared.gguf";
    const std::string pt = base + "-nextn-stub.gguf";
    GGML_ASSERT(write_gguf(pa, a, seed) && write_gguf(pb, b, seed) && write_gguf(ps, s, seed) && write_gguf(pt, t, seed));

    // a file that counts every block as a NextN layer has no model, the load must fail and not crash
    {
        synth_cfg x = vcfg;  x.nextn = false; x.nextn_shared = false; x.nextn_stub = false; x.nextn_all = true;
        const std::string px = base + "-all-nextn.gguf";
        GGML_ASSERT(write_gguf(px, x, seed));
        llama_model * m = load_model(px, cpu, true);
        check(m == nullptr, "nextn_predict_layers == block_count is refused at load", vcfg.name);
        if (m) {
            llama_model_free(m);
        }
        std::error_code ec;
        std::filesystem::remove(px, ec);
    }

    cpu_ref ref;

    // (a) + (c): loads, and the main model does not change with the NextN layer in the file
    {
        session A(pa, cpu, false, false);
        check(llama_model_n_layer_nextn(A.model) == 0, "trunk-only file: n_layer_nextn == 0", vcfg.name);
        {
            llama_context * refused = make_ctx(A.model, LLAMA_CONTEXT_TYPE_MTP, A.ctx);
            check(refused == nullptr, "trunk-only file: an MTP context is refused", vcfg.name);
            if (refused) {
                llama_free(refused);
            }
        }
        const trunk_out ta = run_trunk(A.ctx, false);
        check(all_finite(ta.logits) && spread(ta.logits) > 0.1, "trunk logits finite and not flat", vcfg.name, spread(ta.logits));

        {
            session B(pb, cpu, false, false);
            check(llama_model_n_layer_nextn(B.model) == 1, "nextn file, nextn not loaded: n_layer_nextn == 1", vcfg.name);
            check(bit_equal(ta.logits, run_trunk(B.ctx, false).logits), "logits bit-identical, nextn tensors in the file but not loaded", vcfg.name);
        }
        {
            session B(pb, cpu, true, false);
            check(bit_equal(ta.logits, run_trunk(B.ctx, false).logits), "logits bit-identical, nextn tensors loaded", vcfg.name);
        }
        {
            session B(pb, cpu, true, false);
            const trunk_out tb = run_trunk(B.ctx, true);
            check(bit_equal(ta.logits, tb.logits), "logits bit-identical, nextn tensors loaded and hidden state exported", vcfg.name);
            check(all_finite(tb.h), "exported hidden state finite", vcfg.name);
            ref.trunk = tb;

            // the exported hidden state is the normalized one the head reads: tied head means logits = tok_embd . h
            if (vcfg.tied) {
                std::vector<float> emb(N_EMBD * (size_t) n_vocab());
                GGML_ASSERT(llama_model_get_tok_embd(B.model, emb.data()) == emb.size());
                std::vector<float> lg(tb.logits.size());
                for (int32_t i = 0; i < N_TOK; ++i) {
                    for (uint32_t v = 0; v < n_vocab(); ++v) {
                        double acc = 0.0;
                        for (uint32_t d = 0; d < N_EMBD; ++d) {
                            acc += (double) emb[(size_t) v * N_EMBD + d] * (double) tb.h[(size_t) i * N_EMBD + d];
                        }
                        lg[(size_t) i * n_vocab() + v] = (float) acc;
                    }
                }
                const double e = nmse(tb.logits, lg);
                check(e < tol_head(), "exported hidden state is the one the output head reads (tied)", vcfg.name, e);
            }

            // last row only, the rows are cropped before the last layer without the export and after the final norm with it
            session B1(pb, cpu, true, false);
            const trunk_out last_off = run_trunk(B1.ctx, false, true);
            session B2(pb, cpu, true, false);
            const trunk_out last_on = run_trunk(B2.ctx, true, true);
            const double e = nmse(last_off.logits, last_on.logits);
            check(e < 1e-9, "last-row logits agree with and without the hidden state export", vcfg.name, e);
        }
        {
            session T(pt, cpu, true, false);
            check(llama_model_n_layer_nextn(T.model) == 1, "stub file (layer counted, tensors absent) loads with load_mtp", vcfg.name);
            check(bit_equal(ta.logits, run_trunk(T.ctx, false).logits), "stub file: logits bit-identical", vcfg.name);
        }
    }

    // (b): the MTP graph
    {
        session B(pb, cpu, true, true);
        const draft_out d1 = run_draft(B.mtp, ref.trunk.h, false);
        check(all_finite(d1.logits) && all_finite(d1.h), "draft logits and hidden state finite", vcfg.name);
        check(spread(d1.logits) > 0.1, "draft logits not flat", vcfg.name, spread(d1.logits));

        // the MTP layer has a KV cache of its own, a batch must give what token by token gives. The kernels differ
        // between one row and many (F16 KV cache, flash attention), so the trunk sets the noise floor: a wrong
        // position or mask is several orders of magnitude above it.
        session B1(pb, cpu, true, false);
        const double floor = nmse(ref.trunk.logits, run_trunk_incremental(B1.ctx));
        check(floor < 1e-7, "trunk: one batch == token by token (noise floor)", vcfg.name, floor);
        session B2(pb, cpu, true, true);
        const draft_out d2 = run_draft(B2.mtp, ref.trunk.h, true);
        const double e = nmse(d1.logits, d2.logits);
        check(e < tol_batch(), "one batch == token by token (MTP KV cache, positions, mask)", vcfg.name, e);
        const double eh = nmse(d1.h, d2.h);
        check(eh < tol_batch(), "draft hidden state, one batch == token by token", vcfg.name, eh);

        session B3(pb, cpu, true, true);
        check(bit_equal(d1.logits, run_draft(B3.mtp, ref.trunk.h, false).logits), "draft deterministic", vcfg.name);

        // the head reads the hidden state and the token, not only one of them
        std::vector<float> h_alt = ref.trunk.h;
        for (size_t i = 0; i < h_alt.size(); ++i) {
            h_alt[i] = -0.5f * h_alt[i] + 0.1f;
        }
        session B4(pb, cpu, true, true);
        const double eg = nmse(d1.logits, run_draft(B4.mtp, h_alt, false).logits);
        check(eg > 1e-3, "draft logits depend on the hidden state", vcfg.name, eg);

        // the optional nextn tensors present as copies of the trunk ones == their fallbacks to the trunk tensors
        session S(ps, cpu, true, true);
        check(bit_equal(d1.logits, run_draft(S.mtp, ref.trunk.h, false).logits), "nextn.embed_tokens/shared_head_* copies == fallback to the trunk tensors", vcfg.name);

        // vision rows: the same rows as embeddings must give the same logits as the token ids do
        if (vcfg.mrope) {
            std::vector<float> rows((size_t) N_TOK * N_EMBD);
            GGML_ASSERT(llama_model_get_tok_embd_rows(B.model, tokens().data(), N_TOK, rows.data()) == rows.size());
            session E(pb, cpu, true, true);
            const draft_out de = run_draft(E.mtp, ref.trunk.h, false, &rows);
            check(bit_equal(d1.logits, de.logits), "embedding rows (image) give the logits of the token ids", vcfg.name);
        }

        ref.draft = d1;
        if (dump) {
            dump_run(base, ref.trunk, ref.draft);
        }
    }

    // (d): the same on another backend, the draft head fed with the hidden states of the CPU run
    if (gpu != nullptr) {
        session A(pa, gpu, false, false);
        const trunk_out ga = run_trunk(A.ctx, false);
        llama_memory_clear(llama_get_memory(A.ctx), true);
        check(bit_equal(ga.logits, run_trunk(A.ctx, false).logits), "backend: trunk-only run is deterministic", vcfg.name);
        session B(pb, gpu, true, true);
        check(bit_equal(ga.logits, run_trunk(B.ctx, false).logits), "backend: logits bit-identical with the nextn tensors loaded", vcfg.name);
        llama_memory_clear(llama_get_memory(B.ctx), true);
        // the extra graph output can change what the backend fuses, so only close here
        const trunk_out gb = run_trunk(B.ctx, true);
        const double ex = nmse(ga.logits, gb.logits);
        check(ex < 1e-10, "backend: logits with the hidden state exported vs without", vcfg.name, ex);
        const double et = nmse(ref.trunk.logits, gb.logits);
        check(et < 10 * tol_backend(), "backend: trunk logits vs CPU", vcfg.name, et);

        const draft_out gd = run_draft(B.mtp, ref.trunk.h, false);
        check(all_finite(gd.logits) && all_finite(gd.h), "backend: draft logits finite", vcfg.name);
        const double ed = nmse(ref.draft.logits, gd.logits);
        check(ed < tol_backend(), "backend: draft head logits vs CPU, same inputs", vcfg.name, ed);
        const double eh = nmse(ref.draft.h, gd.h);
        check(eh < tol_backend(), "backend: draft hidden state vs CPU", vcfg.name, eh);

        // the end to end chain on the backend: its own hidden states into its own head
        session B2(pb, gpu, true, true);
        const trunk_out gb2 = run_trunk(B2.ctx, true);
        const draft_out gd2 = run_draft(B2.mtp, gb2.h, false);
        const double ec = nmse(ref.draft.logits, gd2.logits);
        check(ec < 10 * tol_backend(), "backend: trunk -> draft chain vs CPU", vcfg.name, ec);
    }

    if (!keep_files) {
        for (const auto & p : { pa, pb, ps, pt, base + ".pairs.bin", base + ".ours.bin" }) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string backend;
    std::string dir;
    uint64_t    seed = 42;
    bool        keep = false;
    bool        dump = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-b" || arg == "--backend") && i + 1 < argc) {
            backend = argv[++i];
        } else if ((arg == "-d" || arg == "--dir") && i + 1 < argc) {
            dir = argv[++i];
        } else if ((arg == "-s" || arg == "--seed") && i + 1 < argc) {
            seed = strtoull(argv[++i], nullptr, 10);
        } else if (arg == "-k" || arg == "--keep") {
            keep = true;
        } else if (arg == "--dump") {
            dump = true;
            keep = true;
        } else if (arg == "--kv-f32") {
            g_kv_f32 = true;
        } else if (arg == "--no-fa") {
            g_no_fa = true;
        } else if (arg == "--q8") {
            g_q8 = true;
        } else if (arg == "-v") {
            g_verbose = true;
        } else {
            fprintf(stderr, "usage: %s [-b <backend>] [-d <dir>] [-s <seed>] [-k] [--dump] [--kv-f32] [--no-fa] [--q8] [-v]\n", argv[0]);
            return 2;
        }
    }

    if (dir.empty()) {
        std::error_code ec;
        dir = std::filesystem::temp_directory_path(ec).string();
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    ggml_backend_dev_t gpu = nullptr;
    if (!backend.empty()) {
        gpu = ggml_backend_dev_by_name(backend.c_str());
        if (gpu == nullptr) {
            fprintf(stderr, "backend '%s' not found\n", backend.c_str());
            return 1;
        }
        printf("backend under test: %s (%s)\n", ggml_backend_dev_name(gpu), ggml_backend_dev_description(gpu));
    }

    const synth_cfg variants[] = {
        // name         mrope  tied   nextn  shared stub
        { "plain",      false, false, false, false, false },
        { "mrope",      true,  false, false, false, false },
        { "tied",       false, true,  false, false, false },
    };
    for (const synth_cfg & v : variants) {
        run_variant(v, dir, seed, keep, dump, cpu, gpu);
    }

    llama_backend_free();

    if (g_fail != 0) {
        printf("%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
