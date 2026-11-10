// GGUF compatibility with files written by ik_llama.cpp:
//   1. a tensor whose ggml type id has no implementation in this build is rejected cleanly by the GGUF reader
//   2. a deepseek41 model with ik_llama.cpp metadata key names (and without the kv / index source layer arrays)
//      loads through the key alias shim and produces the same logits as the original
//   3. ik_llama.cpp's NVFP4_KS (type id 168, NVFP4 blocks behind a float row scale) and the other ik ids above this
//      build's type range are refused with a message naming the type; mainline NVFP4 (type 40) loads
//
// usage: test-gguf-ik-compat [--models <dir with deepseek41-moe.gguf from test-llama-archs -o>]

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++n_fail; } } while (0)

static std::string tmp_dir() {
    return std::filesystem::temp_directory_path().string();
}

// write a one-tensor GGUF, then patch the stored tensor type id to `type_id`
static bool write_gguf_with_type(const std::string & path, int32_t type_id, bool agention_trellis = false) {
    ggml_init_params ip = { 1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_set_name(t, "ik_guard_tensor");
    memset(t->data, 0, ggml_nbytes(t));

    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    if (agention_trellis) {
        gguf_set_val_u32(g, "agention.trellis.state_bits", 15);
    }
    gguf_add_tensor(g, t);
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    if (!ok) {
        return false;
    }

    // tensor info: name, n_dims (u32), ne[0] (i64), type (i32)
    FILE * f = fopen(path.c_str(), "r+b");
    if (!f) {
        return false;
    }
    std::vector<uint8_t> buf(4096);
    const size_t n = fread(buf.data(), 1, buf.size(), f);
    const char * name = "ik_guard_tensor";
    const size_t name_len = strlen(name);
    for (size_t i = 0; i + name_len + 4 + 8 + 4 <= n; ++i) {
        if (memcmp(buf.data() + i, name, name_len) == 0) {
            const size_t pos = i + name_len + 4 + 8;
            int32_t old_type;
            memcpy(&old_type, buf.data() + pos, 4);
            if (old_type != GGML_TYPE_F32) {
                break;
            }
            fseek(f, (long) pos, SEEK_SET);
            fwrite(&type_id, 4, 1, f);
            fclose(f);
            return true;
        }
    }
    fclose(f);
    return false;
}

static void test_unknown_type_guard() {
    // ik_llama.cpp ids this build does not implement (runtime-only Q8_K128, a row-interleaved type) and an id nobody uses
    for (int32_t type_id : { 150, 337, 9999 }) {
        const std::string path = tmp_dir() + "/test-gguf-ik-compat-type-" + std::to_string(type_id) + ".gguf";
        CHECK(write_gguf_with_type(path, type_id), "could not write test gguf for type %d", type_id);
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        CHECK(g == nullptr, "gguf with unimplemented type %d was accepted", type_id);
        if (g) {
            gguf_free(g);
        }
        std::filesystem::remove(path);
    }
    // a gap inside [0, GGML_TYPE_COUNT) without type traits (removed upstream types 4, 5)
    for (int32_t type_id : { 4, 5 }) {
        const std::string path = tmp_dir() + "/test-gguf-ik-compat-gap-" + std::to_string(type_id) + ".gguf";
        CHECK(write_gguf_with_type(path, type_id), "could not write test gguf for type %d", type_id);
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        CHECK(g == nullptr, "gguf with type gap %d was accepted", type_id);
        if (g) {
            gguf_free(g);
        }
        std::filesystem::remove(path);
    }
}

// ik_llama.cpp Agention trellis files store TQ2_T/TQK6/TQK7/TQP5-7 under ids 144-149 (= IQ4_KS/IQ2_KS/IQ4_KSS/... here);
// with agention.trellis.state_bits present they must be refused, without it 144 is our IQ4_KS and must load
static void test_agention_trellis_guard() {
    for (int32_t type_id : { 144, 145, 146 }) {
        for (bool trellis : { true, false }) {
            const std::string path = tmp_dir() + "/test-gguf-ik-compat-trellis-" + std::to_string(type_id) + (trellis ? "-t" : "-n") + ".gguf";
            CHECK(write_gguf_with_type(path, type_id, trellis), "could not write test gguf for type %d", type_id);
            gguf_init_params gp = { true, nullptr };
            gguf_context * g = gguf_init_from_file(path.c_str(), gp);
            if (trellis) {
                CHECK(g == nullptr, "agention trellis gguf with type %d was accepted", type_id);
            } else {
                CHECK(g != nullptr, "plain gguf with ik type %d was rejected", type_id);
            }
            if (g) {
                gguf_free(g);
            }
            std::filesystem::remove(path);
        }
    }
}

static std::string g_log;

static void capture_log(enum ggml_log_level, const char * text, void *) {
    g_log += text;
}

// ik_llama.cpp ids 159-168 (R8 repacks, Agention trellis types, NVFP4_KS) must never be read as one of our types. NVFP4_KS = 168
// stores a float row scale in front of every row, so decoding it as anything else gives garbage without an error.
// Mainline NVFP4 is type 40 in both trees; it is the native NVFP4 here (its per-tensor scale is a separate ".scale" tensor).
static void test_nvfp4_ids() {
    for (int32_t type_id = 159; type_id <= 168; ++type_id) {
        const std::string path = tmp_dir() + "/test-gguf-ik-compat-nvfp4-" + std::to_string(type_id) + ".gguf";
        CHECK(write_gguf_with_type(path, type_id), "could not write test gguf for type %d", type_id);
        g_log.clear();
        ggml_log_set(capture_log, nullptr);
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        ggml_log_set(nullptr, nullptr);
        CHECK(g == nullptr, "gguf with ik type %d was accepted", type_id);
        if (g) {
            gguf_free(g);
        }
        CHECK(g_log.find("ik_llama.cpp") != std::string::npos, "type %d: error does not name ik_llama.cpp: %s", type_id, g_log.c_str());
        if (type_id == 168) {
            CHECK(g_log.find("NVFP4_KS") != std::string::npos, "type 168: error does not name NVFP4_KS: %s", g_log.c_str());
        }
        std::filesystem::remove(path);
    }

    // mainline NVFP4 loads as our NVFP4, with and without an ik trellis tag (the tag only concerns ids 144-149)
    for (bool trellis : { false, true }) {
        const std::string path = tmp_dir() + "/test-gguf-ik-compat-nvfp4-40.gguf";
        CHECK(write_gguf_with_type(path, GGML_TYPE_NVFP4, trellis), "could not write test gguf for type 40");
        gguf_init_params gp = { true, nullptr };
        ggml_context * meta = nullptr;
        gp.ctx = &meta;
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        CHECK(g != nullptr, "mainline NVFP4 (type 40) gguf was rejected (trellis tag %d)", (int) trellis);
        if (g) {
            const ggml_tensor * t = ggml_get_tensor(meta, "ik_guard_tensor");
            CHECK(t != nullptr && t->type == GGML_TYPE_NVFP4, "type 40 did not load as GGML_TYPE_NVFP4");
            gguf_free(g);
        }
        if (meta) {
            ggml_free(meta);
        }
        std::filesystem::remove(path);
    }
}

// rewrite `src` with ik_llama.cpp key names for the deepseek41 Engram / candidate metadata and without the source
// layer arrays that ik derives from the tensors
static bool rewrite_with_ik_keys(const std::string & src, const std::string & dst) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = { false, &meta };
    gguf_context * in = gguf_init_from_file(src.c_str(), gp);
    if (!in) {
        return false;
    }

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);

    const std::string a = "deepseek41.";
    const std::pair<std::string, std::string> renames[] = {
        { "ple.layers",                              "engram.layer_ids"                   },
        { "ple.ngram_size",                          "engram.max_ngram_size"              },
        { "ple.heads_per_ngram",                     "engram.head_count"                  },
        { "embedding_length_per_layer_input",        "engram.key_length"                  },
        { "ple.layer_multipliers",                   "engram.multipliers"                 },
        { "ple.head_offsets",                        "engram.offsets"                     },
        { "ple.head_vocab_sizes",                    "engram.primes"                      },
        { "engram.pad_token_id",                     "engram.pad_id"                      },
        { "attention.indexer.candidate_source_layer", "attention.candidate_source_layer_id" },
        { "attention.indexer.candidate_block_size",   "attention.candidate_block_size"      },
        { "attention.indexer.candidate_top_k_blocks", "attention.candidate_topk_blocks"     },
    };

    int n_renamed = 0;
    for (const auto & r : renames) {
        const std::string ours = a + r.first;
        const std::string ik   = a + r.second;
        const int64_t id = gguf_find_key(in, ours.c_str());
        if (id < 0) {
            continue;
        }
        // copy the value under the new name with the typed setters
        const enum gguf_type t = gguf_get_kv_type(in, id);
        const char * key = ik.c_str();
        switch (t) {
            case GGUF_TYPE_UINT32: gguf_set_val_u32(out, key, gguf_get_val_u32(in, id)); break;
            case GGUF_TYPE_INT32:  gguf_set_val_i32(out, key, gguf_get_val_i32(in, id)); break;
            case GGUF_TYPE_UINT64: gguf_set_val_u64(out, key, gguf_get_val_u64(in, id)); break;
            case GGUF_TYPE_ARRAY:
                {
                    const enum gguf_type at = gguf_get_arr_type(in, id);
                    const size_t esz = at == GGUF_TYPE_UINT64 || at == GGUF_TYPE_INT64 ? 8 : 4;
                    std::vector<char> data((const char *) gguf_get_arr_data(in, id),
                                           (const char *) gguf_get_arr_data(in, id) + esz*gguf_get_arr_n(in, id));
                    gguf_set_arr_data(out, key, at, data.data(), gguf_get_arr_n(in, id));
                } break;
            default:
                gguf_free(out);
                gguf_free(in);
                ggml_free(meta);
                return false;
        }
        gguf_remove_key(out, ours.c_str());
        ++n_renamed;
    }
    gguf_remove_key(out, (a + "attention.kv_source_layers").c_str());
    gguf_remove_key(out, (a + "attention.indexer.source_layers").c_str());

    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        gguf_add_tensor(out, ggml_get_tensor(meta, gguf_get_tensor_name(in, i)));
    }
    const bool ok = n_renamed == (int) (sizeof(renames)/sizeof(renames[0])) && gguf_write_to_file(out, dst.c_str(), false);
    gguf_free(out);
    gguf_free(in);
    ggml_free(meta);
    return ok;
}

static std::vector<float> run_logits(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return {};
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = 256;
    cp.n_batch  = 16;
    cp.n_ubatch = 16;
    cp.n_threads = cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return {};
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> tokens;
    for (int i = 0; i < 12; ++i) {
        tokens.push_back((llama_token) ((i*37 + 5) % n_vocab));
    }
    llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
    std::vector<float> out;
    if (llama_decode(ctx, batch) == 0) {
        const float * l = llama_get_logits_ith(ctx, -1);
        out.assign(l, l + n_vocab);
    }
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

static void test_deepseek41_ik_keys(const std::string & models_dir) {
    const std::string src = models_dir + "/deepseek41-moe.gguf";
    if (!std::filesystem::exists(src)) {
        fprintf(stderr, "skip deepseek41 ik metadata test: %s not found\n", src.c_str());
        return;
    }
    const std::string dst = tmp_dir() + "/test-gguf-ik-compat-deepseek41-ik.gguf";
    CHECK(rewrite_with_ik_keys(src, dst), "could not rewrite %s with ik_llama.cpp keys", src.c_str());

    const std::vector<float> ref = run_logits(src);
    const std::vector<float> ik  = run_logits(dst);
    CHECK(!ref.empty(), "reference deepseek41 model failed to run");
    CHECK(!ik.empty(),  "deepseek41 model with ik_llama.cpp keys failed to load or run");
    if (!ref.empty() && ref.size() == ik.size()) {
        double max_diff = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, (double) std::fabs(ref[i] - ik[i]));
        }
        CHECK(max_diff == 0.0, "logits differ with ik_llama.cpp keys: max |diff| = %g", max_diff);
        fprintf(stderr, "deepseek41 ik metadata: %zu logits, max |diff| = %g\n", ref.size(), max_diff);
    }
    std::filesystem::remove(dst);
}

int main(int argc, char ** argv) {
    std::string models_dir;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            models_dir = argv[++i];
        }
    }

    llama_backend_init();

    test_unknown_type_guard();
    test_agention_trellis_guard();
    test_nvfp4_ids();
    if (!models_dir.empty()) {
        test_deepseek41_ik_keys(models_dir);
    }

    llama_backend_free();

    if (n_fail > 0) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    fprintf(stderr, "all checks passed\n");
    return 0;
}
