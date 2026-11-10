// Runs the NextN/MTP draft head of ik_llama.cpp (MIT) on the inputs that tests/test-glm-ocr-mtp --dump wrote and compares its logits with ours (docs/quasar/IK-PORT-GLM-OCR-MTP.md)
//
//   IK=/path/to/ik_llama.cpp          # CPU build with shared libs in $IK/build-cpu
//   c++ -O1 -std=c++17 ik-mtp-dump.cpp -o ik-mtp-dump -I$IK/include -I$IK/ggml/include -L$IK/build-cpu/src -L$IK/build-cpu/ggml/src -lllama -lggml -Wl,-rpath,$IK/build-cpu/src:$IK/build-cpu/ggml/src
//   test-glm-ocr-mtp -d out --dump
//   ik-mtp-dump out/glm-ocr-mtp-plain-nextn-shared.gguf out/glm-ocr-mtp-plain    # model file, base of the .pairs.bin / .ours.bin
//
// Use the -nextn-shared file: ik applies no head norm without nextn.shared_head_norm, we fall back to output_norm
// Runs: the main model on the tokens (vs our main model), the draft head over one batch (MTP_OP_UPDATE_ACCEPTED, vs our draft head), the draft head one token per decode (MTP_OP_DRAFT_GEN)
// Environment: KV_F32=1 F32 KV cache (ik needs flash attention for that, and its kernel aborts on F32 K at these sizes), NO_FA=1 no flash attention, ROWS=1 per-row numbers

#include "llama.h"

// not in llama.h, but exported by libllama: copies the rows, llama_set_draft_input_hidden_state keeps the pointer and
// sizes it from the last graph that was built
bool llama_set_draft_input_hidden_state_copy(struct llama_context * ctx, const float * hidden_state, size_t n_floats);

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<char> read_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    std::vector<char> data(ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(data.data(), 1, data.size(), f) != data.size()) {
        exit(2);
    }
    fclose(f);
    return data;
}

static double nmse(const float * a, const float * b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return den > 0.0 ? num / den : 0.0;
}

// fraction of rows with the same top-1 token
static double top1_agree(const float * a, const float * b, size_t rows, size_t n_vocab) {
    size_t same = 0;
    for (size_t r = 0; r < rows; ++r) {
        const float * x = a + r * n_vocab;
        const float * y = b + r * n_vocab;
        same += std::max_element(x, x + n_vocab) - x == std::max_element(y, y + n_vocab) - y;
    }
    return (double) same / (double) rows;
}

static double max_abs(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf base   (base.pairs.bin, base.ours.bin from test-glm-ocr-mtp --dump)\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string base       = argv[2];

    const std::vector<char> pairs = read_file(base + ".pairs.bin");
    const std::vector<char> ours  = read_file(base + ".ours.bin");

    const int32_t * ph     = (const int32_t *) pairs.data();
    const int32_t   n_tok  = ph[0];
    const int32_t   n_embd = ph[1];
    const int32_t * tokens = ph + 2;
    const float *   h      = (const float *) (tokens + n_tok);

    const int32_t * oh      = (const int32_t *) ours.data();
    const int32_t   n_vocab = oh[1];
    const float *   our_trunk = (const float *) (oh + 2);
    const float *   our_draft = our_trunk + (size_t) n_tok * n_vocab;
    if (oh[0] != n_tok) {
        fprintf(stderr, "dump mismatch\n");
        return 2;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap     = true;
    mp.mtp          = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    if (llama_n_vocab(model) != n_vocab) {
        fprintf(stderr, "n_vocab %d != %d\n", llama_n_vocab(model), n_vocab);
        return 1;
    }

    auto make_ctx = [&](bool mtp, llama_mtp_op_type op) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.mtp             = mtp;
        cp.mtp_op_type     = op;
        cp.embeddings      = mtp;
        if (getenv("KV_F32")) { // the same cache type as test-glm-ocr-mtp --kv-f32, takes the F16 rounding of K and V out of the comparison
            cp.type_k = GGML_TYPE_F32;
            cp.type_v = GGML_TYPE_F32;
        }
        if (getenv("NO_FA")) {
            cp.flash_attn = false;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(stderr, "failed to create the context\n");
            exit(1);
        }
        return ctx;
    };

    auto fill = [&](llama_batch & b, int first, int n) {
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i]     = tokens[first + i];
            b.pos[i]       = first + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = true;
        }
    };

    const size_t nv = n_vocab;
    int rc = 0;

    // main model
    {
        llama_context * ctx = make_ctx(false, MTP_OP_NONE);
        llama_batch b = llama_batch_init(n_tok, 0, 1);
        fill(b, 0, n_tok);
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "main decode failed\n");
            return 1;
        }
        std::vector<float> lg;
        for (int i = 0; i < n_tok; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            lg.insert(lg.end(), l, l + nv);
        }
        printf("main model     vs ours: nmse %.3e  max|d| %.3e  top1 agree %.3f\n",
                nmse(our_trunk, lg.data(), lg.size()), max_abs(our_trunk, lg.data(), lg.size()), top1_agree(our_trunk, lg.data(), n_tok, nv));
        llama_batch_free(b);
        llama_free(ctx);
    }

    // draft head, one batch
    std::vector<float> ik_batch;
    {
        llama_context * ctx = make_ctx(true, MTP_OP_UPDATE_ACCEPTED);
        llama_set_mtp_op_type(ctx, MTP_OP_UPDATE_ACCEPTED);
        if (!llama_set_draft_input_hidden_state_copy(ctx, h, (size_t) n_tok * n_embd)) {
            return 1;
        }
        llama_batch b = llama_batch_init(n_tok, 0, 1);
        fill(b, 0, n_tok);
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "draft decode failed\n");
            return 1;
        }
        for (int i = 0; i < n_tok; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            if (!l) {
                fprintf(stderr, "no logits for row %d\n", i);
                return 1;
            }
            ik_batch.insert(ik_batch.end(), l, l + nv);
        }
        const double e = nmse(our_draft, ik_batch.data(), ik_batch.size());
        printf("draft head     vs ours: nmse %.3e  max|d| %.3e  top1 agree %.3f\n",
                e, max_abs(our_draft, ik_batch.data(), ik_batch.size()), top1_agree(our_draft, ik_batch.data(), n_tok, nv));
        if (getenv("ROWS")) {
            for (int i = 0; i < n_tok; ++i) {
                const float * x = our_draft + (size_t) i * nv;
                const float * y = ik_batch.data() + (size_t) i * nv;
                printf("  row %2d  token %3d  nmse %.3e  top1 ours %3d  ik %3d\n", i, tokens[i], nmse(x, y, nv),
                        (int) (std::max_element(x, x + nv) - x), (int) (std::max_element(y, y + nv) - y));
            }
        }
        if (!(e < 1e-6)) {
            rc = 1;
        }
        llama_batch_free(b);
        llama_free(ctx);
    }

    // draft head, one token per decode
    {
        llama_context * ctx = make_ctx(true, MTP_OP_DRAFT_GEN);
        llama_set_mtp_op_type(ctx, MTP_OP_DRAFT_GEN);
        llama_batch b = llama_batch_init(1, 0, 1);
        std::vector<float> ik_inc;
        for (int k = 0; k < n_tok; ++k) {
            if (!llama_set_draft_input_hidden_state_copy(ctx, h + (size_t) k * n_embd, n_embd)) {
                return 1;
            }
            fill(b, k, 1);
            if (llama_decode(ctx, b) != 0) {
                fprintf(stderr, "draft decode %d failed\n", k);
                return 1;
            }
            const float * l = llama_get_logits_ith(ctx, 0);
            ik_inc.insert(ik_inc.end(), l, l + nv);
        }
        printf("draft, 1 token vs ik batch: nmse %.3e  vs ours: nmse %.3e\n",
                nmse(ik_batch.data(), ik_inc.data(), ik_inc.size()), nmse(our_draft, ik_inc.data(), ik_inc.size()));
        llama_batch_free(b);
        llama_free(ctx);
    }

    llama_free_model(model);
    return rc;
}
