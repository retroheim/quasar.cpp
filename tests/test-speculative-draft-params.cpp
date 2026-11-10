// the params a draft model is loaded with must not inherit the target's memory placement or smart expert reduction (-ser)
// (ik_llama.cpp PR #2838: "spec: reset draft offload defaults")

// asserts must stay active in Release builds
#undef NDEBUG

#include "common.h"
#include "speculative.h"

#include <cassert>
#include <cstdio>
#include <string>

static llama_model_tensor_buft_override make_override(const char * pattern) {
    llama_model_tensor_buft_override o = {};
    o.pattern = pattern;
    o.buft    = nullptr;
    return o;
}

// a target configured the way a big MoE is: tensor overrides (-ot / -cmoe / -ncmoe), MoE cache, expert residency tiers
static common_params make_target() {
    common_params p;
    p.tensor_buft_overrides.push_back(make_override("blk\\.[0-9]+\\.ffn_(up|down|gate)_exps"));
    p.tensor_buft_overrides.push_back({nullptr, nullptr}); // list terminator, as -ot leaves it
    p.moe_cache_size    = (size_t) 4 << 30;
    p.expert_ram_size   = (size_t) 8 << 30;
    p.expert_blob_dir   = "/tmp/expert-blobs";
    p.expert_blob_size  = (size_t) 16 << 30;
    p.expert_vram_size  = (size_t) 2 << 30;
    p.ser_min_experts   = 4; // -ser 4,0.2
    p.ser_thresh        = 0.2f;
    return p;
}

static void test_reset_helper() {
    common_params p = make_target();
    common_speculative_reset_draft_offload_defaults(p);

    assert(p.moe_cache_size   == 0);
    assert(p.expert_ram_size  == 0);
    assert(p.expert_blob_dir.empty());
    assert(p.expert_blob_size == 0);
    assert(p.expert_vram_size == 0);
    assert(p.ser_min_experts  == -1);
    assert(p.ser_thresh       == 0.0f);
}

// a separate draft model: the draft's own tensor list replaces the target's, memory tiers are dropped
static void test_separate_draft_model() {
    common_params target = make_target();

    target.speculative.draft.mparams.path = "draft.gguf"; // makes has_dft() true
    assert(target.speculative.has_dft());
    target.speculative.draft.tensor_buft_overrides.push_back(make_override("blk\\.0\\.attn"));

    const common_params draft = common_base_params_to_speculative(target);

    assert(draft.model.path == "draft.gguf");
    assert(draft.tensor_buft_overrides.size() == 1);
    assert(std::string(draft.tensor_buft_overrides[0].pattern) == "blk\\.0\\.attn");

    assert(draft.moe_cache_size   == 0);
    assert(draft.expert_ram_size  == 0);
    assert(draft.expert_blob_dir.empty());
    assert(draft.expert_blob_size == 0);
    assert(draft.expert_vram_size == 0);
    assert(draft.ser_min_experts  == -1);
    assert(draft.ser_thresh       == 0.0f);

    // the target's params are left alone
    assert(target.tensor_buft_overrides.size() == 2);
    assert(target.moe_cache_size  == ((size_t) 4 << 30));
    assert(target.expert_ram_size == ((size_t) 8 << 30));
    assert(target.ser_min_experts == 4);
    assert(target.ser_thresh      == 0.2f);
}

// no draft model file (MTP or ngram speculation): the memory tiers and -ser still never reach the draft context
static void test_no_draft_model() {
    common_params target = make_target();
    assert(!target.speculative.has_dft());

    const common_params draft = common_base_params_to_speculative(target);

    assert(draft.moe_cache_size   == 0);
    assert(draft.expert_ram_size  == 0);
    assert(draft.expert_blob_dir.empty());
    assert(draft.expert_blob_size == 0);
    assert(draft.expert_vram_size == 0);
    assert(draft.ser_min_experts  == -1);
    assert(draft.ser_thresh       == 0.0f);
}

int main() {
    test_reset_helper();
    test_separate_draft_model();
    test_no_draft_model();

    printf("test-speculative-draft-params: OK\n");
    return 0;
}
