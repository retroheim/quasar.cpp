#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Catalog of the routed experts of a MoE model: for each MoE layer, the GGUF byte ranges of every expert.
//
// Experts are found generically from the tensor names and shapes: any tensor named blk.<il>.<...>_exps.<...> is an
// expert-sliced tensor, and its last dimension is the expert index (ne[2] for the [n_in, n_out, n_expert] weights,
// ne[1] for [n_out, n_expert] biases/scales). No per-architecture table is needed.

// one expert-sliced tensor of a MoE layer: expert e occupies [offset + e*expert_stride, +expert_nbytes) in file `file`
struct llama_expert_part {
    std::string name;              // full tensor name, e.g. blk.3.ffn_up_exps.weight
    std::string role;              // name without the blk.<il>. prefix, e.g. ffn_up_exps.weight
    uint32_t    file          = 0; // index into llama_expert_catalog::files
    uint64_t    offset        = 0; // absolute file offset of expert 0
    uint64_t    expert_nbytes = 0; // bytes of one expert
    uint64_t    expert_stride = 0; // distance between consecutive experts (== expert_nbytes, the slices are contiguous)
    int32_t     type          = -1; // ggml_type
    int64_t     ne[4]         = { 1, 1, 1, 1 };
};

struct llama_expert_layer {
    int32_t il       = -1;
    int32_t n_expert = 0;

    std::vector<llama_expert_part> parts; // sorted by role

    // bytes of one expert summed over all parts
    uint64_t expert_nbytes() const;

    // index of the part with the given role, -1 if missing
    int32_t find_part(const std::string & role) const;
};

struct llama_expert_catalog {
    std::vector<std::string>        files;
    std::vector<llama_expert_layer> layers;      // MoE layers only, sorted by il
    std::vector<int32_t>            layer_index; // il -> index into layers, -1 for dense layers

    // build from the GGUF files of a model (all splits, in split order); throws std::runtime_error on failure
    static llama_expert_catalog from_files(const std::vector<std::string> & paths);

    // the paths of all splits of the model whose first (or only) file is `path`, using its split.count key
    static std::vector<std::string> split_paths(const std::string & path);

    const llama_expert_layer * layer(int32_t il) const;

    bool     empty()             const { return layers.empty(); }
    uint64_t total_bytes()       const; // bytes of all experts of all layers
    uint64_t max_expert_nbytes() const;
    size_t   n_experts_total()   const;
};
