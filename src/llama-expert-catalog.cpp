#include "llama-expert-catalog.h"

#include "llama.h"
#include "llama-impl.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cstdio>
#include <map>
#include <stdexcept>

uint64_t llama_expert_layer::expert_nbytes() const {
    uint64_t n = 0;
    for (const auto & p : parts) {
        n += p.expert_nbytes;
    }
    return n;
}

int32_t llama_expert_layer::find_part(const std::string & role) const {
    for (size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].role == role) {
            return (int32_t) i;
        }
    }
    return -1;
}

// parse blk.<il>.<role> where role contains "_exps"; returns false for anything else
static bool llama_expert_parse_name(const char * name, int32_t & il, std::string & role) {
    int n_read = 0;
    int layer  = -1;
    if (sscanf(name, "blk.%d.%n", &layer, &n_read) != 1 || n_read <= 0 || layer < 0) {
        return false;
    }
    role = name + n_read;
    if (role.find("_exps") == std::string::npos) {
        return false;
    }
    il = layer;
    return true;
}

llama_expert_catalog llama_expert_catalog::from_files(const std::vector<std::string> & paths) {
    if (paths.empty()) {
        throw std::runtime_error("expert catalog: no model files");
    }

    llama_expert_catalog cat;
    cat.files = paths;

    std::map<int32_t, llama_expert_layer> layers;

    for (size_t fi = 0; fi < paths.size(); ++fi) {
        ggml_context * ctx = nullptr;
        gguf_init_params params = {
            /*.no_alloc =*/ true,
            /*.ctx      =*/ &ctx,
        };
        gguf_context * gctx = gguf_init_from_file(paths[fi].c_str(), params);
        if (gctx == nullptr) {
            throw std::runtime_error(format("expert catalog: failed to read GGUF %s", paths[fi].c_str()));
        }

        const size_t  data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors   = gguf_get_n_tensors(gctx);

        for (int64_t ti = 0; ti < n_tensors; ++ti) {
            const char * name = gguf_get_tensor_name(gctx, ti);

            int32_t     il = -1;
            std::string role;
            if (!llama_expert_parse_name(name, il, role)) {
                continue;
            }

            const ggml_tensor * t = ggml_get_tensor(ctx, name);
            GGML_ASSERT(t != nullptr);

            // the expert index is the last dimension; everything after it must be 1
            const int n_dims = ggml_n_dims(t);
            if (n_dims < 2) {
                continue;
            }
            const int     dim      = n_dims - 1;
            const int64_t n_expert = t->ne[dim];
            if (n_expert < 1 || (uint64_t) t->nb[dim] * (uint64_t) n_expert != ggml_nbytes(t)) {
                LLAMA_LOG_WARN("%s: %s is not contiguous along the expert dimension, skipping\n", __func__, name);
                continue;
            }

            llama_expert_part part;
            part.name          = name;
            part.role          = role;
            part.file          = (uint32_t) fi;
            part.offset        = data_offset + gguf_get_tensor_offset(gctx, ti);
            part.expert_nbytes = t->nb[dim];
            part.expert_stride = t->nb[dim];
            part.type          = (int32_t) t->type;
            for (int i = 0; i < 4; ++i) {
                part.ne[i] = t->ne[i];
            }

            auto & layer = layers[il];
            if (layer.il < 0) {
                layer.il       = il;
                layer.n_expert = (int32_t) n_expert;
            } else if (layer.n_expert != n_expert) {
                gguf_free(gctx);
                ggml_free(ctx);
                throw std::runtime_error(format("expert catalog: layer %d mixes %d and %" PRId64 " experts (%s)",
                        il, layer.n_expert, n_expert, name));
            }
            layer.parts.push_back(std::move(part));
        }

        gguf_free(gctx);
        ggml_free(ctx);
    }

    int32_t max_il = -1;
    for (auto & [il, layer] : layers) {
        std::sort(layer.parts.begin(), layer.parts.end(),
                [](const llama_expert_part & a, const llama_expert_part & b) { return a.role < b.role; });
        cat.layers.push_back(std::move(layer));
        max_il = std::max(max_il, il);
    }

    cat.layer_index.assign(max_il + 1, -1);
    for (size_t i = 0; i < cat.layers.size(); ++i) {
        cat.layer_index[cat.layers[i].il] = (int32_t) i;
    }

    return cat;
}

std::vector<std::string> llama_expert_catalog::split_paths(const std::string & path) {
    gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (gctx == nullptr) {
        throw std::runtime_error(format("expert catalog: failed to read GGUF %s", path.c_str()));
    }

    uint16_t n_split = 1;
    const int64_t kid = gguf_find_key(gctx, "split.count");
    if (kid >= 0) {
        n_split = gguf_get_val_u16(gctx, kid);
    }
    gguf_free(gctx);

    if (n_split <= 1) {
        return { path };
    }

    std::vector<char> buf(PATH_MAX + 64, 0);
    const int32_t n = llama_split_prefix(buf.data(), buf.size(), path.c_str(), 0, n_split);
    if (n <= 0) {
        throw std::runtime_error(format("expert catalog: %s is not the first split of %d", path.c_str(), n_split));
    }
    const std::string prefix(buf.data(), n);

    std::vector<std::string> paths;
    for (int32_t i = 0; i < n_split; ++i) {
        const int32_t m = llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, n_split);
        paths.emplace_back(buf.data(), m);
    }
    return paths;
}

const llama_expert_layer * llama_expert_catalog::layer(int32_t il) const {
    if (il < 0 || il >= (int32_t) layer_index.size() || layer_index[il] < 0) {
        return nullptr;
    }
    return &layers[layer_index[il]];
}

uint64_t llama_expert_catalog::total_bytes() const {
    uint64_t n = 0;
    for (const auto & l : layers) {
        n += l.expert_nbytes() * (uint64_t) l.n_expert;
    }
    return n;
}

uint64_t llama_expert_catalog::max_expert_nbytes() const {
    uint64_t n = 0;
    for (const auto & l : layers) {
        n = std::max(n, l.expert_nbytes());
    }
    return n;
}

size_t llama_expert_catalog::n_experts_total() const {
    size_t n = 0;
    for (const auto & l : layers) {
        n += (size_t) l.n_expert;
    }
    return n;
}
