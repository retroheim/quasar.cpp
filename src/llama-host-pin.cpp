#include "llama-host-pin.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>

using register_fn_t   = bool (*)(void *, size_t);
using unregister_fn_t = void (*)(void *);

bool llama_host_pin_prefer_load(size_t model_bytes) {
    if (const char * env = getenv("LLAMA_LOAD_PINNED")) {
        return strcmp(env, "0") != 0;
    }
    // MemAvailable/MemTotal in KiB; without /proc/meminfo keep the mmap
    uint64_t avail = 0;
    uint64_t total = 0;
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "MemAvailable:") {
            avail = val << 10;
        } else if (key == "MemTotal:") {
            total = val << 10;
        }
    }
    if (avail == 0 || total == 0) {
        return false;
    }
    const uint64_t headroom = std::max<uint64_t>((uint64_t) 4 << 30, total/8);
    return (uint64_t) model_bytes + headroom <= avail;
}

llama_host_pin::~llama_host_pin() {
    for (const range & r : ranges) {
        r.unregister_fn(r.ptr);
    }
}

size_t llama_host_pin::pin(const std::vector<const ggml_tensor *> & tensors, const std::vector<ggml_backend_dev_t> & devs, size_t max_range) {
    if (const char * env = getenv("LLAMA_MOE_PIN_HOST")) {
        if (strcmp(env, "0") == 0) {
            return 0;
        }
    }

    // one registration per backend registry (a registry pins for all of its devices)
    std::vector<std::pair<register_fn_t, unregister_fn_t>> fns;
    std::set<ggml_backend_reg_t> seen;
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr || !seen.insert(reg).second) {
            continue;
        }
        auto reg_fn   = (register_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto unreg_fn = (unregister_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (reg_fn && unreg_fn) {
            fns.emplace_back(reg_fn, unreg_fn);
        }
    }
    if (fns.empty()) {
        return 0;
    }

    // merge the tensors into contiguous ranges; small gaps between the expert tensors of a layer (its other weights)
    // are pinned with them, which keeps the number of registrations low
    std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    for (const ggml_tensor * t : tensors) {
        if (t == nullptr || t->data == nullptr) {
            continue;
        }
        const uintptr_t b = (uintptr_t) t->data;
        spans.emplace_back(b, b + ggml_nbytes(t));
    }
    if (spans.empty()) {
        return 0;
    }
    std::sort(spans.begin(), spans.end());

    const uintptr_t max_gap = (uintptr_t) 64 << 20;
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto & s : spans) {
        if (!merged.empty() && s.first <= merged.back().second + max_gap && s.second - merged.back().first <= max_range) {
            merged.back().second = std::max(merged.back().second, s.second);
        } else {
            merged.push_back(s);
        }
    }

    size_t n_failed = 0;
    for (const auto & m : merged) {
        for (const auto & f : fns) {
            if (f.first((void *) m.first, m.second - m.first)) {
                ranges.push_back({ (void *) m.first, f.second });
                bytes += m.second - m.first;
            } else {
                n_failed++;
            }
        }
    }

    if (bytes > 0) {
        LLAMA_LOG_INFO("%s: pinned %.2f MiB of host weights in %zu ranges for direct uploads\n", __func__,
                bytes/1024.0/1024.0, ranges.size());
    }
    if (n_failed > 0) {
        // without any pinned range this is the expected outcome on backends that need an opt-in (GGML_CUDA_REGISTER_HOST)
        llama_log_internal(bytes > 0 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_DEBUG,
                "%s: %zu host ranges could not be pinned, uploads from them use a staging copy\n", __func__, n_failed);
    }
    return bytes;
}
