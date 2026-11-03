#pragma once

#include "ggml-backend.h"

#include <vector>

// Registers host memory (typically the mmap'd expert weights of host-resident MoE layers) with the GPU backends
// that support it (ggml_backend_register_host_buffer: CUDA cudaHostRegister, Vulkan VK_EXT_external_memory_host),
// so host -> device uploads from it are direct DMA instead of a pageable staging copy.
//
// Pinning locks the pages in RAM for the lifetime of the object. LLAMA_MOE_PIN_HOST=0 disables it.
class llama_host_pin {
public:
    llama_host_pin() = default;
    ~llama_host_pin();

    llama_host_pin(const llama_host_pin &) = delete;
    llama_host_pin & operator=(const llama_host_pin &) = delete;

    // pin the memory of the given host tensors on the backends of the given devices; nearby tensors are merged into
    // ranges of at most max_range bytes. Returns the number of bytes pinned (0 if nothing could be pinned).
    size_t pin(const std::vector<const ggml_tensor *> & tensors, const std::vector<ggml_backend_dev_t> & devs,
            size_t max_range = (size_t) 1 << 30);

    size_t pinned_bytes() const { return bytes; }

private:
    struct range {
        void * ptr;
        void (*unregister_fn)(void *);
    };

    std::vector<range> ranges;
    size_t bytes = 0;
};
