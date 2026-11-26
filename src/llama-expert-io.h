#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Asynchronous batched file reads for the expert residency tiers.
//
// Reads opened with O_DIRECT need the file offset, the length and the destination address aligned to
// LLAMA_EXPERT_IO_ALIGN; callers align their ranges (see llama_expert_io_align_range). A read that reaches the end of
// the file completes with fewer bytes, which is not an error as long as nbytes_min bytes arrived (the aligned tail
// past the data may lie beyond the end of the file; a file cut short in the data fails the read with -EIO).

#define LLAMA_EXPERT_IO_ALIGN 4096

enum llama_expert_io_backend {
    LLAMA_EXPERT_IO_AUTO  = 0, // io_uring when built with it and the kernel allows it, otherwise pread
    LLAMA_EXPERT_IO_URING = 1,
    LLAMA_EXPERT_IO_PREAD = 2,
};

struct llama_expert_io_read {
    int      fd     = -1;
    uint64_t offset = 0;
    size_t   nbytes = 0;
    void *   dst    = nullptr;
    size_t   nbytes_min = 0; // bytes that must be read (the data inside the aligned range), 0 = any
};

// called once when every read of a batch has finished, from an I/O thread; err is 0 or a negative errno
using llama_expert_io_done = std::function<void(int err)>;

class llama_expert_io {
public:
    virtual ~llama_expert_io() = default;

    virtual void submit(std::vector<llama_expert_io_read> reads, llama_expert_io_done done) = 0;

    virtual const char * name() const = 0;

    // backend: which implementation to use; n_threads: pread worker threads; queue_depth: max reads in flight
    // returns nullptr if the requested backend is not available
    static std::unique_ptr<llama_expert_io> create(llama_expert_io_backend backend, int n_threads, unsigned queue_depth);

    // true if this build includes the io_uring backend
    static bool has_uring();
};

// round [offset, offset + nbytes) out to LLAMA_EXPERT_IO_ALIGN; returns the aligned start and length
static inline void llama_expert_io_align_range(uint64_t offset, uint64_t nbytes, uint64_t & a_offset, uint64_t & a_nbytes) {
    const uint64_t A = LLAMA_EXPERT_IO_ALIGN;
    a_offset = offset & ~(A - 1);
    a_nbytes = ((offset + nbytes + A - 1) & ~(A - 1)) - a_offset;
}

static inline uint64_t llama_expert_io_align_up(uint64_t n) {
    return (n + LLAMA_EXPERT_IO_ALIGN - 1) & ~(uint64_t) (LLAMA_EXPERT_IO_ALIGN - 1);
}

// open a file for reading, with O_DIRECT when possible; returns -1 on failure
int  llama_expert_io_open(const std::string & path, bool direct, bool * is_direct = nullptr);
void llama_expert_io_close(int fd);
