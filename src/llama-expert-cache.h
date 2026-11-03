#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Storage tiers of the expert residency manager. Neither class is thread-safe: the manager serializes access.
//
//   T1 llama_expert_ram_cache  - experts in host memory, byte budget, SLRU eviction, pinned entries are never evicted
//   T2 llama_expert_blob_cache - experts evicted from T1, written once to a file in a fast-SSD directory (e.g. Optane)
//
// The source of truth (T3) is the model GGUF itself, read through llama_expert_io.

using llama_expert_key = uint64_t;

static inline llama_expert_key llama_expert_make_key(int32_t il, int32_t expert) {
    return ((uint64_t) (uint32_t) il << 32) | (uint32_t) expert;
}
static inline int32_t llama_expert_key_il    (llama_expert_key k) { return (int32_t) (k >> 32); }
static inline int32_t llama_expert_key_expert(llama_expert_key k) { return (int32_t) (k & 0xffffffffu); }

enum llama_expert_tier {
    LLAMA_EXPERT_TIER_NONE = 0,
    LLAMA_EXPERT_TIER_RAM  = 1, // T1
    LLAMA_EXPERT_TIER_BLOB = 2, // T2
    LLAMA_EXPERT_TIER_GGUF = 3, // T3
};

// where the parts of one expert sit in a buffer: part k is nbytes[k] bytes at data_off[k]
struct llama_expert_layout {
    std::vector<uint64_t> data_off;
    std::vector<uint64_t> nbytes;
    uint64_t              total = 0; // buffer size

    // compact layout: every part starts at an aligned offset (the T2 blob format)
    static llama_expert_layout compact(const std::vector<uint64_t> & part_nbytes);
};

// host memory for T1; every allocation must be LLAMA_EXPERT_IO_ALIGN-aligned
// later phases plug in portable pinned memory here so one T1 serves every GPU
struct llama_expert_host_allocator {
    virtual ~llama_expert_host_allocator() = default;

    virtual void *       alloc(size_t nbytes)            = 0; // nullptr on failure
    virtual void         free (void * ptr, size_t nbytes) = 0;
    virtual const char * name () const                    = 0;

    // can kernels of device dev read this memory through its host addresses (pointer table entries)?
    // one T1 arena serves every device that answers true; a backend that needs an import step (e.g. Vulkan host-visible
    // memory) would override this and translate addresses in its own allocator
    virtual bool device_accessible(ggml_backend_dev_t dev) const { (void) dev; return false; }
};

std::shared_ptr<llama_expert_host_allocator> llama_expert_default_allocator();

//
// T1
//

class llama_expert_ram_cache {
public:
    enum state_t {
        LOADING,
        READY,
        FAILED,
    };

    struct entry {
        llama_expert_key    key      = 0;
        uint8_t *           mem      = nullptr;
        uint64_t            mem_size = 0;
        llama_expert_layout layout;
        state_t             state    = LOADING;
        int32_t             refs     = 0;
        llama_expert_tier   source   = LLAMA_EXPERT_TIER_NONE;
        bool                prot     = false; // in the protected segment
        bool                prefetched = false; // loaded by a prefetch and not demanded since
        bool                pf_loading = false; // a prefetch load in flight
        bool                mapped     = false; // mem points into the model's mmap (not owned, nothing to free)
        float               score      = 0.0f;  // router weight mass of its selections, decayed per tick
        uint64_t            score_tick = 0;
        std::list<llama_expert_key>::iterator it;
    };

    using evict_cb = std::function<void(const entry &)>;

    llama_expert_ram_cache(uint64_t budget, std::shared_ptr<llama_expert_host_allocator> allocator);
    ~llama_expert_ram_cache();

    entry * find(llama_expert_key key);

    // add an entry with memory for layout.total bytes, in state LOADING, at the probation end
    // makes room by evicting unpinned READY entries (probation first, then protected), calling on_evict for each
    // before its memory is freed; returns nullptr if the entry cannot fit
    // mapped_mem: instead of allocating, the entry references these bytes (the mmap'd model file): the expert stays
    // in the page cache instead of being copied, layout.total is what it counts against the budget
    entry * insert(llama_expert_key key, const llama_expert_layout & layout, const evict_cb & on_evict, uint8_t * mapped_mem = nullptr);

    // a hit: move to the most recently used end of the protected segment, keeping that segment within half the budget
    void touch(entry * e);

    // hybrid recency + router-score eviction: victims are taken from the least recently used end of each segment, but
    // within a window of `window` eligible entries the one with the lowest decayed score goes first (window 1 = SLRU)
    void  add_score(entry * e, float w);
    float score    (const entry & e) const;
    void  tick     () { tick_++; }
    void  set_score_policy(int window, float decay) { window_ = window < 1 ? 1 : window; decay_ = decay; }

    void erase(entry * e);

    // referenced (mapped) entries point into a file mapping: evicting one may drop its pages (MADV_DONTNEED); never for
    // weights read into RAM, where that would zero them
    void set_mapped_file_backed(bool v) { mapped_file_backed_ = v; }
    bool mapped_file_backed() const     { return mapped_file_backed_; }

    uint64_t budget() const { return budget_; }
    uint64_t used()   const { return used_;   }
    size_t   size()   const { return map_.size(); }


private:
    void unlink(entry & e);
    void release(entry & e); // free (or, mapped, drop) the memory of an entry
    void push_back(entry & e, bool prot);

    uint64_t budget_;
    uint64_t used_ = 0;
    uint64_t seg_bytes_[2] = { 0, 0 }; // probation, protected

    bool     mapped_file_backed_ = false;
    uint64_t tick_   = 0;
    int      window_ = 1;
    float    decay_  = 0.9f;

    std::shared_ptr<llama_expert_host_allocator> alloc_;
    std::unordered_map<llama_expert_key, entry>  map_;
    std::list<llama_expert_key>                  lru_[2]; // front = least recently used
};

//
// T2
//

class llama_expert_blob_cache {
public:
    struct blob {
        uint64_t            offset  = 0;
        llama_expert_layout layout;
        int32_t             readers = 0; // reads in flight, the blob cannot be evicted while > 0
        std::list<llama_expert_key>::iterator it;
    };

    // create an unlinked cache file in dir; returns nullptr if the directory cannot be used
    static std::unique_ptr<llama_expert_blob_cache> open(const std::string & dir, uint64_t capacity, bool direct);
    ~llama_expert_blob_cache();

    int  fd()        const { return fd_; }
    bool is_direct() const { return direct_; }

    // look up a blob; touch moves it to the most recently used end
    blob * find(llama_expert_key key, bool touch);

    // reserve nbytes of file space, evicting least recently used blobs that have no readers
    // returns false if the space cannot be found
    bool reserve(uint64_t nbytes, uint64_t & offset, uint64_t & n_evicted);

    // index a written blob; the space must come from reserve()
    void commit(llama_expert_key key, uint64_t offset, const llama_expert_layout & layout);

    // give back reserved space that was not committed
    void release(uint64_t offset, uint64_t nbytes);

    uint64_t capacity() const { return capacity_; }
    uint64_t used()     const { return used_; }
    size_t   size()     const { return map_.size(); }

private:
    llama_expert_blob_cache() = default;

    bool alloc_extent(uint64_t nbytes, uint64_t & offset);
    void free_extent (uint64_t offset, uint64_t nbytes);

    int      fd_       = -1;
    bool     direct_   = false;
    uint64_t capacity_ = 0;
    uint64_t used_     = 0;

    std::map<uint64_t, uint64_t>               free_; // offset -> length, coalesced
    std::unordered_map<llama_expert_key, blob> map_;
    std::list<llama_expert_key>                lru_;  // front = least recently used
};

// write all of buf (aligned) at offset; returns 0 or -errno
int llama_expert_pwrite_full(int fd, const void * buf, uint64_t nbytes, uint64_t offset);
