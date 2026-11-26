#include "llama-expert-io.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#   include <io.h>
#   include <fcntl.h>
#else
#   include <fcntl.h>
#   include <unistd.h>
#endif

#if defined(LLAMA_USE_IO_URING)
#   include <liburing.h>
#endif

int llama_expert_io_open(const std::string & path, bool direct, bool * is_direct) {
    if (is_direct) {
        *is_direct = false;
    }
#if defined(_WIN32)
    GGML_UNUSED(direct);
    return _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
#   if defined(O_DIRECT)
    if (direct) {
        const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            if (is_direct) {
                *is_direct = true;
            }
            return fd;
        }
        // some filesystems (tmpfs, some FUSE) refuse O_DIRECT: fall back to buffered reads
    }
#   else
    GGML_UNUSED(direct);
#   endif
    return open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
}

void llama_expert_io_close(int fd) {
    if (fd >= 0) {
#if defined(_WIN32)
        _close(fd);
#else
        close(fd);
#endif
    }
}

namespace {

// all reads of one submit() call
struct io_batch {
    std::atomic<int>     n_left { 0 };
    std::atomic<int>     err    { 0 };
    llama_expert_io_done done;

    void finish_one(int e) {
        if (e != 0) {
            int expected = 0;
            err.compare_exchange_strong(expected, e);
        }
        if (n_left.fetch_sub(1) == 1) {
            done(err.load());
            delete this;
        }
    }
};

struct io_op {
    llama_expert_io_read rd;
    io_batch *           batch;
};

// read into dst until nbytes or end of file; returns 0 or -errno
static int io_pread_full(const llama_expert_io_read & rd) {
#if defined(_WIN32)
    GGML_UNUSED(rd);
    return -ENOSYS;
#else
    size_t done = 0;
    while (done < rd.nbytes) {
        const ssize_t n = pread(rd.fd, (char *) rd.dst + done, rd.nbytes - done, (off_t) (rd.offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (n == 0) {
            break; // end of file
        }
        done += (size_t) n;
    }
    // the end of the file came before the data the caller needs: a truncated file, not the aligned tail
    return done < rd.nbytes_min ? -EIO : 0;
#endif
}

//
// pread on a small thread pool
//

class io_pread final : public llama_expert_io {
public:
    explicit io_pread(int n_threads) {
        n_threads = std::max(1, n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { run(); });
        }
    }

    ~io_pread() override {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : workers) {
            t.join();
        }
    }

    void submit(std::vector<llama_expert_io_read> reads, llama_expert_io_done done) override {
        if (reads.empty()) {
            done(0);
            return;
        }
        auto * batch = new io_batch;
        batch->n_left = (int) reads.size();
        batch->done   = std::move(done);
        {
            std::lock_guard<std::mutex> lock(mtx);
            for (auto & rd : reads) {
                queue.push_back({ rd, batch });
            }
        }
        cv.notify_all();
    }

    const char * name() const override { return "pread"; }

private:
    void run() {
        for (;;) {
            io_op op;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [this] { return stop || !queue.empty(); });
                if (queue.empty()) {
                    return;
                }
                op = queue.front();
                queue.pop_front();
            }
            op.batch->finish_one(io_pread_full(op.rd));
        }
    }

    std::mutex               mtx;
    std::condition_variable  cv;
    std::deque<io_op>        queue;
    std::vector<std::thread> workers;
    bool                     stop = false;
};

#if defined(LLAMA_USE_IO_URING)

//
// io_uring: submissions from any thread under a mutex, completions reaped by one thread
//

class io_uring_backend final : public llama_expert_io {
public:
    static std::unique_ptr<io_uring_backend> create(unsigned depth) {
        std::unique_ptr<io_uring_backend> io(new io_uring_backend());
        io->depth = std::max(1u, depth);
        const int ret = io_uring_queue_init(io->depth, &io->ring, 0);
        if (ret < 0) {
            LLAMA_LOG_WARN("%s: io_uring_queue_init failed: %s\n", __func__, strerror(-ret));
            return nullptr;
        }
        io->ring_ok = true;
        io->reaper  = std::thread([p = io.get()] { p->reap(); });
        return io;
    }

    ~io_uring_backend() override {
        if (!ring_ok) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopping = true;
            // a nop with no op attached wakes the reaper up
            io_uring_sqe * sqe = io_uring_get_sqe(&ring);
            while (sqe == nullptr) {
                io_uring_submit(&ring);
                sqe = io_uring_get_sqe(&ring);
            }
            io_uring_prep_nop(sqe);
            io_uring_sqe_set_data(sqe, nullptr);
            io_uring_submit(&ring);
        }
        reaper.join();
        io_uring_queue_exit(&ring);
    }

    void submit(std::vector<llama_expert_io_read> reads, llama_expert_io_done done) override {
        if (reads.empty()) {
            done(0);
            return;
        }
        auto * batch = new io_batch;
        batch->n_left = (int) reads.size();
        batch->done   = std::move(done);

        std::lock_guard<std::mutex> lock(mtx);
        for (auto & rd : reads) {
            pending.push_back(new io_op { rd, batch });
        }
        pump();
    }

    const char * name() const override { return "io_uring"; }

private:
    io_uring_backend() = default;

    // move pending reads into the submission queue, up to depth in flight; mtx must be held
    void pump() {
        bool any = false;
        while (n_inflight < depth && !pending.empty()) {
            io_uring_sqe * sqe = io_uring_get_sqe(&ring);
            if (sqe == nullptr) {
                break;
            }
            io_op * op = pending.front();
            pending.pop_front();
            io_uring_prep_read(sqe, op->rd.fd, op->rd.dst, (unsigned) op->rd.nbytes, op->rd.offset);
            io_uring_sqe_set_data(sqe, op);
            n_inflight++;
            any = true;
        }
        if (any) {
            io_uring_submit(&ring);
        }
    }

    void reap() {
        for (;;) {
            io_uring_cqe * cqe = nullptr;
            const int ret = io_uring_wait_cqe(&ring, &cqe);
            if (ret == -EINTR) {
                continue;
            }
            if (ret < 0) {
                LLAMA_LOG_ERROR("%s: io_uring_wait_cqe failed: %s\n", __func__, strerror(-ret));
                return;
            }
            auto *    op  = (io_op *) io_uring_cqe_get_data(cqe);
            const int res = cqe->res;
            io_uring_cqe_seen(&ring, cqe);

            if (op == nullptr) {
                std::lock_guard<std::mutex> lock(mtx);
                if (stopping && n_inflight == 0 && pending.empty()) {
                    return;
                }
                continue;
            }

            io_batch * finished = nullptr;
            int        err      = 0;
            {
                std::lock_guard<std::mutex> lock(mtx);
                n_inflight--;
                if (res == -EAGAIN || res == -EINTR) {
                    pending.push_front(op); // retry
                    op = nullptr;
                } else if (res < 0) {
                    err = res;
                } else if (res > 0 && (size_t) res < op->rd.nbytes) {
                    // short read: continue with the rest, a later 0-byte read means end of file
                    op->rd.offset     += (uint64_t) res;
                    op->rd.dst         = (char *) op->rd.dst + res;
                    op->rd.nbytes     -= (size_t) res;
                    op->rd.nbytes_min -= std::min(op->rd.nbytes_min, (size_t) res);
                    pending.push_front(op);
                    op = nullptr;
                } else if (res == 0 && op->rd.nbytes_min > 0) {
                    err = -EIO; // end of file before the data the caller needs
                }
                if (op != nullptr) {
                    finished = op->batch;
                }
                pump();
            }
            if (op != nullptr) {
                delete op;
                finished->finish_one(err);
            }

            std::lock_guard<std::mutex> lock(mtx);
            if (stopping && n_inflight == 0 && pending.empty()) {
                return; // the wake-up nop, if still queued, is dropped by io_uring_queue_exit
            }
        }
    }

    io_uring                   ring {};
    bool                       ring_ok    = false;
    unsigned                   depth      = 64;
    unsigned                   n_inflight = 0;
    bool                       stopping   = false;
    std::mutex                 mtx;
    std::deque<io_op *>        pending;
    std::thread                reaper;
};

#endif // LLAMA_USE_IO_URING

} // namespace

bool llama_expert_io::has_uring() {
#if defined(LLAMA_USE_IO_URING)
    return true;
#else
    return false;
#endif
}

std::unique_ptr<llama_expert_io> llama_expert_io::create(llama_expert_io_backend backend, int n_threads, unsigned queue_depth) {
#if defined(LLAMA_USE_IO_URING)
    if (backend == LLAMA_EXPERT_IO_AUTO || backend == LLAMA_EXPERT_IO_URING) {
        auto io = io_uring_backend::create(queue_depth);
        if (io) {
            return io;
        }
        if (backend == LLAMA_EXPERT_IO_URING) {
            return nullptr;
        }
    }
#else
    if (backend == LLAMA_EXPERT_IO_URING) {
        return nullptr;
    }
#endif
    GGML_UNUSED(queue_depth);
    return std::make_unique<io_pread>(n_threads);
}
