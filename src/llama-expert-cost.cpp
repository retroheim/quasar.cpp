#include "llama-expert-cost.h"

#include "llama-impl.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

const char * llama_expert_route_name(llama_expert_route r) {
    switch (r) {
        case LLAMA_EXPERT_ROUTE_ZERO_COPY: return "zero-copy";
        case LLAMA_EXPERT_ROUTE_UPLOAD:    return "upload";
        case LLAMA_EXPERT_ROUTE_CPU:       return "cpu";
    }
    return "?";
}

const llama_expert_cost_device * llama_expert_cost_constants::device(const std::string & name) const {
    for (const auto & d : devices) {
        if (d.name == name) {
            return &d;
        }
    }
    return nullptr;
}

const llama_expert_cost_type * llama_expert_cost_constants::type(ggml_type t) const {
    for (const auto & ty : types) {
        if (ty.type == t) {
            return &ty;
        }
    }
    return nullptr;
}

//
// model
//

double llama_expert_cost_model::cost_zero_copy(const std::string & dev, uint64_t nbytes, uint32_t n_tokens) const {
    static const llama_expert_cost_device def;
    const llama_expert_cost_device * d = c_.device(dev);
    if (d == nullptr) {
        d = &def;
    }
    // the matmul streams the weights once per tile column of tokens
    const uint32_t passes = std::max<uint32_t>(1, (n_tokens + d->mmq_cols - 1) / d->mmq_cols);
    return passes * (double) nbytes / (d->zero_copy_gbps * 1e9);
}

double llama_expert_cost_model::cost_cpu(ggml_type t, uint64_t nbytes, uint32_t n_tokens, uint32_t n_used) const {
    static const llama_expert_cost_type def;
    const llama_expert_cost_type * ty = c_.type(t);
    if (ty == nullptr) {
        ty = &def;
    }
    const double stream  = (double) nbytes / (ty->cpu_gbps * 1e9);
    const double compute = (double) nbytes * std::max<uint32_t>(1, n_tokens) * ty->cpu_s_per_btk;
    return std::max(stream, compute) + c_.cpu_layer_overhead_s / std::max<uint32_t>(1, n_used);
}

double llama_expert_cost_model::cost_upload(const std::string & dev, uint64_t nbytes, double expected_uses) const {
    static const llama_expert_cost_device def;
    const llama_expert_cost_device * d = c_.device(dev);
    if (d == nullptr) {
        d = &def;
    }
    return (double) nbytes / (d->link_gbps * 1e9) / std::max(1.0, expected_uses);
}

llama_expert_route llama_expert_cost_model::decide(const std::string & dev, ggml_type t, uint64_t nbytes, uint32_t n_tokens,
        uint32_t n_used, double expected_uses, bool can_upload) const {
    n_tokens = std::max<uint32_t>(1, n_tokens);

    const double zc  = cost_zero_copy(dev, nbytes, n_tokens);
    const double cpu = cost_cpu(t, nbytes, n_tokens, n_used);

    llama_expert_route best = zc <= cpu ? LLAMA_EXPERT_ROUTE_ZERO_COPY : LLAMA_EXPERT_ROUTE_CPU;
    double best_cost = std::min(zc, cpu);

    if (can_upload) {
        // after the upload the expert is computed from VRAM, which is negligible next to PCIe and the CPU
        const double up = cost_upload(dev, nbytes, expected_uses);
        if (up < best_cost) {
            best = LLAMA_EXPERT_ROUTE_UPLOAD;
        }
    }
    return best;
}

llama_expert_route llama_expert_cost_model::decide_in_batch(const std::string & dev, ggml_type t, uint64_t nbytes,
        uint32_t n_tokens, uint32_t n_used) const {
    // one blocking copy per expert part, a few microseconds each on top of the transfer
    constexpr double copy_overhead_s = 10e-6;
    const double up  = cost_upload(dev, nbytes, 1.0) + copy_overhead_s;
    const double cpu = cost_cpu(t, nbytes, n_tokens, n_used);
    return up < cpu ? LLAMA_EXPERT_ROUTE_UPLOAD : LLAMA_EXPERT_ROUTE_CPU;
}

//
// cache file
//

namespace {

std::string sanitize(const std::string & s) {
    std::string r = s;
    for (char & c : r) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '|') {
            c = '_';
        }
    }
    return r;
}

std::string default_cache_path() {
    std::string base;
    if (const char * xdg = getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char * home = getenv("HOME"); home && *home) {
        base = std::string(home) + "/.cache";
    } else {
        return "";
    }
    return base + "/llama.cpp/expert-cost.txt";
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

std::string llama_expert_cost_key(const llama_expert_cost_bench_params & params) {
    std::ostringstream os;
    os << "v1";
    for (ggml_backend_dev_t dev : params.devices) {
        os << "|dev:" << sanitize(ggml_backend_dev_name(dev)) << ":" << sanitize(ggml_backend_dev_description(dev));
    }
    std::vector<int> types;
    for (ggml_type t : params.types) {
        types.push_back((int) t);
    }
    std::sort(types.begin(), types.end());
    types.erase(std::unique(types.begin(), types.end()), types.end());
    for (int t : types) {
        os << "|type:" << ggml_type_name((ggml_type) t);
    }
    os << "|ne0:" << params.ne0 << "|threads:" << params.n_threads;
    os << "|t2:" << (params.blob_dir.empty() ? "-" : sanitize(params.blob_dir));
    os << "|t3:" << (params.gguf_path.empty() ? "-" : "gguf");
    return os.str();
}

bool llama_expert_cost_cache_load(const std::string & path, const std::string & key, llama_expert_cost_constants & out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos || line.compare(0, tab, key) != 0 || tab != key.size()) {
            continue;
        }
        llama_expert_cost_constants c;
        std::istringstream is(line.substr(tab + 1));
        std::string tag;
        while (is >> tag) {
            if (tag == "d") {
                llama_expert_cost_device d;
                is >> d.name >> d.link_gbps >> d.zero_copy_gbps >> d.mmq_cols;
                c.devices.push_back(d);
            } else if (tag == "t") {
                llama_expert_cost_type ty;
                int t = 0;
                is >> t >> ty.cpu_gbps >> ty.cpu_s_per_btk;
                ty.type = (ggml_type) t;
                c.types.push_back(ty);
            } else if (tag == "t2") {
                is >> c.t2_gbps;
            } else if (tag == "t3") {
                is >> c.t3_gbps;
            } else if (tag == "ovh") {
                is >> c.cpu_layer_overhead_s;
            } else {
                return false;
            }
            if (!is) {
                return false;
            }
        }
        c.measured = true;
        out = std::move(c);
        return true;
    }
    return false;
}

bool llama_expert_cost_cache_store(const std::string & path, const std::string & key, const llama_expert_cost_constants & c) {
    // keep the entries of other keys
    std::vector<std::string> lines;
    {
        std::ifstream f(path);
        std::string line;
        while (f && std::getline(f, line)) {
            const size_t tab = line.find('\t');
            if (tab != std::string::npos && line.compare(0, tab, key) == 0 && tab == key.size()) {
                continue;
            }
            if (!line.empty()) {
                lines.push_back(line);
            }
        }
    }

    std::ostringstream os;
    os.precision(9);
    os << key << '\t';
    for (const auto & d : c.devices) {
        os << "d " << sanitize(d.name) << ' ' << d.link_gbps << ' ' << d.zero_copy_gbps << ' ' << d.mmq_cols << ' ';
    }
    for (const auto & ty : c.types) {
        os << "t " << (int) ty.type << ' ' << ty.cpu_gbps << ' ' << ty.cpu_s_per_btk << ' ';
    }
    os << "t2 " << c.t2_gbps << " t3 " << c.t3_gbps << " ovh " << c.cpu_layer_overhead_s;
    lines.push_back(os.str());

#if defined(__linux__)
    // create the directory of the cache file
    for (size_t pos = path.find('/', 1); pos != std::string::npos; pos = path.find('/', pos + 1)) {
        mkdir(path.substr(0, pos).c_str(), 0755);
    }
#endif
    std::ofstream f(path, std::ios::trunc);
    if (!f) {
        return false;
    }
    for (const auto & l : lines) {
        f << l << '\n';
    }
    return (bool) f;
}

//
// microbenchmark
//

namespace {

// host -> device copy rate from pinned memory
bool bench_link(ggml_backend_dev_t dev, llama_expert_cost_device & out) {
    constexpr size_t N = 64u << 20;

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        return false;
    }
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, N));
    if (!host) {
        return false;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, N);
    ggml_backend_buffer_ptr dbuf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!dbuf) {
        return false;
    }
    const void * src = ggml_backend_buffer_get_base(host.get());

    double best = std::numeric_limits<double>::max();
    for (int i = 0; i < 4; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(t, src, 0, N);
        const double s = seconds_since(t0);
        if (i > 0) { // the first copy warms up the driver
            best = std::min(best, s);
        }
    }
    out.link_gbps = N / best / 1e9;
    // kernels reading pinned memory over PCIe reach a little less than a bulk copy
    out.zero_copy_gbps = out.link_gbps * 0.85;
    return true;
}

// CPU matmul rate for one expert-sized matrix of type t, for 1 and for 16 tokens
bool bench_cpu(ggml_type type, int64_t ne0, int n_threads, llama_expert_cost_type & out) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    if (!cpu) {
        return false;
    }
    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev)) {
        auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_n_threads) {
            set_n_threads(cpu.get(), n_threads);
        }
    }

    const int64_t blck = ggml_blck_size(type);
    ne0 = std::max<int64_t>(blck, ne0 / 256 * 256);
    if (ne0 % blck != 0) {
        return false;
    }
    const int64_t rows = 1024;

    ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * a   = ggml_new_tensor_2d(ctx.get(), type, ne0, rows);
    ggml_tensor * b1  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, 1);
    ggml_tensor * b16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, 16);
    ggml_tensor * c1  = ggml_mul_mat(ctx.get(), a, b1);
    ggml_tensor * c16 = ggml_mul_mat(ctx.get(), a, b16);

    ggml_cgraph * g1  = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_cgraph * g16 = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(g1,  c1);
    ggml_build_forward_expand(g16, c16);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
    if (!buf) {
        return false;
    }
    // small finite values everywhere (also for the f16 scales of quantized blocks)
    ggml_backend_buffer_clear(buf.get(), 0x11);

    auto run = [&](ggml_cgraph * g) {
        double best = std::numeric_limits<double>::max();
        for (int i = 0; i < 4; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(cpu.get(), g) != GGML_STATUS_SUCCESS) {
                return -1.0;
            }
            if (i > 0) {
                best = std::min(best, seconds_since(t0));
            }
        }
        return best;
    };
    const double t1  = run(g1);
    const double t16 = run(g16);
    if (t1 <= 0.0 || t16 <= 0.0) {
        return false;
    }
    const double nbytes = (double) ggml_nbytes(a);
    out.type          = type;
    out.cpu_gbps      = nbytes / t1 / 1e9;
    out.cpu_s_per_btk = std::max(0.0, t16 / (16.0 * nbytes));
    return true;
}

#if defined(__linux__)
double bench_read_fd(int fd, off_t off, size_t n) {
    void * mem = nullptr;
    if (posix_memalign(&mem, 4096, n) != 0) {
        return 0.0;
    }
    double best = 0.0;
    for (int i = 0; i < 2; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t done = 0;
        while (done < n) {
            const ssize_t r = pread(fd, (char *) mem + done, n - done, off + done);
            if (r <= 0) {
                break;
            }
            done += r;
        }
        if (done == n) {
            best = std::max(best, n / seconds_since(t0) / 1e9);
        }
        off += n; // a fresh range: no device-side read cache either
    }
    free(mem);
    return best;
}
#endif

bool bench_t3(const std::string & path, double & gbps) {
#if defined(__linux__)
    constexpr size_t N = 32u << 20;
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        return false;
    }
    struct stat st = {};
    if (fstat(fd, &st) != 0 || (size_t) st.st_size < 4*N) {
        close(fd);
        return false;
    }
    const off_t off = (off_t) (st.st_size / 2) & ~(off_t) 4095;
    const double r = bench_read_fd(fd, off, N);
    close(fd);
    if (r > 0.0) {
        gbps = r;
        return true;
    }
#else
    (void) path; (void) gbps;
#endif
    return false;
}

bool bench_t2(const std::string & dir, double & gbps) {
#if defined(__linux__)
    constexpr size_t N = 32u << 20;
    std::string tmpl = dir + "/.llama-expert-cost-XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    const int fd0 = mkstemp(name.data());
    if (fd0 < 0) {
        return false;
    }
    void * mem = nullptr;
    bool ok = posix_memalign(&mem, 4096, N) == 0;
    if (ok) {
        memset(mem, 0x5a, N);
        for (int i = 0; i < 2 && ok; ++i) {
            ok = pwrite(fd0, mem, N, (off_t) i*N) == (ssize_t) N;
        }
        ok = ok && fsync(fd0) == 0;
        free(mem);
    }
    close(fd0);
    double r = 0.0;
    if (ok) {
        const int fd = open(name.data(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            r = bench_read_fd(fd, 0, N);
            close(fd);
        }
    }
    unlink(name.data());
    if (r > 0.0) {
        gbps = r;
        return true;
    }
#else
    (void) dir; (void) gbps;
#endif
    return false;
}

} // namespace

llama_expert_cost_constants llama_expert_cost_measure(const llama_expert_cost_bench_params & params, const std::string & cache_path) {
    llama_expert_cost_constants c;
    for (ggml_backend_dev_t dev : params.devices) {
        llama_expert_cost_device d;
        d.name = ggml_backend_dev_name(dev);
        c.devices.push_back(d);
    }
    for (ggml_type t : params.types) {
        if (c.type(t) == nullptr) {
            llama_expert_cost_type ty;
            ty.type = t;
            c.types.push_back(ty);
        }
    }

    const char * skip = getenv("LLAMA_EXPERT_COST_SKIP");
    if (skip && atoi(skip) != 0) {
        LLAMA_LOG_INFO("%s: LLAMA_EXPERT_COST_SKIP set, using default cost constants\n", __func__);
        return c;
    }

    const std::string path = cache_path.empty() ? default_cache_path() : cache_path;
    const std::string key  = llama_expert_cost_key(params);
    const char * refresh = getenv("LLAMA_EXPERT_COST_REFRESH");
    if (!path.empty() && !(refresh && atoi(refresh) != 0)) {
        llama_expert_cost_constants cached;
        if (llama_expert_cost_cache_load(path, key, cached)) {
            LLAMA_LOG_INFO("%s: cost constants from %s\n", __func__, path.c_str());
            return cached;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < params.devices.size(); ++i) {
        if (!bench_link(params.devices[i], c.devices[i])) {
            LLAMA_LOG_WARN("%s: %s: could not measure the host link, using defaults\n", __func__, c.devices[i].name.c_str());
        }
    }
    for (auto & ty : c.types) {
        if (!bench_cpu(ty.type, params.ne0, params.n_threads, ty)) {
            LLAMA_LOG_WARN("%s: %s: could not measure the CPU rate, using defaults\n", __func__, ggml_type_name(ty.type));
        }
    }
    if (!params.gguf_path.empty()) {
        bench_t3(params.gguf_path, c.t3_gbps);
    }
    if (!params.blob_dir.empty()) {
        bench_t2(params.blob_dir, c.t2_gbps);
    }
    c.measured = true;

    for (const auto & d : c.devices) {
        LLAMA_LOG_INFO("%s: %s: host link %.1f GB/s, zero-copy %.1f GB/s\n", __func__, d.name.c_str(), d.link_gbps, d.zero_copy_gbps);
    }
    for (const auto & ty : c.types) {
        LLAMA_LOG_INFO("%s: CPU %s: %.1f GB/s at 1 token, %.3g s/(byte*token)\n", __func__, ggml_type_name(ty.type),
                ty.cpu_gbps, ty.cpu_s_per_btk);
    }
    LLAMA_LOG_INFO("%s: T2 %.2f GB/s, T3 %.2f GB/s (measured in %.2f s)\n", __func__, c.t2_gbps, c.t3_gbps, seconds_since(t0));

    if (!path.empty() && !llama_expert_cost_cache_store(path, key, c)) {
        LLAMA_LOG_WARN("%s: could not write %s\n", __func__, path.c_str());
    }
    return c;
}
