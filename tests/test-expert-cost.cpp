// expert residency cost model: route decisions with fixed constants, and the cache file round trip

#include "llama-expert-cost.h"

// llama-expert-cost.cpp is compiled into this test and logs through llama_log_internal, which libllama does not export on Windows
void llama_log_internal(ggml_log_level, const char *, ...);
void llama_log_internal(ggml_log_level, const char *, ...) {}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#define test_setenv(k, v)  _putenv_s(k, v)
#define test_unsetenv(k)   _putenv_s(k, "")
#else
#include <unistd.h>
#define test_setenv(k, v)  setenv(k, v, 1)
#define test_unsetenv(k)   unsetenv(k)
#endif

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

static llama_expert_cost_constants fixed_constants() {
    llama_expert_cost_constants c;

    llama_expert_cost_device x16;
    x16.name           = "CUDA0";
    x16.link_gbps      = 25.0;
    x16.zero_copy_gbps = 20.0;
    x16.mmq_cols       = 64;
    c.devices.push_back(x16);

    llama_expert_cost_device x8 = x16;
    x8.name           = "CUDA2";
    x8.link_gbps      = 12.0;
    x8.zero_copy_gbps = 10.0;
    c.devices.push_back(x8);

    llama_expert_cost_type q4k;
    q4k.type          = GGML_TYPE_Q4_K;
    q4k.cpu_gbps      = 40.0;
    q4k.cpu_s_per_btk = 1e-11;
    c.types.push_back(q4k);

    c.cpu_layer_overhead_s = 50e-6;
    c.t2_gbps = 2.0;
    c.t3_gbps = 5.0;
    return c;
}

static void test_costs() {
    const llama_expert_cost_model m(fixed_constants());
    const uint64_t nb = 24ull << 20; // one DeepSeek-class expert, all parts

    // zero-copy: one pass per 64 tokens
    CHECK(std::fabs(m.cost_zero_copy("CUDA0", nb, 1)  - nb/20e9) < 1e-12);
    CHECK(std::fabs(m.cost_zero_copy("CUDA0", nb, 64) - nb/20e9) < 1e-12);
    CHECK(std::fabs(m.cost_zero_copy("CUDA0", nb, 65) - 2*nb/20e9) < 1e-12);
    // the slower link costs more
    CHECK(m.cost_zero_copy("CUDA2", nb, 1) > m.cost_zero_copy("CUDA0", nb, 1));

    // CPU: memory bound for few tokens, compute bound for many, plus the layer overhead share
    const double cpu1 = m.cost_cpu(GGML_TYPE_Q4_K, nb, 1, 8);
    CHECK(std::fabs(cpu1 - (nb/40e9 + 50e-6/8)) < 1e-12);
    const double cpu256 = m.cost_cpu(GGML_TYPE_Q4_K, nb, 256, 8);
    CHECK(std::fabs(cpu256 - (nb*256*1e-11 + 50e-6/8)) < 1e-12);

    // upload is spread over the expected uses
    CHECK(std::fabs(m.cost_upload("CUDA0", nb, 10.0) - nb/25e9/10.0) < 1e-12);
    CHECK(std::fabs(m.cost_upload("CUDA0", nb, 0.2)  - nb/25e9) < 1e-12);

    // unknown device and type fall back to the defaults instead of failing
    CHECK(m.cost_zero_copy("Vulkan0", nb, 1) > 0.0);
    CHECK(m.cost_cpu(GGML_TYPE_PQ2_0, nb, 1, 8) > 0.0);
}

static void test_decisions() {
    const llama_expert_cost_model m(fixed_constants());
    const uint64_t nb = 24ull << 20;

    // decode, one token: the CPU streams faster than PCIe zero-copy on these constants
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 1, 8, 0.5, false) == LLAMA_EXPERT_ROUTE_CPU);
    // prefill-sized token counts: the CPU is compute bound, the GPU reads the weights once per 64 tokens
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 128, 8, 0.5, false) == LLAMA_EXPERT_ROUTE_ZERO_COPY);
    // a hot expert with a free slot: the upload pays off over its uses
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 1, 8, 20.0, true) == LLAMA_EXPERT_ROUTE_UPLOAD);
    // without a slot the upload is never chosen
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 1, 8, 20.0, false) != LLAMA_EXPERT_ROUTE_UPLOAD);
    // a cold expert: one upload costs more than computing it once on the CPU
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 1, 8, 0.1, true) == LLAMA_EXPERT_ROUTE_CPU);
    // the x8 link makes zero-copy lose at a token count where x16 wins
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 8, 8, 0.5, false) == LLAMA_EXPERT_ROUTE_ZERO_COPY);
    CHECK(m.decide("CUDA2", GGML_TYPE_Q4_K, nb, 8, 8, 0.5, false) == LLAMA_EXPERT_ROUTE_CPU);
    // n_tokens 0 is treated as 1
    CHECK(m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 0, 8, 0.5, false) == m.decide("CUDA0", GGML_TYPE_Q4_K, nb, 1, 8, 0.5, false));

    // prefill: a miss of one token stays on the CPU, a busy one (many tokens) pays for its copy; the slower x8 link
    // needs more tokens to break even
    CHECK(m.decide_in_batch("CUDA0", GGML_TYPE_Q4_K, nb, 1,   8) == LLAMA_EXPERT_ROUTE_CPU);
    CHECK(m.decide_in_batch("CUDA0", GGML_TYPE_Q4_K, nb, 8,   8) == LLAMA_EXPERT_ROUTE_UPLOAD);
    CHECK(m.decide_in_batch("CUDA2", GGML_TYPE_Q4_K, nb, 8,   8) == LLAMA_EXPERT_ROUTE_CPU);
    CHECK(m.decide_in_batch("CUDA2", GGML_TYPE_Q4_K, nb, 32,  8) == LLAMA_EXPERT_ROUTE_UPLOAD);
    CHECK(m.decide_in_batch("CUDA0", GGML_TYPE_Q4_K, nb, 512, 8) == LLAMA_EXPERT_ROUTE_UPLOAD);

    CHECK(std::string(llama_expert_route_name(LLAMA_EXPERT_ROUTE_ZERO_COPY)) == "zero-copy");
    CHECK(std::string(llama_expert_route_name(LLAMA_EXPERT_ROUTE_CPU))       == "cpu");
    CHECK(std::string(llama_expert_route_name(LLAMA_EXPERT_ROUTE_UPLOAD))    == "upload");
}

static void test_cache_file() {
#ifdef _WIN32
    // tmpnam can return a drive-root path an ordinary user cannot write, so build the name under TEMP
    const char * tmp_dir = getenv("TEMP");
    char tmpl[512];
    const int len = snprintf(tmpl, sizeof(tmpl), "%s\\llama-expert-cost-%d.tmp", tmp_dir && *tmp_dir ? tmp_dir : ".", (int) _getpid());
    CHECK(len > 0 && (size_t) len < sizeof(tmpl));
    if (len <= 0 || (size_t) len >= sizeof(tmpl)) {
        return;
    }
    FILE * tmp_file = fopen(tmpl, "wx");
    CHECK(tmp_file != nullptr);
    if (tmp_file == nullptr) {
        return;
    }
    fclose(tmp_file);
#else
    char tmpl[] = "/tmp/llama-expert-cost-XXXXXX";
    const int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    CHECK(close(fd) == 0);
#endif
    const std::string path = tmpl;

    const llama_expert_cost_constants c = fixed_constants();
    CHECK(llama_expert_cost_cache_store(path, "key-a", c));

    llama_expert_cost_constants other = c;
    other.t3_gbps = 7.5;
    CHECK(llama_expert_cost_cache_store(path, "key-b", other));
    // storing a key again replaces its entry and keeps the others
    other.t2_gbps = 3.25;
    CHECK(llama_expert_cost_cache_store(path, "key-b", other));

    llama_expert_cost_constants got;
    CHECK(llama_expert_cost_cache_load(path, "key-a", got));
    CHECK(got.measured);
    CHECK(got.devices.size() == 2 && got.devices[1].name == "CUDA2" && got.devices[1].link_gbps == 12.0 &&
          got.devices[1].zero_copy_gbps == 10.0 && got.devices[1].mmq_cols == 64);
    CHECK(got.types.size() == 1 && got.types[0].type == GGML_TYPE_Q4_K && got.types[0].cpu_gbps == 40.0 &&
          std::fabs(got.types[0].cpu_s_per_btk - 1e-11) < 1e-20);
    CHECK(got.t3_gbps == 5.0 && std::fabs(got.cpu_layer_overhead_s - 50e-6) < 1e-15);

    CHECK(llama_expert_cost_cache_load(path, "key-b", got));
    CHECK(got.t3_gbps == 7.5 && got.t2_gbps == 3.25);

    CHECK(!llama_expert_cost_cache_load(path, "key-c", got));
    CHECK(!llama_expert_cost_cache_load(path, "key", got)); // no prefix matches
    CHECK(!llama_expert_cost_cache_load(path + ".missing", "key-a", got));

    // SKIP returns the defaults for the requested devices and types without measuring or touching the file
    test_setenv("LLAMA_EXPERT_COST_SKIP", "1");
    llama_expert_cost_bench_params bp;
    bp.types = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K };
    const llama_expert_cost_constants d = llama_expert_cost_measure(bp, path);
    CHECK(!d.measured);
    CHECK(d.types.size() == 2);
    test_unsetenv("LLAMA_EXPERT_COST_SKIP");

    remove(path.c_str());
}

int main() {
    test_costs();
    test_decisions();
    test_cache_file();
    if (n_failed) {
        fprintf(stderr, "%d check(s) failed\n", n_failed);
        return 1;
    }
    printf("test-expert-cost: OK\n");
    return 0;
}
