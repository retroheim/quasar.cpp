// unit tests of the expert prefetch bookkeeping (llama-expert-prefetch.h)

#include "llama-expert-prefetch.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

static void test_resolve() {
    llama_expert_prefetch_tracker tr;
    tr.init({ 16, 16 }, 0.5f);

    // a layer without a prediction: nothing to cancel, no statistics
    const int32_t sel0[2] = { 3, 4 };
    CHECK(tr.resolve(0, sel0, 2).empty());
    CHECK(tr.stats().predicted == 0);
    CHECK(tr.stats().selected  == 0);

    // two predictions for layer 1 merge; the selection confirms one expert of each
    const int32_t p1[3] = { 1, 2, 3 };
    const int32_t p2[2] = { 3, 9 };
    tr.record(1, p1, 3);
    tr.record(1, p2, 2);
    const int32_t sel1[3] = { 2, 9, 9 }; // duplicates count once
    const std::vector<int32_t> cancel = tr.resolve(1, sel1, 3);
    CHECK(cancel.size() == 2);
    CHECK(cancel.size() == 2 && cancel[0] == 1 && cancel[1] == 3);
    CHECK(tr.stats().predicted == 4);
    CHECK(tr.stats().useful    == 2);
    CHECK(tr.stats().selected  == 2);
    CHECK(tr.stats().precision() == 0.5);
    CHECK(tr.stats().recall()    == 1.0);

    // predicted() answers for the step resolved last, the next resolve without a prediction clears it
    CHECK(tr.predicted(1, 2));
    CHECK(tr.predicted(1, 1));
    CHECK(!tr.predicted(1, 5));
    CHECK(tr.resolve(1, sel1, 3).empty());
    CHECK(!tr.predicted(1, 2));

    // out of range layers and experts are ignored
    const int32_t bad[2] = { -1, 99 };
    tr.record(7, bad, 2);
    tr.record(0, bad, 2);
    CHECK(tr.resolve(0, sel0, 2).empty());
}

static void test_demand() {
    llama_expert_prefetch_tracker tr;
    tr.init({ 8 }, 0.5f);
    tr.demand(false, false, 100.0); // not predicted: not counted
    tr.demand(true,  true,  0.0);
    tr.demand(true,  false, 40.0);
    tr.demand(true,  false, 60.0);
    CHECK(tr.stats().timely == 1);
    CHECK(tr.stats().late   == 2);
    CHECK(tr.stats().late_wait_us == 100.0);
}

static void test_temporal() {
    llama_expert_prefetch_tracker tr;
    tr.init({ 8 }, 0.5f);
    const int32_t a[2] = { 1, 2 };
    const int32_t b[1] = { 2 };
    tr.observe(0, a, 2);
    tr.observe(0, b, 1);
    // ema: e1 = 0.5*0.5 = 0.25, e2 = 0.5*0.5 + 0.5 = 0.75
    CHECK(tr.temporal(0, 2) == 0.75f);
    CHECK(tr.temporal(0, 1) == 0.25f);
    const std::vector<int32_t> top = tr.temporal_top(0, 4, 0.1f);
    CHECK(top.size() == 2 && top[0] == 2 && top[1] == 1);
    CHECK(tr.temporal_top(0, 1, 0.1f).size() == 1);
    CHECK(tr.temporal_top(0, 4, 0.5f).size() == 1);
}

static void test_params() {
    CHECK(llama_expert_prefetch_mode_from_name("router+temporal") == LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL);
    CHECK(llama_expert_prefetch_mode_from_name("off") == LLAMA_EXPERT_PREFETCH_OFF);
    CHECK(llama_expert_prefetch_mode_from_name("bogus") == -1);

    llama_expert_prefetch_params p;
    p.mode = LLAMA_EXPERT_PREFETCH_TEMPORAL;
    CHECK(p.temporal() && !p.router());
    p.mode = LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL;
    CHECK(p.temporal() && p.router());
}

int main() {
    test_resolve();
    test_demand();
    test_temporal();
    test_params();
    if (n_failed == 0) {
        printf("test-expert-prefetch: OK\n");
        return 0;
    }
    printf("test-expert-prefetch: %d check(s) failed\n", n_failed);
    return 1;
}
