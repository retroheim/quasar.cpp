// asserts must stay active in Release builds
#undef NDEBUG

#include "speculative-adaptive.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>

static void test_reset(void) {
    common_spec_controller ctrl;

    // cold start at the floor max(1, n_min_adaptive)
    ctrl.reset_hysteresis(8, 1);
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_climb == 0);
    assert(ctrl.n_drop == 0);

    // the default adaptive floor of 3 starts the controller at depth 3
    ctrl.reset_hysteresis(8, 3);
    assert(ctrl.n_cur == 3);

    // the ceiling clamps the cold start to n_max
    ctrl.reset_hysteresis(1, 3);
    assert(ctrl.n_cur == 1);
}

static void test_climb(void) {
    common_spec_controller ctrl;
    ctrl.reset_hysteresis(8, 1); // ceiling 8, cold start at the floor 1

    // depth 1 climbs after 2 consecutive full accepts
    ctrl.update(1, 1);
    assert(ctrl.n_cur == 1);
    ctrl.update(1, 1);
    assert(ctrl.n_cur == 2);

    // a miss resets the climb streak
    ctrl.update(2, 1); // near miss
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_climb == 0);

    // depth 2 climbs after 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(2, 2);
        assert(ctrl.n_cur == 2);
    }
    ctrl.update(2, 2);
    assert(ctrl.n_cur == 3);

    // depth 3 is the barrier: 6 consecutive full accepts to reach depth 4
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 3);
        assert(ctrl.n_cur == 3);
    }
    ctrl.update(3, 3);
    assert(ctrl.n_cur == 4);

    // a full accept of a draft truncated below the depth (e.g. clamped by the
    // server context bound) counts as a full accept, not as a miss
    ctrl.update(3, 3); // depth 4, only 3 tokens drafted, all accepted
    assert(ctrl.n_climb == 1);
    assert(ctrl.n_drop == 0);

    // depth 4-5 need 5 consecutive full accepts
    for (int i = 0; i < 4; ++i) {
        ctrl.update(4, 4);
    }
    assert(ctrl.n_cur == 5);

    // depth 5 needs 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(5, 5);
        assert(ctrl.n_cur == 5);
    }
    ctrl.update(5, 5);
    assert(ctrl.n_cur == 6);

    // depth 6 needs 3 consecutive full accepts
    for (int i = 0; i < 2; ++i) {
        ctrl.update(6, 6);
        assert(ctrl.n_cur == 6);
    }
    ctrl.update(6, 6);
    assert(ctrl.n_cur == 7);

    // depth 7+ needs 2 consecutive full accepts
    ctrl.update(7, 7);
    assert(ctrl.n_cur == 7);
    ctrl.update(7, 7);
    assert(ctrl.n_cur == 8);

    // the ceiling blocks further climbs
    for (int i = 0; i < 8; ++i) {
        ctrl.update(8, 8);
    }
    assert(ctrl.n_cur == 8);

    // no feedback for a zero-length draft
    ctrl.update(0, 0);
    assert(ctrl.n_cur == 8);
    assert(ctrl.n_climb == 0);
}

static void test_drop(void) {
    common_spec_controller ctrl;
    ctrl.reset_hysteresis(8, 1); // cold start at the floor

    // at the floor no pressure accumulates at all
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // climb to depth 3 (2 + 4 full accepts)
    for (int i = 0; i < 2; ++i) {
        ctrl.update(1, 1);
    }
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2);
    }
    assert(ctrl.n_cur == 3);

    // at depth 3 the drop budget is floored at 20: a total miss adds 3, so
    // 7 misses drop one step
    for (int i = 0; i < 6; ++i) {
        ctrl.update(3, 0);
        assert(ctrl.n_cur == 3);
    }
    assert(ctrl.n_drop == 18);
    ctrl.update(3, 0);
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // at depth 2 the budget is floored at 20: a near miss adds 1, so 20 near
    // misses drop one step (the depth-1 collapse needs real sustained failure)
    for (int i = 0; i < 19; ++i) {
        ctrl.update(2, 1);
        assert(ctrl.n_cur == 2);
    }
    assert(ctrl.n_drop == 19);
    ctrl.update(2, 1);
    assert(ctrl.n_cur == 1);

    // back at the floor, misses no longer accumulate pressure
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // deep depths hold a little longer: at depth 5 the budget is 25, a total
    // miss adds 5, so 5 misses drop one step
    ctrl.reset_hysteresis(8, 1);
    ctrl.n_cur = 5; // simulate a controller that already climbed to 5
    for (int i = 0; i < 4; ++i) {
        ctrl.update(5, 0);
        assert(ctrl.n_cur == 5);
    }
    assert(ctrl.n_drop == 20);
    ctrl.update(5, 0); // 20 + 5 = 25 -> drop
    assert(ctrl.n_cur == 4);
    assert(ctrl.n_drop == 0);
}

static void test_full_accept_resets_pressure(void) {
    common_spec_controller ctrl;
    ctrl.reset_hysteresis(8, 1);
    ctrl.n_cur = 3;

    // accumulate pressure, then a full accept wipes it out
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 1); // near miss: +2 pressure at depth 3
    }
    assert(ctrl.n_drop == 10);
    ctrl.update(3, 3);
    assert(ctrl.n_drop == 0);

    // the miss pressure uses the drafted count, not the depth: a truncated
    // draft (2 tokens at depth 3) with 1 accepted adds 1, not 2
    ctrl.update(2, 1);
    assert(ctrl.n_drop == 1);
}

static void test_floor(void) {
    common_spec_controller ctrl;

    // with the floor at 2 the depth never drops below 2, no matter how bad
    // the content gets
    ctrl.reset_hysteresis(8, 2);
    for (int i = 0; i < 1000; ++i) {
        ctrl.update(2, 0);
    }
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // climbs still work from the floor
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2);
    }
    assert(ctrl.n_cur == 3);

    // and drops stop at the floor, not below it
    for (int i = 0; i < 100; ++i) {
        ctrl.update(3, 0);
    }
    assert(ctrl.n_cur == 2);
}

// Differential tests: each policy against a verbatim copy of the code it replaced, over random
// acceptance streams. Any divergence would change drafting and break bit-identical outputs.

// MTP (draft-mtp-adaptive) before the controller was shared: cap/floor recomputed from params on
// every update
struct ref_hysteresis {
    int n_cur = 0, n_climb = 0, n_drop = 0;
    void reset(int n_max, int n_min) {
        n_cur = std::min(std::max(1, n_min), std::max(1, n_max)); n_climb = 0; n_drop = 0;
    }
    void update(int n_draft, int n_acc, int n_max, int n_min) {
        if (n_draft <= 0) return;
        const int cap = std::max(1, n_max), floor = std::max(1, n_min);
        if (n_acc == n_draft) {
            n_drop = 0;
            if (n_cur < cap && ++n_climb >= common_spec_controller::climb_threshold(n_cur)) { n_cur++; n_climb = 0; }
        } else {
            n_climb = 0;
            if (n_cur > floor) {
                n_drop += n_draft - n_acc;
                if (n_drop >= common_spec_controller::drop_pressure(n_cur)) { n_cur--; n_drop = 0; }
            }
        }
    }
};

// ngram-mod adaptive length before the controller was shared
struct ref_geometric {
    int n_cur = 0, n_start = 0, n_max = 0;
    void begin(int start, int max) { n_start = start; n_max = max; n_cur = n_start > 0 ? std::min(n_start, n_max) : n_max; }
    void accept(int n_draft_last, int n_acc) {
        if (n_start > 0 && n_draft_last > 0) {
            n_cur = n_acc >= n_draft_last ? std::min(2 * n_cur, n_max) : std::max(std::min(n_start, n_max), n_cur / 2);
        }
    }
};

// suffix-tree adaptive p_min before the controller was shared
struct ref_p_min {
    float base = 0, eff = 0; int n_low = 0; bool had_accept = false;
    void begin(float p) { base = p; eff = p; n_low = 0; had_accept = false; }
    void draft(int n_draft_last) {
        if (n_draft_last > 0 && !had_accept) {
            if (++n_low >= 3) { eff = std::min(eff + 0.1f, 0.5f); n_low = 0; }
        }
        had_accept = false;
    }
    void accept(int n_draft_last, int n_acc) {
        if (n_draft_last == 0) return;
        had_accept = true;
        const double f = (double) n_acc / (double) n_draft_last;
        if (f < 0.5) {
            if (++n_low >= 3) { eff = std::min(eff + 0.1f, 0.5f); n_low = 0; }
        } else {
            n_low = 0;
            if (eff > base) eff = std::max(eff - 0.05f, base);
        }
    }
};

static void test_differential(void) {
    std::mt19937 rng(1234);
    auto rnd = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };

    for (int trial = 0; trial < 200; ++trial) {
        // hysteresis
        {
            const int n_max = rnd(1, 12), n_min = rnd(1, n_max);
            common_spec_controller c; ref_hysteresis r;
            c.reset_hysteresis(n_max, n_min); r.reset(n_max, n_min);
            for (int step = 0; step < 500; ++step) {
                const int n_draft = rnd(0, c.limit());
                const int n_acc   = rnd(0, 3) == 0 ? rnd(0, n_draft) : n_draft;
                c.update(n_draft, n_acc); r.update(n_draft, n_acc, n_max, n_min);
                assert(c.limit() == r.n_cur && c.n_climb == r.n_climb && c.n_drop == r.n_drop);
            }
        }
        // geometric, including disabled (start <= 0) and start > max
        {
            const int n_max = rnd(1, 256), n_start = rnd(-2, 300);
            common_spec_controller c; ref_geometric r;
            c.reset_geometric(n_start, n_max); r.begin(n_start, n_max);
            assert(c.limit() == r.n_cur);
            for (int step = 0; step < 500; ++step) {
                const int n_draft = rnd(0, std::max(1, c.limit()));
                const int n_acc   = rnd(0, 2) == 0 ? rnd(0, n_draft) : n_draft;
                c.update(n_draft, n_acc); r.accept(n_draft, n_acc);
                assert(c.limit() == r.n_cur);
            }
        }
        // p_min, with drafts that sometimes get no verification at all
        {
            const float p = 0.05f * rnd(0, 8);
            common_spec_controller c; ref_p_min r;
            c.reset_p_min(p); r.begin(p);
            int n_draft_last = 0;
            for (int step = 0; step < 500; ++step) {
                c.on_draft(n_draft_last); r.draft(n_draft_last);
                n_draft_last = rnd(0, 8);
                if (rnd(0, 4) != 0) {
                    const int n_acc = rnd(0, n_draft_last);
                    c.update(n_draft_last, n_acc); r.accept(n_draft_last, n_acc);
                }
                assert(c.p_min() == r.eff && c.n_low == r.n_low && c.had_accept == r.had_accept);
            }
        }
    }
}

static void test_timed_depth() {
    common_spec_controller ctrl;
    ctrl.reset_hysteresis(3, 1);
    for (int i = 0; i < 4; ++i) {
        ctrl.update_timed(1, 1, 200);
    }
    assert(ctrl.limit() == 2);
    ctrl.update_timed(1, 1, 10000);
    ctrl.update_timed(2, 2, 0);
    assert(ctrl.cost.rounds == 0);
    // More accepted drafts can still cost more per emitted token.
    for (int i = 0; i < 4; ++i) {
        ctrl.update_timed(2, 2, 360);
    }
    assert(ctrl.limit() == 1);
    for (int i = 0; i < 8; ++i) {
        ctrl.update_timed(1, 1, 200);
        assert(ctrl.limit() == 1);
    }
    ctrl.reset_hysteresis(3, 1);
    assert(ctrl.cost.rounds == 0 && ctrl.cost.previous_us_per_token == 0);
    for (int i = 0; i < 4; ++i) {
        ctrl.update_timed(1, 1, 200);
    }
    for (int i = 0; i < 4; ++i) {
        ctrl.update_timed(2, 2, 270);
    }
    assert(ctrl.limit() == 3);
    for (int i = 0; i < 4; ++i) {
        ctrl.update_timed(3, 0, 200);
    }
    assert(ctrl.limit() == 2);
}

int main(void) {
    test_reset();
    test_climb();
    test_drop();
    test_full_accept_resets_pressure();
    test_floor();
    test_differential();
    test_timed_depth();

    printf("test-speculative-adaptive: all tests OK\n\n");

    return 0;
}
