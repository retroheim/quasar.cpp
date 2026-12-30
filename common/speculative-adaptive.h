#pragma once

#include <algorithm>

// One adaptive controller for every speculative implementation that tunes itself from acceptance
// feedback. Each drafter used to carry its own copy of this logic; they now share this struct and
// pick a policy. The policies keep the exact behavior of the code they replace.
//
// HYSTERESIS: draft depth for MTP (draft-mtp-adaptive, ported from TheTom/llama-cpp-turboquant).
//   Hysteresis state machine with a climb counter and a weighted drop-pressure accumulator. The
//   depth N climbs one step after climb_threshold(N) consecutive verifies that accepted every
//   drafted token: 2 at depth 1, 4 at depth 2, 6 at depth 3, then 5/4/3/2 from depth 4 upward.
//   Getting from the floor to depth 3 needs only 6 full accepts, but pushing past 3 (where prose
//   acceptance collapses) costs 6 full accepts of 3-token drafts, which predictable content clears
//   quickly and marginal content never does. Any miss adds (n_draft - n_accepted) to a drop-pressure
//   accumulator; when it reaches drop_pressure(N) = max(5 N, 20) the depth drops one step and the
//   pressure resets. At the floor no pressure accumulates. The depth starts at the floor
//   max(1, --spec-draft-n-min-adaptive) and stays in [floor, n_max].
//
// GEOMETRIC: draft length for ngram-mod (ARC-LAB). Drafts are cut to n_cur tokens; n_cur doubles
//   after a fully accepted draft (up to the cap) and halves after a rejected one (down to the
//   floor). A copy ends where the model stops, but the context continues, so a fixed n_max of 256
//   threw away ~200 drafted tokens per short copy. A start length <= 0 disables it (fixed cap).
//
// P_MIN: branch-probability threshold for the suffix tree. Three low-acceptance rounds in a row
//   (acceptance below 50%, or a draft that got no verification at all) tighten it by 0.1 up to 0.5;
//   a good round relaxes it by 0.05 back towards the configured p_min.
struct common_spec_controller {
    enum policy_t {
        HYSTERESIS,
        GEOMETRIC,
        P_MIN,
    };

    policy_t policy = HYSTERESIS;

    // HYSTERESIS and GEOMETRIC: current draft length and its range
    int n_cur   = 0;
    int n_floor = 1;
    int n_cap   = 1;

    // HYSTERESIS state
    int n_climb = 0; // consecutive verifies that accepted every drafted token
    int n_drop  = 0; // accumulated drop pressure: sum of (n_draft - n_accepted)

    // Optional single-slot MTP timing, from draft start through verification.
    struct {
        double elapsed_us = 0;
        double previous_us_per_token = 0;
        int tokens = 0;
        int rounds = 0;
        int cooldown = 0;
    } cost;

    // GEOMETRIC: false = fixed length n_cap
    bool enabled = true;

    // P_MIN state
    float p_min_base = 0.0f; // configured p_min, the relax floor
    float p_min_cur  = 0.0f; // effective p_min
    int   n_low      = 0;    // consecutive low-acceptance rounds
    bool  had_accept = false;

    // HYSTERESIS: consecutive full accepts needed to climb one step from depth N; low at the floor
    // and at depth, high in the middle where acceptance is marginal
    static int climb_threshold(int depth) {
        switch (depth) {
            case 1: return 2;
            case 2: return 4;
            case 3: return 6;
            case 4: return 5;
            case 5: return 4;
            case 6: return 3;
            default: return 2; // depth >= 7
        }
    }

    // HYSTERESIS: accumulated (n_draft - n_accepted) needed to drop one step from depth N; scaled by
    // depth, with a floor so shallow depths do not collapse too fast
    static int drop_pressure(int depth) {
        return std::max(depth * 5, 20);
    }

    // HYSTERESIS: start at the floor max(1, n_min_adaptive), bounded by the ceiling n_max
    void reset_hysteresis(int n_max, int n_min_adaptive) {
        policy  = HYSTERESIS;
        n_cap   = std::max(1, n_max);
        n_floor = std::max(1, n_min_adaptive);
        n_cur   = std::min(n_floor, n_cap);
        n_climb = 0;
        n_drop  = 0;
        cost = {};
    }

    // GEOMETRIC: start at min(n_start, n_max); n_start <= 0 keeps the length fixed at n_max
    void reset_geometric(int n_start, int n_max) {
        policy  = GEOMETRIC;
        enabled = n_start > 0;
        n_cap   = n_max;
        n_floor = std::min(n_start, n_max);
        n_cur   = enabled ? n_floor : n_max;
    }

    // P_MIN: start at the configured p_min
    void reset_p_min(float p_min) {
        policy     = P_MIN;
        p_min_base = p_min;
        p_min_cur  = p_min;
        n_low      = 0;
        had_accept = false;
    }

    // P_MIN: called before drafting; n_draft_last is the size of the previous draft. A draft that
    // was never verified counts as a low-acceptance round.
    void on_draft(int n_draft_last) {
        if (policy != P_MIN) {
            return;
        }
        if (n_draft_last > 0 && !had_accept) {
            low_round();
        }
        had_accept = false;
    }

    // feed one verification result: n_draft is the number of tokens this implementation drafted,
    // n_accepted the number the target accepted
    void update(int n_draft, int n_accepted) {
        if (n_draft <= 0) {
            return;
        }

        switch (policy) {
            case HYSTERESIS: {
                if (n_accepted == n_draft) {
                    // full acceptance: reset the drop pressure, accumulate the climb streak
                    n_drop = 0;
                    if (n_cur < n_cap && ++n_climb >= climb_threshold(n_cur)) {
                        n_cur++;
                        n_climb = 0;
                    }
                } else {
                    // any miss adds (n_draft - n_accepted) to the drop pressure; drop one step when the
                    // accumulated pressure reaches the depth-scaled budget
                    n_climb = 0;
                    if (n_cur > n_floor) {
                        n_drop += n_draft - n_accepted;
                        if (n_drop >= drop_pressure(n_cur)) {
                            n_cur--;
                            n_drop = 0;
                        }
                    }
                }
            } break;
            case GEOMETRIC: {
                if (enabled) {
                    n_cur = n_accepted >= n_draft ? std::min(2 * n_cur, n_cap) : std::max(n_floor, n_cur / 2);
                }
            } break;
            case P_MIN: {
                had_accept = true;
                if ((double) n_accepted / (double) n_draft < 0.5) {
                    low_round();
                } else {
                    n_low = 0;
                    if (p_min_cur > p_min_base) {
                        p_min_cur = std::max(p_min_cur - 0.05f, p_min_base);
                    }
                }
            } break;
        }
    }

    void update_timed(int n_draft, int n_accepted, double elapsed_us) {
        // A truncated final round does not measure the configured depth.
        if (n_draft != n_cur || elapsed_us <= 0) {
            return;
        }
        cost.elapsed_us += elapsed_us;
        cost.tokens += 1 + n_accepted;
        ++cost.rounds;
        const int before = n_cur;
        update(n_draft, n_accepted);
        if (n_cur < before) {
            cost = {};
            return;
        }
        if (cost.cooldown > 0) {
            --cost.cooldown;
            n_climb = 0;
            n_cur = before;
        }
        if (cost.rounds < 4) {
            n_cur = before;
            return;
        }

        const double us_per_token = cost.elapsed_us / cost.tokens;
        // Compare the first window after a promotion with the cheaper depth.
        if (cost.previous_us_per_token > 0 && us_per_token > 1.10 * cost.previous_us_per_token) {
            n_cur = before - 1;
            n_climb = n_drop = 0;
            cost = {};
            cost.cooldown = 8;
            return;
        }
        cost.previous_us_per_token = 0;
        if (n_cur > before) {
            cost = {};
            cost.previous_us_per_token = us_per_token;
        }
    }

    // HYSTERESIS and GEOMETRIC: cut a draft to the current length
    int limit() const {
        return n_cur;
    }

    // P_MIN: the effective branch-probability threshold
    float p_min() const {
        return p_min_cur;
    }

private:
    void low_round() {
        if (++n_low >= 3) {
            p_min_cur = std::min(p_min_cur + 0.1f, 0.5f);
            n_low     = 0;
        }
    }
};
