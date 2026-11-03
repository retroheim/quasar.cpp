#include "llama-expert-prefetch.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

llama_expert_prefetch_params llama_expert_prefetch_params::from_env() {
    return from_opts(llama_expert_opts{});
}

llama_expert_prefetch_params llama_expert_prefetch_params::from_opts(const llama_expert_opts & opts) {
    llama_expert_prefetch_params p;
    if (const char * env = opts.get("prefetch", "LLAMA_EXPERT_PREFETCH")) {
        const int m = llama_expert_prefetch_mode_from_name(env);
        if (m >= 0) {
            p.mode = m;
        }
    }
    if (const char * env = opts.get("prefetch_alpha", "LLAMA_EXPERT_PREFETCH_ALPHA")) {
        p.alpha = std::max(1.0f, (float) atof(env));
    }
    if (const char * env = opts.get("prefetch_tau", "LLAMA_EXPERT_PREFETCH_TAU")) {
        p.tau = std::max(0.0f, (float) atof(env));
    }
    if (const char * env = opts.get("prefetch_depth", "LLAMA_EXPERT_PREFETCH_DEPTH")) {
        p.depth = std::min(4, std::max(1, atoi(env)));
    }
    if (const char * env = opts.get("prefetch_temporal_depth", "LLAMA_EXPERT_PREFETCH_TEMPORAL_DEPTH")) {
        p.t_depth = std::max(1, atoi(env));
    }
    if (const char * env = opts.get("prefetch_decay", "LLAMA_EXPERT_PREFETCH_DECAY")) {
        p.t_decay = std::min(1.0f, std::max(0.0f, (float) atof(env)));
    }
    if (const char * env = opts.get("prefetch_max", "LLAMA_EXPERT_PREFETCH_MAX")) {
        p.max_per_layer = (uint32_t) std::max(0, atoi(env));
    }
    return p;
}

const char * llama_expert_prefetch_mode_name(int mode) {
    switch (mode) {
        case LLAMA_EXPERT_PREFETCH_OFF:             return "off";
        case LLAMA_EXPERT_PREFETCH_TEMPORAL:        return "temporal";
        case LLAMA_EXPERT_PREFETCH_ROUTER:          return "router";
        case LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL: return "router+temporal";
    }
    return "?";
}

int llama_expert_prefetch_mode_from_name(const char * name) {
    for (int m = LLAMA_EXPERT_PREFETCH_OFF; m <= LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL; ++m) {
        if (strcmp(name, llama_expert_prefetch_mode_name(m)) == 0) {
            return m;
        }
    }
    return -1;
}

void llama_expert_prefetch_tracker::init(const std::vector<int32_t> & n_expert, float t_decay) {
    layers_.clear();
    layers_.resize(n_expert.size());
    for (size_t i = 0; i < n_expert.size(); ++i) {
        layers_[i].pending.assign(n_expert[i], 0);
        layers_[i].last.assign(n_expert[i], 0);
        layers_[i].ema.assign(n_expert[i], 0.0f);
    }
    decay_ = t_decay;
    st_    = {};
}

void llama_expert_prefetch_tracker::record(int32_t li, const int32_t * ids, size_t n) {
    if (li < 0 || li >= (int32_t) layers_.size()) {
        return;
    }
    layer & L = layers_[li];
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= 0 && ids[i] < (int32_t) L.pending.size()) {
            L.pending[ids[i]] = 1;
            L.any_pending     = true;
        }
    }
}

std::vector<int32_t> llama_expert_prefetch_tracker::resolve(int32_t li, const int32_t * selected, size_t n) {
    std::vector<int32_t> cancel;
    if (li < 0 || li >= (int32_t) layers_.size()) {
        return cancel;
    }
    layer & L = layers_[li];
    std::fill(L.last.begin(), L.last.end(), 0);
    if (!L.any_pending) {
        return cancel;
    }

    std::vector<uint8_t> sel(L.pending.size(), 0);
    for (size_t i = 0; i < n; ++i) {
        if (selected[i] >= 0 && selected[i] < (int32_t) sel.size() && !sel[selected[i]]) {
            sel[selected[i]] = 1;
            st_.selected++;
        }
    }
    for (int32_t e = 0; e < (int32_t) L.pending.size(); ++e) {
        if (!L.pending[e]) {
            continue;
        }
        st_.predicted++;
        if (sel[e]) {
            st_.useful++;
        } else {
            cancel.push_back(e);
        }
    }
    std::swap(L.last, L.pending);
    L.any_pending = false;
    return cancel;
}

bool llama_expert_prefetch_tracker::predicted(int32_t li, int32_t e) const {
    if (li < 0 || li >= (int32_t) layers_.size()) {
        return false;
    }
    const layer & L = layers_[li];
    return e >= 0 && e < (int32_t) L.last.size() && L.last[e] != 0;
}

void llama_expert_prefetch_tracker::demand(bool was_predicted, bool ready, double wait_us) {
    if (!was_predicted) {
        return;
    }
    if (ready) {
        st_.timely++;
    } else {
        st_.late++;
        st_.late_wait_us += wait_us;
    }
}

void llama_expert_prefetch_tracker::observe(int32_t li, const int32_t * selected, size_t n) {
    if (li < 0 || li >= (int32_t) layers_.size()) {
        return;
    }
    layer & L = layers_[li];
    for (auto & v : L.ema) {
        v *= decay_;
    }
    for (size_t i = 0; i < n; ++i) {
        if (selected[i] >= 0 && selected[i] < (int32_t) L.ema.size()) {
            L.ema[selected[i]] += 1.0f - decay_;
        }
    }
}

std::vector<int32_t> llama_expert_prefetch_tracker::temporal_top(int32_t li, size_t n_max, float t_min) const {
    std::vector<int32_t> out;
    if (li < 0 || li >= (int32_t) layers_.size() || n_max == 0) {
        return out;
    }
    const layer & L = layers_[li];
    for (int32_t e = 0; e < (int32_t) L.ema.size(); ++e) {
        if (L.ema[e] >= t_min) {
            out.push_back(e);
        }
    }
    std::stable_sort(out.begin(), out.end(), [&L](int32_t a, int32_t b) { return L.ema[a] > L.ema[b]; });
    if (out.size() > n_max) {
        out.resize(n_max);
    }
    return out;
}

float llama_expert_prefetch_tracker::temporal(int32_t li, int32_t e) const {
    if (li < 0 || li >= (int32_t) layers_.size() || e < 0 || e >= (int32_t) layers_[li].ema.size()) {
        return 0.0f;
    }
    return layers_[li].ema[e];
}
