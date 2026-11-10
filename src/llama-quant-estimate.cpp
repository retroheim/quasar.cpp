#include "llama-quant-estimate.h"

// Ported from ik_llama.cpp PR #2862 (MIT, Iwan Kawrakow); see the header.

#include <cstring>

void llama_quant_estimate_sums::init(int64_t ne0_, int64_t ne1_, int64_t n_expert_) {
    ne0      = ne0_;
    ne1      = ne1_;
    n_expert = n_expert_;
    col.assign((size_t) ne0 * n_expert, 0.0f);
    row.assign((size_t) ne1 * n_expert, 0.0f);
}

void llama_quant_estimate_sums::add_rows(int64_t first_row, int64_t nrows, const float * x) {
    for (int64_t i = 0; i < nrows; ++i) {
        const int64_t r      = first_row + i;
        const int64_t expert = r / ne1;
        float * c = col.data() + expert*ne0;
        float sum = 0.0f;
        for (int64_t j = 0; j < ne0; ++j) {
            const float v2 = x[j]*x[j];
            c[j] += v2;
            sum  += v2;
        }
        row[r] = sum;
        x += ne0;
    }
}

void llama_quant_estimate_sums::finish() {
    for (int64_t e = 0; e < n_expert; ++e) {
        float * c = col.data() + e*ne0;
        float * r = row.data() + e*ne1;
        double sc = 0.0;
        double sr = 0.0;
        for (int64_t j = 0; j < ne0; ++j) sc += (double) c[j];
        for (int64_t i = 0; i < ne1; ++i) sr += (double) r[i];
        sc /= (double) ne0;
        sr /= (double) ne1;
        if (sc > 0) {
            const float norm = (float) (1./sc);
            for (int64_t j = 0; j < ne0; ++j) c[j] = 2.0f + c[j]*norm;
        }
        if (sr > 0) {
            const float norm = (float) (1./sr);
            for (int64_t i = 0; i < ne1; ++i) r[i] *= norm;
        }
    }
}

namespace {

// name of the sibling of `name` where `part` is replaced by `other`, or "" if `name` has no `part`
std::string sibling(const std::string & name, const char * part, const char * other) {
    const auto pos = name.find(part);
    if (pos == std::string::npos) {
        return std::string();
    }
    return name.substr(0, pos) + other + name.substr(pos + strlen(part));
}

using sums_map = std::unordered_map<std::string, llama_quant_estimate_sums>;

const llama_quant_estimate_sums * find(const sums_map & sums, const std::string & name) {
    if (name.empty()) {
        return nullptr;
    }
    const auto it = sums.find(name);
    return it == sums.end() ? nullptr : &it->second;
}

} // namespace

std::unordered_map<std::string, std::vector<float>> llama_quant_estimate_imatrix(const sums_map & sums) {
    std::unordered_map<std::string, std::vector<float>> result;

    for (const auto & [name, s] : sums) {
        std::vector<float> values = s.col;

        // does `values` have the size of a vector of `o`?
        auto fits = [&values](size_t n) { return values.size() == n; };

        // dense ffn_up / ffn_gate: couple the columns with the sibling that sees the same input
        // (ik: for the dense FFN it is better not to couple the down projection's importance into them)
        bool done = false;
        for (const char * part : { "ffn_up.weight", "ffn_gate.weight" }) {
            const char * other_part = strcmp(part, "ffn_up.weight") == 0 ? "ffn_gate.weight" : "ffn_up.weight";
            if (const auto * o = find(sums, sibling(name, part, other_part)); o && fits(o->col.size())) {
                for (size_t j = 0; j < values.size(); ++j) values[j] *= o->col[j];
                done = true;
                break;
            }
        }
        // dense ffn_down: the activations of the intermediate neuron j scale with the norm of rows j of up and gate
        if (!done) {
            const auto * u = find(sums, sibling(name, "ffn_down.weight", "ffn_up.weight"));
            const auto * g = find(sums, sibling(name, "ffn_down.weight", "ffn_gate.weight"));
            if (u && g && fits(u->row.size()) && fits(g->row.size())) {
                for (size_t j = 0; j < values.size(); ++j) values[j] *= 8.0f*u->row[j]*g->row[j] + 1.0f;
                done = true;
            }
        }
        // MoE ffn_up_exps / ffn_gate_exps: couple with the sibling and with the rows of ffn_down_exps
        if (!done) {
            for (const char * part : { "ffn_up_exps.weight", "ffn_gate_exps.weight" }) {
                const char * other_part = strcmp(part, "ffn_up_exps.weight") == 0 ? "ffn_gate_exps.weight" : "ffn_up_exps.weight";
                const auto * o = find(sums, sibling(name, part, other_part));
                const auto * d = find(sums, sibling(name, part, "ffn_down_exps.weight"));
                if (o && d && fits(o->col.size()) && fits(d->row.size())) {
                    for (size_t j = 0; j < values.size(); ++j) values[j] *= o->col[j] * (2.0f + d->row[j]);
                    done = true;
                    break;
                }
            }
        }
        // MoE ffn_down_exps
        if (!done) {
            const auto * u = find(sums, sibling(name, "ffn_down_exps.weight", "ffn_up_exps.weight"));
            const auto * g = find(sums, sibling(name, "ffn_down_exps.weight", "ffn_gate_exps.weight"));
            if (u && g && fits(u->row.size()) && fits(g->row.size())) {
                for (size_t j = 0; j < values.size(); ++j) values[j] *= 8.0f*u->row[j]*g->row[j] + 1.0f;
            }
        }

        result.emplace(name, std::move(values));
    }

    return result;
}

void llama_quant_estimate_combine(const float * real, const std::vector<float> & est, std::vector<float> & out) {
    out = est;
    if (real == nullptr) {
        return;
    }
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (size_t j = 0; j < est.size(); ++j) {
        sum1 += (double) real[j];
        sum2 += (double) est[j];
    }
    if (sum1 > 0 && sum2 > 0) {
        const float norm = (float) (0.125*sum1/sum2);
        for (size_t j = 0; j < est.size(); ++j) {
            out[j] = real[j] + norm*est[j];
        }
    }
}
