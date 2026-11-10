// estimated imatrix (src/llama-quant-estimate.cpp, ik_llama.cpp PR 2862): column / row energy, the FFN coupling and the
// combination with a real imatrix, checked against values worked out by hand

#include "llama-quant-estimate.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++n_fail; } } while (0)

static bool close(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol*std::fmax(1.0f, std::fabs(b));
}

static llama_quant_estimate_sums make(int64_t ne0, int64_t ne1, int64_t n_expert, const std::vector<float> & w) {
    llama_quant_estimate_sums s;
    s.init(ne0, ne1, n_expert);
    s.add_rows(0, ne1*n_expert, w.data());
    s.finish();
    return s;
}

static void test_energy() {
    // rows (ne0 = 4, ne1 = 3): [1 2 0 0] [3 0 0 0] [0 0 0 0]
    const std::vector<float> w = { 1, 2, 0, 0,  3, 0, 0, 0,  0, 0, 0, 0 };
    const auto s = make(4, 3, 1, w);

    // column energy [10 4 0 0], mean 3.5 -> 2 + e/mean
    const float col[4] = { 2 + 10/3.5f, 2 + 4/3.5f, 2, 2 };
    for (int j = 0; j < 4; ++j) {
        CHECK(close(s.col[j], col[j]), "col[%d] = %g, expected %g", j, s.col[j], col[j]);
    }
    // row energy [5 9 0], mean 14/3 -> e/mean
    const float row[3] = { 5/(14/3.0f), 9/(14/3.0f), 0 };
    for (int i = 0; i < 3; ++i) {
        CHECK(close(s.row[i], row[i]), "row[%d] = %g, expected %g", i, s.row[i], row[i]);
    }

    // feeding the rows in two slabs gives the same result
    llama_quant_estimate_sums t;
    t.init(4, 3, 1);
    t.add_rows(0, 1, w.data());
    t.add_rows(1, 2, w.data() + 4);
    t.finish();
    for (int j = 0; j < 4; ++j) {
        CHECK(s.col[j] == t.col[j], "slabbed col[%d] differs", j);
    }
    for (int i = 0; i < 3; ++i) {
        CHECK(s.row[i] == t.row[i], "slabbed row[%d] differs", i);
    }

    // an all-zero tensor stays zero (no 2 + ... offset, no NaN)
    const auto z = make(4, 3, 1, std::vector<float>(12, 0.0f));
    for (float v : z.col) {
        CHECK(v == 0.0f, "zero tensor col = %g", v);
    }
    for (float v : z.row) {
        CHECK(v == 0.0f, "zero tensor row = %g", v);
    }
}

static void test_experts() {
    // two experts, ne0 = 2, ne1 = 2: normalised per expert slice
    const std::vector<float> w = { 1, 0,  1, 0,   0, 2,  0, 2 };
    const auto s = make(2, 2, 2, w);
    // expert 0: e = [2 0], mean 1 -> [4 2]; expert 1: e = [0 8], mean 4 -> [2 4]
    const float col[4] = { 4, 2, 2, 4 };
    for (int j = 0; j < 4; ++j) {
        CHECK(close(s.col[j], col[j]), "expert col[%d] = %g, expected %g", j, s.col[j], col[j]);
    }
    // row energies [1 1] and [4 4], each normalised by its own mean -> all 1
    for (int i = 0; i < 4; ++i) {
        CHECK(close(s.row[i], 1.0f), "expert row[%d] = %g, expected 1", i, s.row[i]);
    }
}

static void test_coupling_dense() {
    // ne0 = 2 (embedding), ne1 = 3 (ffn); down is [ffn, embd]: ne0 = 3, ne1 = 2
    std::unordered_map<std::string, llama_quant_estimate_sums> sums;
    sums["blk.0.ffn_up.weight"]   = make(2, 3, 1, { 1, 0,  0, 1,  2, 0 });
    sums["blk.0.ffn_gate.weight"] = make(2, 3, 1, { 0, 3,  1, 0,  1, 1 });
    sums["blk.0.ffn_down.weight"] = make(3, 2, 1, { 1, 1, 0,  0, 1, 2 });
    sums["blk.0.attn_q.weight"]   = make(2, 2, 1, { 1, 2,  3, 4 });
    sums["blk.1.ffn_up.weight"]   = make(2, 3, 1, { 1, 0,  0, 1,  2, 0 }); // no gate: stays uncoupled
    const auto & up = sums["blk.0.ffn_up.weight"];
    const auto & ga = sums["blk.0.ffn_gate.weight"];
    const auto & dn = sums["blk.0.ffn_down.weight"];

    const auto est = llama_quant_estimate_imatrix(sums);
    CHECK(est.size() == sums.size(), "estimate has %zu tensors, expected %zu", est.size(), sums.size());

    const auto & e_up = est.at("blk.0.ffn_up.weight");
    const auto & e_ga = est.at("blk.0.ffn_gate.weight");
    for (int j = 0; j < 2; ++j) {
        CHECK(close(e_up[j], up.col[j]*ga.col[j]), "up col[%d] = %g, expected %g", j, e_up[j], up.col[j]*ga.col[j]);
        CHECK(close(e_ga[j], up.col[j]*ga.col[j]), "gate col[%d] = %g, expected %g", j, e_ga[j], up.col[j]*ga.col[j]);
    }
    const auto & e_dn = est.at("blk.0.ffn_down.weight");
    for (int j = 0; j < 3; ++j) {
        const float ref = dn.col[j]*(8.0f*up.row[j]*ga.row[j] + 1.0f);
        CHECK(close(e_dn[j], ref), "down col[%d] = %g, expected %g", j, e_dn[j], ref);
    }
    const auto & e_q = est.at("blk.0.attn_q.weight");
    for (int j = 0; j < 2; ++j) {
        CHECK(e_q[j] == sums["blk.0.attn_q.weight"].col[j], "attn_q must stay uncoupled");
    }
    const auto & e_u1 = est.at("blk.1.ffn_up.weight");
    for (int j = 0; j < 2; ++j) {
        CHECK(e_u1[j] == sums["blk.1.ffn_up.weight"].col[j], "up without a gate must stay uncoupled");
    }
}

static void test_coupling_moe() {
    // 2 experts: up/gate [embd 2, ffn 3, 2 experts], down [ffn 3, embd 2, 2 experts]
    std::unordered_map<std::string, llama_quant_estimate_sums> sums;
    sums["blk.0.ffn_up_exps.weight"]   = make(2, 3, 2, { 1, 0,  0, 1,  2, 0,    0, 1,  1, 1,  3, 0 });
    sums["blk.0.ffn_gate_exps.weight"] = make(2, 3, 2, { 0, 3,  1, 0,  1, 1,    2, 0,  0, 1,  1, 2 });
    sums["blk.0.ffn_down_exps.weight"] = make(3, 2, 2, { 1, 1, 0,  0, 1, 2,    2, 0, 1,  1, 1, 0 });
    const auto & up = sums["blk.0.ffn_up_exps.weight"];
    const auto & ga = sums["blk.0.ffn_gate_exps.weight"];
    const auto & dn = sums["blk.0.ffn_down_exps.weight"];

    const auto est = llama_quant_estimate_imatrix(sums);
    const auto & e_up = est.at("blk.0.ffn_up_exps.weight");
    const auto & e_ga = est.at("blk.0.ffn_gate_exps.weight");
    CHECK(e_up.size() == 4, "up estimate has %zu values, expected 4 (ne0 x experts)", e_up.size());
    for (size_t j = 0; j < 4; ++j) {
        const float ref_up = up.col[j]*ga.col[j]*(2.0f + dn.row[j]);
        CHECK(close(e_up[j], ref_up), "up_exps col[%zu] = %g, expected %g", j, e_up[j], ref_up);
        CHECK(close(e_ga[j], ref_up), "gate_exps col[%zu] = %g, expected %g", j, e_ga[j], ref_up);
    }
    const auto & e_dn = est.at("blk.0.ffn_down_exps.weight");
    CHECK(e_dn.size() == 6, "down estimate has %zu values, expected 6", e_dn.size());
    for (size_t j = 0; j < 6; ++j) {
        const float ref = dn.col[j]*(8.0f*up.row[j]*ga.row[j] + 1.0f);
        CHECK(close(e_dn[j], ref), "down_exps col[%zu] = %g, expected %g", j, e_dn[j], ref);
    }
}

static void test_combine() {
    const float real[4] = { 1, 2, 3, 4 };
    const std::vector<float> est = { 2, 2, 2, 2 };
    std::vector<float> out;

    // 0.125 * 10 / 8 = 0.15625
    llama_quant_estimate_combine(real, est, out);
    for (int j = 0; j < 4; ++j) {
        CHECK(close(out[j], real[j] + 0.15625f*2), "combined[%d] = %g", j, out[j]);
    }

    llama_quant_estimate_combine(nullptr, est, out);
    CHECK(out == est, "without a real imatrix the estimate must pass through");

    const float zeros[4] = { 0, 0, 0, 0 };
    llama_quant_estimate_combine(zeros, est, out);
    CHECK(out == est, "an all-zero real imatrix must fall back to the estimate");
}

int main() {
    test_energy();
    test_experts();
    test_coupling_dense();
    test_coupling_moe();
    test_combine();
    if (n_fail) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
