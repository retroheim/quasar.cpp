#pragma once

// Estimated importance matrix: an imatrix-like per-column weight for llama-quantize, derived from
// the model weights alone (no calibration run).
//
// Ported from ik_llama.cpp PR #2862 "Estimated imatrix" (MIT, Iwan Kawrakow), reimplemented on top of
// this tree's quantizer. See docs/quasar/IK-TRIAGE-W2-QUANT.md for the method and the KLD evidence.
//
// For every quantizable tensor W with ne0 columns (the input dimension) and ne1 rows per expert:
//   col[j] = 2 + e_j / mean(e),   e_j = sum over rows of W[row, j]^2
//   row[r] = r_r / mean(r),       r_r = sum over j of W[r, j]^2
// and the FFN tensors of one layer are coupled, because they see (or produce) the same activations:
//   dense ffn_up, ffn_gate : col *= col of the other one
//   dense ffn_down         : col *= 8 * row(ffn_up) * row(ffn_gate) + 1
//   MoE   ffn_up/gate_exps : col *= col(other) * (2 + row(ffn_down_exps))
//   MoE   ffn_down_exps    : col *= 8 * row(ffn_up_exps) * row(ffn_gate_exps) + 1
// If a real imatrix is also given, the estimate is scaled to 1/8 of its total mass and added to it.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// per-tensor column / row energy, accumulated over slabs of rows
struct llama_quant_estimate_sums {
    int64_t ne0      = 0; // columns (row length)
    int64_t ne1      = 0; // rows per expert
    int64_t n_expert = 1; // slices (ne2*ne3)

    std::vector<float> col; // ne0*n_expert
    std::vector<float> row; // ne1*n_expert

    void init(int64_t ne0, int64_t ne1, int64_t n_expert);
    // add rows [first_row, first_row + nrows) of the tensor, x is nrows*ne0 floats
    void add_rows(int64_t first_row, int64_t nrows, const float * x);
    // normalise per expert slice; call once after the last add_rows
    void finish();
};

// compute the estimate for all tensors in `sums` (keyed by tensor name), applying the FFN coupling
std::unordered_map<std::string, std::vector<float>> llama_quant_estimate_imatrix(
        const std::unordered_map<std::string, llama_quant_estimate_sums> & sums);

// out = real + 0.125 * sum(real)/sum(est) * est  (or est alone if there is no usable real entry)
void llama_quant_estimate_combine(const float * real, const std::vector<float> & est, std::vector<float> & out);
