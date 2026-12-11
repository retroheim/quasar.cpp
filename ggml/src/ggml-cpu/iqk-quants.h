#pragma once

// CPU kernels for the ik_llama.cpp types (see iqk-quants.cpp)

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

void quantize_row_q6_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq2_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq3_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq4_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq5_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq6_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq4_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq2_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq4_kss(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq5_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq3_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq2_kl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq1_kt(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq2_kt(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq3_kt(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_iq4_kt(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);

void ggml_vec_dot_q6_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq2_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq3_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq4_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq5_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq6_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq4_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq2_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq4_kss_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq5_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq3_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq2_kl_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq1_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq2_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq3_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_iq4_kt_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

// AVX2 kernels ported from ik_llama.cpp (iqk-quants-avx2.cpp). The CPU backend variants are compiled per ISA and
// selected at runtime, so the AVX2+FMA build is only loaded on CPUs that have both; other builds use the scalar paths.
#if defined(__AVX2__) && defined(__FMA__) && !defined(GGML_IQK_AVX2)
#define GGML_IQK_AVX2 1
#endif

// the k-quants and IQ4_XS go through the multi-column tile only from this many columns; below it the upstream
// per-column vec_dot kernels are as fast or faster. Single-thread Zen 3 (16-core AVX2 desktop CPU) GF/s, vec_dot vs tile at n = 1/2/4/8/16
// (measured before the tile got 4-column register blocking and the unsigned dot; not re-tuned):
//   Q4_K   91 vs 38/53/65/70/68  -> never (upstream vec_dot wins)
//   Q5_K   58 vs 30/43/56/62/63  -> from 8
//   Q6_K   77 vs 36/57/79/93/95  -> from 4
//   IQ4_XS 33 vs 25/38/51/58/63  -> from 2
#ifndef IQK_MIN_COLS_Q4_K
#define IQK_MIN_COLS_Q4_K   (1 << 30)
#endif
#ifndef IQK_MIN_COLS_Q5_K
#define IQK_MIN_COLS_Q5_K   8
#endif
#ifndef IQK_MIN_COLS_Q6_K
#define IQK_MIN_COLS_Q6_K   4
#endif
#ifndef IQK_MIN_COLS_IQ4_XS
#define IQK_MIN_COLS_IQ4_XS 2
#endif

// upstream k-quants / i-quants with Q8_K activations. Single-thread 16-core AVX2 desktop CPU GF/s, vec_dot vs tile at n = 1/2/3/4/8/16
// (tilebench, best of 25, under load from other jobs, so +-15%). Batches of 8+ rows go to the tiled path first
// (tiled/tiled.cpp), so these tiles serve 2..7 columns. Q2_K has no tile: it only beat vec_dot from 8 columns.
//   Q3_K    37 vs 17/29/39/45/63/72   -> from 4
//   IQ2_XXS 19 vs 15/26/34/39/53/94   -> from 2
//   IQ2_XS  26 vs 15/27/35/44/60/66   -> from 3
//   IQ2_S   20 vs 14/23/28/34/46/59   -> from 2
//   IQ3_XXS 12 vs 10/18/25/29/44/58   -> from 2
//   IQ3_S   14 vs 10/16/22/27/41/52   -> from 2
//   IQ1_S   19 vs 14/28/39/37/54/64   -> from 2
//   IQ1_M   18 vs  8/15/20/23/33/47   -> from 4
#ifndef IQK_MIN_COLS_Q3_K
#define IQK_MIN_COLS_Q3_K     4
#endif
#ifndef IQK_MIN_COLS_IQ2_XXS
#define IQK_MIN_COLS_IQ2_XXS  2
#endif
#ifndef IQK_MIN_COLS_IQ2_XS
#define IQK_MIN_COLS_IQ2_XS   3
#endif
#ifndef IQK_MIN_COLS_IQ2_S
#define IQK_MIN_COLS_IQ2_S    2
#endif
#ifndef IQK_MIN_COLS_IQ3_XXS
#define IQK_MIN_COLS_IQ3_XXS  2
#endif
#ifndef IQK_MIN_COLS_IQ3_S
#define IQK_MIN_COLS_IQ3_S    2
#endif
#ifndef IQK_MIN_COLS_IQ1_S
#define IQK_MIN_COLS_IQ1_S    2
#endif
#ifndef IQK_MIN_COLS_IQ1_M
#define IQK_MIN_COLS_IQ1_M    4
#endif

#if defined(GGML_IQK_AVX2)
// true when type has a multi-column tile kernel worth using for ncols columns
bool iqk_mul_mat_supported(enum ggml_type type, int ncols);

// dst[c][r] = dot(row r of x, column c of y) for r < nrows, c < ncols; x points at the first row (rows of bx bytes,
// including any row meta), y[c] at the vec_dot_type activations of column c. Returns false if type is not handled.
bool iqk_mul_mat_tile(enum ggml_type type, int n, const void * x, size_t bx, int nrows, int ncols,
        const void * const * y, float * const * dst);

// AVX2 kernels (iqk-quants-avx2.cpp); return false when the shape is not handled
bool iqk_vec_dot_q6_0_q8_0_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq2_k_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq3_k_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq4_k_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq5_k_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq6_k_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq4_ks_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq2_ks_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq4_kss_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq5_ks_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq3_ks_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq2_kl_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq1_kt_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq2_kt_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq3_kt_q8_K_avx2(int n, float * s, const void * vx, const void * vy);
bool iqk_vec_dot_iq4_kt_q8_K_avx2(int n, float * s, const void * vx, const void * vy);

bool iqk_mul_mat_moe(enum ggml_type type, int n, size_t nb1, int ir0, int ir1,
        const void * const * as, int n_expert,
        const int32_t * ids, int n_tokens, int top_k, size_t ids_stride,
        const void * y, size_t y_stride,
        float * dst, size_t dst_stride_t, size_t dst_stride_k);
#endif

#ifdef __cplusplus
}
#endif
