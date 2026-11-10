// CPU dot products for the ik_llama.cpp types Q6_0, IQ2_K..IQ6_K, IQ*_KS, IQ4_KSS, IQ2_KL and IQ1_KT..IQ4_KT
//
// The IQ*_K family dots with Q8_K activations, Q6_0 with Q8_0. The generic path dequantizes one row of x and dots it
// with the int8 activations; x86 builds with AVX2 use the kernels in iqk-quants-avx2.cpp when present.
// Data layouts follow ik_llama.cpp (MIT, Iwan Kawrakow); row-scaled types carry the row scale in front of the row,
// so vx always points at the start of a row.

#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "iqk-quants.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// dequantize one row of x (n elements, starting at the row start) into a thread-local buffer
template <typename Block>
const float * dequant_row(void (*to_float)(const Block *, float *, int64_t), const void * vx, int n) {
    thread_local std::vector<float> buf;
    if ((int) buf.size() < n) {
        buf.resize(n);
    }
    to_float((const Block *) vx, buf.data(), n);
    return buf.data();
}

float dot_q8_K(const float * x, const void * vy, int n) {
    const block_q8_K * y = (const block_q8_K *) vy;
    float sumf = 0.0f;
    for (int ib = 0; ib < n/QK_K; ++ib) {
        float sumb = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            sumb += x[ib*QK_K + j]*y[ib].qs[j];
        }
        sumf += y[ib].d*sumb;
    }
    return sumf;
}

template <typename Block>
void vec_dot_iqk_generic(void (*to_float)(const Block *, float *, int64_t), int n, float * s, const void * vx, const void * vy) {
    GGML_ASSERT(n % QK_K == 0);
    *s = dot_q8_K(dequant_row(to_float, vx, n), vy, n);
}

} // namespace

extern "C" {

//
// from_float: the reference quantizers (one row at a time for the row-scaled types)
//

void quantize_row_q6_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q6_0_ref(x, (block_q6_0 *) y, k);
}

#define IQK_FROM_FLOAT(T) \
    void quantize_row_##T(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) { \
        quantize_row_##T##_ref(x, (block_##T *) y, k); \
    }

IQK_FROM_FLOAT(iq2_k)
IQK_FROM_FLOAT(iq3_k)
IQK_FROM_FLOAT(iq4_k)
IQK_FROM_FLOAT(iq5_k)
IQK_FROM_FLOAT(iq6_k)
IQK_FROM_FLOAT(iq4_ks)
IQK_FROM_FLOAT(iq2_ks)
IQK_FROM_FLOAT(iq4_kss)
IQK_FROM_FLOAT(iq5_ks)
IQK_FROM_FLOAT(iq3_ks)
IQK_FROM_FLOAT(iq2_kl)
IQK_FROM_FLOAT(iq1_kt)
IQK_FROM_FLOAT(iq2_kt)
IQK_FROM_FLOAT(iq3_kt)
IQK_FROM_FLOAT(iq4_kt)

#undef IQK_FROM_FLOAT

//
// vec_dot
//

void ggml_vec_dot_q6_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(n % QK6_0 == 0);
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(nrc);

#if defined(__AVX2__) && defined(GGML_IQK_AVX2)
    if (iqk_vec_dot_q6_0_q8_0_avx2(n, s, vx, vy)) {
        return;
    }
#endif

    const block_q6_0 * x = (const block_q6_0 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;
    float sumf = 0.0f;
    for (int ib = 0; ib < n/QK6_0; ++ib) {
        int sumi = 0;
        for (int j = 0; j < QK6_0/2; ++j) {
            const uint8_t h = x[ib].qh[j%(QK6_0/4)] >> 4*(j/(QK6_0/4));
            const int x0 = ((x[ib].qs[j] & 0x0F) | ((h << 4) & 0x30)) - 32;
            const int x1 = ((x[ib].qs[j] >>   4) | ((h << 2) & 0x30)) - 32;
            sumi += x0*y[ib].qs[j] + x1*y[ib].qs[j + QK6_0/2];
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)*sumi;
    }
    *s = sumf;
}

#if defined(__AVX2__) && defined(GGML_IQK_AVX2)
#define IQK_VEC_DOT_AVX2(T) if (iqk_vec_dot_##T##_q8_K_avx2(n, s, vx, vy)) { return; }
#else
#define IQK_VEC_DOT_AVX2(T)
#endif

#define IQK_VEC_DOT(T) \
    void ggml_vec_dot_##T##_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) { \
        GGML_ASSERT(nrc == 1); \
        GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc); \
        IQK_VEC_DOT_AVX2(T) \
        vec_dot_iqk_generic<block_##T>(dequantize_row_##T, n, s, vx, vy); \
    }

IQK_VEC_DOT(iq2_k)
IQK_VEC_DOT(iq3_k)
IQK_VEC_DOT(iq4_k)
IQK_VEC_DOT(iq5_k)
IQK_VEC_DOT(iq6_k)
IQK_VEC_DOT(iq4_ks)
IQK_VEC_DOT(iq2_ks)
IQK_VEC_DOT(iq4_kss)
IQK_VEC_DOT(iq5_ks)
IQK_VEC_DOT(iq3_ks)
IQK_VEC_DOT(iq2_kl)
IQK_VEC_DOT(iq1_kt)
IQK_VEC_DOT(iq2_kt)
IQK_VEC_DOT(iq3_kt)
IQK_VEC_DOT(iq4_kt)

#undef IQK_VEC_DOT
#undef IQK_VEC_DOT_AVX2

} // extern "C"

extern "C" bool ggml_cpu_iqk_mul_mat_moe(enum ggml_type type, int n, size_t nb1, int ir0, int ir1,
        const void * const * as, int n_expert,
        const int32_t * ids, int n_tokens, int top_k, size_t ids_stride,
        const void * y, size_t y_stride,
        float * dst, size_t dst_stride_t, size_t dst_stride_k) {
#if defined(GGML_IQK_AVX2)
    return iqk_mul_mat_moe(type, n, nb1, ir0, ir1, as, n_expert, ids, n_tokens, top_k, ids_stride,
            y, y_stride, dst, dst_stride_t, dst_stride_k);
#else
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(nb1); GGML_UNUSED(ir0); GGML_UNUSED(ir1);
    GGML_UNUSED(as); GGML_UNUSED(n_expert); GGML_UNUSED(ids); GGML_UNUSED(n_tokens); GGML_UNUSED(top_k);
    GGML_UNUSED(ids_stride); GGML_UNUSED(y); GGML_UNUSED(y_stride); GGML_UNUSED(dst);
    GGML_UNUSED(dst_stride_t); GGML_UNUSED(dst_stride_k);
    return false;
#endif
}
