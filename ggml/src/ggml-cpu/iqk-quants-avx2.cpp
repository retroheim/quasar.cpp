// AVX2 kernels for the ik_llama.cpp quant types and for the k-quants used by CPU expert compute
//
// Ported from ik_llama.cpp iqk_mul_mat / iqk_gemm_* (MIT, Iwan Kawrakow). The structure follows ik: a quant block is
// unpacked once into int8 values (table lookups with pshufb) plus int16 sub-block scales, and is then dotted with the
// int8 activations of every requested column. Decoding once per (row, super-block) and reusing it across up to 16
// columns is what makes prefill and multi-token expert matmuls faster than one vec_dot per (row, column).
//
// All integer math is exact; only the per-super-block float accumulation order differs from the scalar path.

#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "iqk-quants.h"

#if defined(GGML_IQK_AVX2)

#include <immintrin.h>

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static_assert(QK_K == 256, "iqk AVX2 kernels assume QK_K == 256");

constexpr int k_max_cols = 16;

// one decoded super-block: 8 chunks of 32 int8 values, each with a pair of int16 scales (one per 16-value half,
// broadcast across that 128-bit lane), the super-block scale and, for the k-quants with mins, the 8 mins
struct decoded_sb {
    __m256i q[8];
    __m256i s[8];
    float   d;
    float   dmin;
    int16_t m[8];
};

inline __m256i scale_pair(int s_lo, int s_hi) {
    return _mm256_set_m128i(_mm_set1_epi16((int16_t) s_hi), _mm_set1_epi16((int16_t) s_lo));
}

inline __m256i lane_tables(const __m128i & lo, const __m128i & hi) {
    return _mm256_set_m128i(hi, lo);
}

inline float hsum_f32(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// 16-byte padded lookup tables built once from the ggml-common value tables
struct iqk_tables {
    __m128i t2[2];     // iq2nl (4 used entries) for both shifts
    __m128i t3[2];     // iq3nl (8 used entries)
    __m128i t4[2];     // iq4k
    __m128i t5[2][2];  // iq5nl [shift][low/high 16]
    __m128i t6[2][4];  // iq6nl [shift][quarter]
    __m128i t4nl;      // kvalues_iq4nl (IQ4_XS)
    __m128i kl_lo[2];  // iq2kl value pairs, first value of the pair  [index < 16, index >= 16]
    __m128i kl_hi[2];  // iq2kl value pairs, second value of the pair

    iqk_tables() {
        int8_t buf[16];
        for (int k = 0; k < 2; ++k) {
            std::memset(buf, 0, sizeof(buf));
            std::memcpy(buf, iq2nl_values + 4*k, 4);
            t2[k] = _mm_loadu_si128((const __m128i *) buf);
            std::memset(buf, 0, sizeof(buf));
            std::memcpy(buf, iq3nl_values + 8*k, 8);
            t3[k] = _mm_loadu_si128((const __m128i *) buf);
            t4[k] = _mm_loadu_si128((const __m128i *) (iq4k_values + 16*k));
            for (int h = 0; h < 2; ++h) {
                t5[k][h] = _mm_loadu_si128((const __m128i *) (iq5nl_values + 32*k + 16*h));
            }
            for (int q = 0; q < 4; ++q) {
                t6[k][q] = _mm_loadu_si128((const __m128i *) (iq6nl_values + 64*k + 16*q));
            }
        }
        t4nl = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
        for (int h = 0; h < 2; ++h) {
            int8_t lo[16], hi[16];
            for (int j = 0; j < 16; ++j) {
                lo[j] = (int8_t) (iq2kl_values[16*h + j] & 0xff);
                hi[j] = (int8_t) (iq2kl_values[16*h + j] >> 8);
            }
            kl_lo[h] = _mm_loadu_si128((const __m128i *) lo);
            kl_hi[h] = _mm_loadu_si128((const __m128i *) hi);
        }
    }
};

const iqk_tables & tables() {
    static const iqk_tables t;
    return t;
}

inline __m256i mask_bits(__m256i v, __m256i bit) {
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}

//
// decoders: one per type. Row-scaled types read the row scale in front of the row once (row_d).
//

struct dec_iq2_k {
    using block = block_iq2_k;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m3 = _mm256_set1_epi8(3);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        const uint16_t extra = b->extra;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const __m256i v   = _mm256_loadu_si256((const __m256i *) (b->qs + 32*(ib32/4)));
            const __m256i idx = _mm256_and_si256(_mm256_srli_epi16(v, 2*(ib32%4)), m3);
            const __m256i tbl = lane_tables(T.t2[(extra >> (2*ib32+0)) & 1], T.t2[(extra >> (2*ib32+1)) & 1]);
            o.q[ib32] = _mm256_shuffle_epi8(tbl, idx);
            o.s[ib32] = scale_pair((b->scales[ib32] & 0xf) - 8, (b->scales[ib32] >> 4) - 8);
        }
    }
};

struct dec_iq2_ks {
    using block = block_iq2_ks;
    static constexpr size_t meta = sizeof(ggml_half);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { return GGML_CPU_FP16_TO_FP32(*(const ggml_half *) row); }
    static void decode(const block * b, float rd, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m3 = _mm256_set1_epi8(3);
        o.d = rd;
        const uint16_t extra = b->extra;
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*(ib64/2)));
            const int shift = 4*(ib64%2);
            const int ls1 = ((b->scales[ib64] & 0xf) | (((extra >> (8 + 2*ib64)) & 1) << 4)) - 16;
            const int ls2 = ((b->scales[ib64] >>  4) | (((extra >> (9 + 2*ib64)) & 1) << 4)) - 16;
            const __m128i t1 = T.t2[(extra >> (2*ib64+0)) & 1];
            const __m128i t2 = T.t2[(extra >> (2*ib64+1)) & 1];
            o.q[2*ib64+0] = _mm256_shuffle_epi8(lane_tables(t1, t1), _mm256_and_si256(_mm256_srli_epi16(v, shift+0), m3));
            o.q[2*ib64+1] = _mm256_shuffle_epi8(lane_tables(t2, t2), _mm256_and_si256(_mm256_srli_epi16(v, shift+2), m3));
            o.s[2*ib64+0] = scale_pair(ls1, ls1);
            o.s[2*ib64+1] = scale_pair(ls2, ls2);
        }
    }
};

struct dec_iq2_kl {
    using block = block_iq2_kl;
    static constexpr size_t meta = sizeof(ggml_half);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { return GGML_CPU_FP16_TO_FP32(*(const ggml_half *) row); }
    // 5-bit index -> pair of int8 values: look up the first and second value of the pair separately (two 16-entry
    // halves selected by the high bit), then interleave them back into element order
    static inline __m256i pairs(const iqk_tables & T, __m128i idx, __m128i hmask) {
        const __m128i lo = _mm_blendv_epi8(_mm_shuffle_epi8(T.kl_lo[0], idx), _mm_shuffle_epi8(T.kl_lo[1], idx), hmask);
        const __m128i hi = _mm_blendv_epi8(_mm_shuffle_epi8(T.kl_hi[0], idx), _mm_shuffle_epi8(T.kl_hi[1], idx), hmask);
        return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
    }
    static void decode(const block * b, float rd, decoded_sb & o) {
        const auto & T = tables();
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m128i m1 = _mm_set1_epi8(1);
        o.d = rd;
        const __m128i h = _mm_loadu_si128((const __m128i *) b->qh);
        const uint16_t sh = b->scales_h;
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m128i q16 = _mm_loadu_si128((const __m128i *) (b->qs + 16*ib64));
            const __m128i hm1 = _mm_cmpeq_epi8(_mm_and_si128(_mm_srli_epi16(h, 2*ib64 + 0), m1), m1);
            const __m128i hm2 = _mm_cmpeq_epi8(_mm_and_si128(_mm_srli_epi16(h, 2*ib64 + 1), m1), m1);
            o.q[2*ib64+0] = pairs(T, _mm_and_si128(q16, m4), hm1);
            o.q[2*ib64+1] = pairs(T, _mm_and_si128(_mm_srli_epi16(q16, 4), m4), hm2);
            const int ls1 = int(((b->scales_l[(2*ib64+0)%4] >> 4*(ib64/2)) & 0xf) | (((sh >> (4*ib64+0)) & 3) << 4)) - 32;
            const int ls2 = int(((b->scales_l[(2*ib64+1)%4] >> 4*(ib64/2)) & 0xf) | (((sh >> (4*ib64+2)) & 3) << 4)) - 32;
            o.s[2*ib64+0] = scale_pair(ls1, ls1);
            o.s[2*ib64+1] = scale_pair(ls2, ls2);
        }
    }
};

struct dec_iq3_k {
    using block = block_iq3_k;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m3 = _mm256_set1_epi8(3);
        const __m256i m1 = _mm256_set1_epi8(1);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        const uint16_t extra = b->extra;
        const uint16_t sh    = b->scales_h;
        const __m256i h = _mm256_loadu_si256((const __m256i *) b->qh);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const __m256i v  = _mm256_loadu_si256((const __m256i *) (b->qs + 32*(ib32/4)));
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(v, 2*(ib32%4)), m3);
            const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, ib32), m1), 2);
            const __m256i tbl = lane_tables(T.t3[(extra >> (2*ib32+0)) & 1], T.t3[(extra >> (2*ib32+1)) & 1]);
            o.q[ib32] = _mm256_shuffle_epi8(tbl, _mm256_or_si256(lo, hb));
            const int s1 = (2*(b->scales_l[ib32] & 0xf) + 1) * ((sh >> (2*ib32+0)) & 1 ? -1 : 1);
            const int s2 = (2*(b->scales_l[ib32] >>  4) + 1) * ((sh >> (2*ib32+1)) & 1 ? -1 : 1);
            o.s[ib32] = scale_pair(s1, s2);
        }
    }
};

struct dec_iq3_ks {
    using block = block_iq3_ks;
    static constexpr size_t meta = sizeof(ggml_half);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { return GGML_CPU_FP16_TO_FP32(*(const ggml_half *) row); }
    static void decode(const block * b, float rd, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m3 = _mm256_set1_epi8(3);
        const __m256i m1 = _mm256_set1_epi8(1);
        o.d = rd;
        const uint16_t extra = b->extra;
        int ls[8];
        for (int j = 0; j < 4; ++j) {
            ls[j+0] = ((b->scales[j] & 0xf) | (((extra >> (j+0)) & 1) << 4)) - 16;
            ls[j+4] = ((b->scales[j] >>  4) | (((extra >> (j+4)) & 1) << 4)) - 16;
        }
        const __m256i h = _mm256_loadu_si256((const __m256i *) b->qh);
        for (int i128 = 0; i128 < 2; ++i128) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*i128));
            for (int ib = 0; ib < 4; ++ib) {
                const int g = 4*i128 + ib;
                const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(v, 2*ib), m3);
                const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, g), m1), 2);
                const __m128i t  = T.t3[(extra >> (8 + g)) & 1];
                o.q[g] = _mm256_shuffle_epi8(lane_tables(t, t), _mm256_or_si256(lo, hb));
                o.s[g] = scale_pair(ls[g], ls[g]);
            }
        }
    }
};

struct dec_iq4_k {
    using block = block_iq4_k;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m128i m4 = _mm_set1_epi8(0xf);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        const uint16_t extra = b->extra;
        for (int ib = 0; ib < 8; ++ib) {
            const __m128i q16 = _mm_loadu_si128((const __m128i *) (b->qs + 16*ib));
            const __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), m4), _mm_and_si128(q16, m4));
            const __m256i tbl = lane_tables(T.t4[(extra >> (2*ib+0)) & 1], T.t4[(extra >> (2*ib+1)) & 1]);
            o.q[ib] = _mm256_shuffle_epi8(tbl, idx);
            const uint8_t sh = b->scales_h[ib/2] >> 4*(ib%2);
            const int s1 = ((b->scales_l[ib] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int s2 = ((b->scales_l[ib] >>  4) | ((sh << 2) & 0x30)) - 32;
            o.s[ib] = scale_pair(s1, s2);
        }
    }
};

inline void decode_iq4_ks_like(const uint8_t * qs16 /* 8 x 16 bytes */, const uint8_t * scales, float rd, decoded_sb & o) {
    const auto & T = tables();
    const __m128i m4 = _mm_set1_epi8(0xf);
    o.d = rd;
    for (int ib = 0; ib < 8; ++ib) {
        const __m128i q16 = _mm_loadu_si128((const __m128i *) (qs16 + 16*ib));
        const __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), m4), _mm_and_si128(q16, m4));
        const __m128i t   = T.t4[scales[ib] & 1];
        o.q[ib] = _mm256_shuffle_epi8(lane_tables(t, t), idx);
        const int ls = int(scales[ib] & 254) - 127;
        o.s[ib] = scale_pair(ls, ls);
    }
}

struct dec_iq4_ks {
    using block = block_iq4_ks;
    static constexpr size_t meta = sizeof(float);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { float d; std::memcpy(&d, row, sizeof(d)); return d; }
    static void decode(const block * b, float rd, decoded_sb & o) {
        decode_iq4_ks_like(b->qs, b->scales, rd, o);
    }
};

struct dec_iq4_kss {
    using block = block_iq4_kss;
    static constexpr size_t meta = sizeof(float);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { float d; std::memcpy(&d, row, sizeof(d)); return d; }
    static void decode(const block * b, float rd, decoded_sb & o) {
        alignas(16) uint8_t qs[QK_K/2];
        uint8_t scales[8];
        const uint16_t * q = (const uint16_t *) b->qs;
        const __m128i mfe = _mm_set1_epi16((int16_t) 0xfffe);
        for (int ib = 0; ib < 8; ++ib) {
            __m128i v = _mm_loadu_si128((const __m128i *) (q + 8*ib));
            __m128i a = _mm_and_si128(v, mfe);
            a = _mm_xor_si128(a, _mm_srli_epi16(a, 1));
            _mm_store_si128((__m128i *) (qs + 16*ib), a);
            int ls = 0;
            for (int k = 0; k < 8; ++k) {
                ls |= (q[8*ib + k] & 1) << k;
            }
            scales[ib] = (uint8_t) ls;
        }
        decode_iq4_ks_like(qs, scales, rd, o);
    }
};

struct dec_iq5_k {
    using block = block_iq5_k;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m4 = _mm256_set1_epi8(0xf);
        const __m256i m1 = _mm256_set1_epi8(1);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        const uint16_t extra = b->extra;
        const __m256i h = _mm256_loadu_si256((const __m256i *) b->qh);
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*ib64));
            const int shift = 2*ib64;
            for (int half = 0; half < 2; ++half) {
                const __m256i lo = half == 0 ? _mm256_and_si256(v, m4) : _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                const __m256i hm = mask_bits(_mm256_srli_epi16(h, shift + half), m1);
                const int e0 = (extra >> (4*ib64 + 2*half + 0)) & 1;
                const int e1 = (extra >> (4*ib64 + 2*half + 1)) & 1;
                const __m256i tlo = lane_tables(T.t5[e0][0], T.t5[e1][0]);
                const __m256i thi = lane_tables(T.t5[e0][1], T.t5[e1][1]);
                o.q[2*ib64 + half] = _mm256_blendv_epi8(_mm256_shuffle_epi8(tlo, lo), _mm256_shuffle_epi8(thi, lo), hm);
            }
            const uint8_t * sl = b->scales_l + 2*ib64;
            const uint8_t   sh = b->scales_h[ib64];
            o.s[2*ib64+0] = scale_pair(((sl[0] & 0xf) | ((sh << 4) & 0x30)) - 32, ((sl[0] >> 4) | ((sh << 2) & 0x30)) - 32);
            o.s[2*ib64+1] = scale_pair(((sl[1] & 0xf) | ((sh >> 0) & 0x30)) - 32, ((sl[1] >> 4) | ((sh >> 2) & 0x30)) - 32);
        }
    }
};

struct dec_iq5_ks {
    using block = block_iq5_ks;
    static constexpr size_t meta = sizeof(float);
    static constexpr bool has_min = false;
    static float row_d(const char * row) { float d; std::memcpy(&d, row, sizeof(d)); return d; }
    static void decode(const block * b, float rd, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m4 = _mm256_set1_epi8(0xf);
        const __m256i m1 = _mm256_set1_epi8(1);
        o.d = rd;
        const __m256i h = _mm256_loadu_si256((const __m256i *) b->qh);
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*ib64));
            for (int half = 0; half < 2; ++half) {
                const uint8_t s = b->scales[2*ib64 + half];
                const __m256i lo = half == 0 ? _mm256_and_si256(v, m4) : _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                const __m256i hm = mask_bits(_mm256_srli_epi16(h, 2*ib64 + half), m1);
                const __m256i tlo = lane_tables(T.t5[s & 1][0], T.t5[s & 1][0]);
                const __m256i thi = lane_tables(T.t5[s & 1][1], T.t5[s & 1][1]);
                o.q[2*ib64 + half] = _mm256_blendv_epi8(_mm256_shuffle_epi8(tlo, lo), _mm256_shuffle_epi8(thi, lo), hm);
                const int ls = int(s & 254) - 127;
                o.s[2*ib64 + half] = scale_pair(ls, ls);
            }
        }
    }
};

struct dec_iq6_k {
    using block = block_iq6_k;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m256i m4 = _mm256_set1_epi8(0xf);
        const __m256i b1 = _mm256_set1_epi8(1);
        const __m256i b2 = _mm256_set1_epi8(2);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        const uint16_t extra = b->extra;
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*ib64));
            const __m256i h = _mm256_loadu_si256((const __m256i *) (b->qh + 32*(ib64/2)));
            const int shift = 4*(ib64%2);
            for (int half = 0; half < 2; ++half) {
                const __m256i lo = half == 0 ? _mm256_and_si256(v, m4) : _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                const __m256i hh = _mm256_srli_epi16(h, shift + 2*half);
                const __m256i k0 = mask_bits(hh, b1);
                const __m256i k1 = mask_bits(hh, b2);
                const int e0 = (extra >> (4*ib64 + 2*half + 0)) & 1;
                const int e1 = (extra >> (4*ib64 + 2*half + 1)) & 1;
                const __m256i p0 = _mm256_shuffle_epi8(lane_tables(T.t6[e0][0], T.t6[e1][0]), lo);
                const __m256i p1 = _mm256_shuffle_epi8(lane_tables(T.t6[e0][1], T.t6[e1][1]), lo);
                const __m256i p2 = _mm256_shuffle_epi8(lane_tables(T.t6[e0][2], T.t6[e1][2]), lo);
                const __m256i p3 = _mm256_shuffle_epi8(lane_tables(T.t6[e0][3], T.t6[e1][3]), lo);
                const __m256i v01 = _mm256_blendv_epi8(p0, p1, k0);
                const __m256i v23 = _mm256_blendv_epi8(p2, p3, k0);
                o.q[2*ib64 + half] = _mm256_blendv_epi8(v01, v23, k1);
            }
            const int8_t * sl = b->scales + 4*ib64;
            o.s[2*ib64+0] = scale_pair(sl[0], sl[1]);
            o.s[2*ib64+1] = scale_pair(sl[2], sl[3]);
        }
    }
};

//
// k-quants / IQ4_XS (upstream types), used for multi-column tiles where they beat the per-column vec_dot
//

inline void get_scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

struct dec_q4_K {
    using block = block_q4_K;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = true;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const __m256i m4 = _mm256_set1_epi8(0xf);
        ggml_half dm[2];
        std::memcpy(dm, b, sizeof(dm)); // d, dmin lead the block (union naming differs between C and C++)
        o.d    = GGML_CPU_FP16_TO_FP32(dm[0]);
        o.dmin = GGML_CPU_FP16_TO_FP32(dm[1]);
        for (int j = 0; j < 4; ++j) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*j));
            int sc, m;
            get_scale_min_k4(2*j+0, b->scales, sc, m);
            o.q[2*j+0] = _mm256_and_si256(v, m4);
            o.s[2*j+0] = scale_pair(sc, sc);
            o.m[2*j+0] = (int16_t) m;
            get_scale_min_k4(2*j+1, b->scales, sc, m);
            o.q[2*j+1] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            o.s[2*j+1] = scale_pair(sc, sc);
            o.m[2*j+1] = (int16_t) m;
        }
    }
};

struct dec_q5_K {
    using block = block_q5_K;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = true;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const __m256i m4  = _mm256_set1_epi8(0xf);
        const __m256i m1  = _mm256_set1_epi8(1);
        ggml_half dm[2];
        std::memcpy(dm, b, sizeof(dm)); // d, dmin lead the block (union naming differs between C and C++)
        o.d    = GGML_CPU_FP16_TO_FP32(dm[0]);
        o.dmin = GGML_CPU_FP16_TO_FP32(dm[1]);
        const __m256i h = _mm256_loadu_si256((const __m256i *) b->qh);
        for (int j = 0; j < 4; ++j) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (b->qs + 32*j));
            for (int half = 0; half < 2; ++half) {
                const __m256i lo = half == 0 ? _mm256_and_si256(v, m4) : _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2*j + half), m1), 4);
                int sc, m;
                get_scale_min_k4(2*j + half, b->scales, sc, m);
                o.q[2*j + half] = _mm256_or_si256(lo, hb);
                o.s[2*j + half] = scale_pair(sc, sc);
                o.m[2*j + half] = (int16_t) m;
            }
        }
    }
};

struct dec_q6_K {
    using block = block_q6_K;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const __m256i m4  = _mm256_set1_epi8(0xf);
        const __m256i m3  = _mm256_set1_epi8(3);
        const __m256i m32 = _mm256_set1_epi8(32);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        for (int n = 0; n < 2; ++n) {
            const uint8_t * ql = b->ql + 64*n;
            const int8_t  * sc = b->scales + 8*n;
            const __m256i l0 = _mm256_loadu_si256((const __m256i *) (ql +  0));
            const __m256i l1 = _mm256_loadu_si256((const __m256i *) (ql + 32));
            const __m256i h  = _mm256_loadu_si256((const __m256i *) (b->qh + 32*n));
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(h, m3), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4);
            const __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4);
            const __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4);
            o.q[4*n+0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l0, m4), h0), m32);
            o.q[4*n+1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l1, m4), h1), m32);
            o.q[4*n+2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), h2), m32);
            o.q[4*n+3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), h3), m32);
            o.s[4*n+0] = scale_pair(sc[0], sc[1]);
            o.s[4*n+1] = scale_pair(sc[2], sc[3]);
            o.s[4*n+2] = scale_pair(sc[4], sc[5]);
            o.s[4*n+3] = scale_pair(sc[6], sc[7]);
        }
    }
};

struct dec_iq4_xs {
    using block = block_iq4_xs;
    static constexpr size_t meta = 0;
    static constexpr bool has_min = false;
    static float row_d(const char *) { return 1.0f; }
    static void decode(const block * b, float, decoded_sb & o) {
        const auto & T = tables();
        const __m128i m4 = _mm_set1_epi8(0xf);
        const __m256i tbl = lane_tables(T.t4nl, T.t4nl);
        o.d = GGML_CPU_FP16_TO_FP32(b->d);
        for (int ib = 0; ib < 8; ++ib) {
            const __m128i q16 = _mm_loadu_si128((const __m128i *) (b->qs + 16*ib));
            const __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q16, 4), m4), _mm_and_si128(q16, m4));
            o.q[ib] = _mm256_shuffle_epi8(tbl, idx);
            const int ls = (((b->scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((b->scales_h >> 2*ib) & 3) << 4)) - 32;
            o.s[ib] = scale_pair(ls, ls);
        }
    }
};

//
// dot of one decoded super-block with one Q8_K block: sum_k scale_k * <q_k, y_k> (exact int32)
//

inline __m256i sb_dot(const decoded_sb & x, const int8_t * yq) {
    __m256i acc = _mm256_setzero_si256();
    for (int k = 0; k < 8; ++k) {
        const __m256i y  = _mm256_loadu_si256((const __m256i *) (yq + 32*k));
        const __m256i ax = _mm256_sign_epi8(x.q[k], x.q[k]);
        const __m256i sy = _mm256_sign_epi8(y, x.q[k]);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), x.s[k]));
    }
    return acc;
}

inline int sb_min_dot(const decoded_sb & x, const int16_t * bsums) {
    int s = 0;
    for (int g = 0; g < 8; ++g) {
        s += x.m[g] * (bsums[2*g] + bsums[2*g+1]);
    }
    return s;
}

// x: first row of the tile (rows of bx bytes), y[c]: Q8_K activations of column c, dst[c][r]: output
template <typename Dec>
void mul_mat_tile(int n, const char * x, size_t bx, int nrows, int ncols, const void * const * y, float * const * dst) {
    using block = typename Dec::block;
    const int nb = n / QK_K;
    decoded_sb sb;
    __m256 accf[k_max_cols];
    float  accm[k_max_cols];
    for (int r = 0; r < nrows; ++r) {
        const char  * row = x + r*bx;
        const float   rd  = Dec::row_d(row);
        const block * xb  = (const block *) (row + Dec::meta);
        for (int c = 0; c < ncols; ++c) {
            accf[c] = _mm256_setzero_ps();
            accm[c] = 0.0f;
        }
        for (int ib = 0; ib < nb; ++ib) {
            Dec::decode(xb + ib, rd, sb);
            for (int c = 0; c < ncols; ++c) {
                const block_q8_K * yb = (const block_q8_K *) y[c] + ib;
                const __m256i sumi = sb_dot(sb, yb->qs);
                accf[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(sb.d*yb->d), accf[c]);
                if constexpr (Dec::has_min) {
                    accm[c] += sb.dmin*yb->d*(float) sb_min_dot(sb, yb->bsums);
                }
            }
        }
        for (int c = 0; c < ncols; ++c) {
            dst[c][r] = hsum_f32(accf[c]) - accm[c];
        }
    }
}

//
// Q6_0 (32-value blocks) with Q8_0 activations
//

inline __m256i decode_q6_0(const block_q6_0 * b) {
    const __m128i m4  = _mm_set1_epi8(0xf);
    const __m128i m30 = _mm_set1_epi8(0x30);
    const __m128i q16 = _mm_loadu_si128((const __m128i *) b->qs);
    const __m128i h8  = _mm_loadl_epi64((const __m128i *) b->qh);
    const __m128i h   = _mm_unpacklo_epi64(h8, _mm_srli_epi16(h8, 4)); // h[j] = qh[j%8] >> 4*(j/8) (low nibble valid)
    const __m128i lo  = _mm_or_si128(_mm_and_si128(q16, m4), _mm_and_si128(_mm_slli_epi16(h, 4), m30));
    const __m128i hi  = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q16, 4), m4), _mm_and_si128(_mm_slli_epi16(h, 2), m30));
    return _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(32));
}

void mul_mat_tile_q6_0(int n, const char * x, size_t bx, int nrows, int ncols, const void * const * y, float * const * dst) {
    const int nb = n / QK6_0;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 accf[k_max_cols];
    for (int r = 0; r < nrows; ++r) {
        const block_q6_0 * xb = (const block_q6_0 *) (x + r*bx);
        for (int c = 0; c < ncols; ++c) {
            accf[c] = _mm256_setzero_ps();
        }
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i q  = decode_q6_0(xb + ib);
            const __m256i aq = _mm256_sign_epi8(q, q);
            const float   dx = GGML_CPU_FP16_TO_FP32(xb[ib].d);
            for (int c = 0; c < ncols; ++c) {
                const block_q8_0 * yb = (const block_q8_0 *) y[c] + ib;
                const __m256i yv = _mm256_loadu_si256((const __m256i *) yb->qs);
                const __m256i sumi = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(yv, q)), ones);
                accf[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(dx*GGML_CPU_FP16_TO_FP32(yb->d)), accf[c]);
            }
        }
        for (int c = 0; c < ncols; ++c) {
            dst[c][r] = hsum_f32(accf[c]);
        }
    }
}

using tile_fn = void (*)(int, const char *, size_t, int, int, const void * const *, float * const *);

struct tile_entry {
    tile_fn fn;
    int     min_cols; // use the tile path only from this many columns (the per-column vec_dot is faster below)
};

tile_entry get_tile(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q6_0:    return { mul_mat_tile_q6_0,            1 };
        case GGML_TYPE_IQ2_K:   return { mul_mat_tile<dec_iq2_k>,     1 };
        case GGML_TYPE_IQ3_K:   return { mul_mat_tile<dec_iq3_k>,     1 };
        case GGML_TYPE_IQ4_K:   return { mul_mat_tile<dec_iq4_k>,     1 };
        case GGML_TYPE_IQ5_K:   return { mul_mat_tile<dec_iq5_k>,     1 };
        case GGML_TYPE_IQ6_K:   return { mul_mat_tile<dec_iq6_k>,     1 };
        case GGML_TYPE_IQ4_KS:  return { mul_mat_tile<dec_iq4_ks>,    1 };
        case GGML_TYPE_IQ2_KS:  return { mul_mat_tile<dec_iq2_ks>,    1 };
        case GGML_TYPE_IQ4_KSS: return { mul_mat_tile<dec_iq4_kss>,   1 };
        case GGML_TYPE_IQ5_KS:  return { mul_mat_tile<dec_iq5_ks>,    1 };
        case GGML_TYPE_IQ3_KS:  return { mul_mat_tile<dec_iq3_ks>,    1 };
        case GGML_TYPE_IQ2_KL:  return { mul_mat_tile<dec_iq2_kl>,    1 };
        case GGML_TYPE_Q4_K:    return { mul_mat_tile<dec_q4_K>,      IQK_MIN_COLS_Q4_K };   // see iqk-quants.h
        case GGML_TYPE_Q5_K:    return { mul_mat_tile<dec_q5_K>,      IQK_MIN_COLS_Q5_K };
        case GGML_TYPE_Q6_K:    return { mul_mat_tile<dec_q6_K>,      IQK_MIN_COLS_Q6_K };
        case GGML_TYPE_IQ4_XS:  return { mul_mat_tile<dec_iq4_xs>,    IQK_MIN_COLS_IQ4_XS };
        default:                return { nullptr, 0 };
    }
}

bool vec_dot_1(enum ggml_type type, int n, float * s, const void * vx, const void * vy) {
    const tile_entry t = get_tile(type);
    if (!t.fn) {
        return false;
    }
    const void * ys[1] = { vy };
    float * ds[1] = { s };
    t.fn(n, (const char *) vx, 0, 1, 1, ys, ds);
    return true;
}

} // namespace

extern "C" {

bool iqk_mul_mat_supported(enum ggml_type type, int ncols) {
    // GGML_CPU_IQK=0 turns the tile kernels off (A/B against the upstream vec_dot paths)
    static const bool disabled = [] {
        const char * env = getenv("GGML_CPU_IQK");
        return env != nullptr && env[0] == '0';
    }();
    if (disabled) {
        return false;
    }
    const tile_entry t = get_tile(type);
    return t.fn != nullptr && ncols >= t.min_cols;
}

bool iqk_mul_mat_tile(enum ggml_type type, int n, const void * x, size_t bx, int nrows, int ncols,
        const void * const * y, float * const * dst) {
    const tile_entry t = get_tile(type);
    if (!t.fn) {
        return false;
    }
    for (int c0 = 0; c0 < ncols; c0 += k_max_cols) {
        const int nc = ncols - c0 < k_max_cols ? ncols - c0 : k_max_cols;
        t.fn(n, (const char *) x, bx, nrows, nc, y + c0, dst + c0);
    }
    return true;
}

bool iqk_vec_dot_q6_0_q8_0_avx2(int n, float * s, const void * vx, const void * vy) {
    return vec_dot_1(GGML_TYPE_Q6_0, n, s, vx, vy);
}

#define IQK_VEC_DOT_AVX2_DEF(T, TYPE) \
    bool iqk_vec_dot_##T##_q8_K_avx2(int n, float * s, const void * vx, const void * vy) { \
        return vec_dot_1(TYPE, n, s, vx, vy); \
    }

IQK_VEC_DOT_AVX2_DEF(iq2_k,   GGML_TYPE_IQ2_K)
IQK_VEC_DOT_AVX2_DEF(iq3_k,   GGML_TYPE_IQ3_K)
IQK_VEC_DOT_AVX2_DEF(iq4_k,   GGML_TYPE_IQ4_K)
IQK_VEC_DOT_AVX2_DEF(iq5_k,   GGML_TYPE_IQ5_K)
IQK_VEC_DOT_AVX2_DEF(iq6_k,   GGML_TYPE_IQ6_K)
IQK_VEC_DOT_AVX2_DEF(iq4_ks,  GGML_TYPE_IQ4_KS)
IQK_VEC_DOT_AVX2_DEF(iq2_ks,  GGML_TYPE_IQ2_KS)
IQK_VEC_DOT_AVX2_DEF(iq4_kss, GGML_TYPE_IQ4_KSS)
IQK_VEC_DOT_AVX2_DEF(iq5_ks,  GGML_TYPE_IQ5_KS)
IQK_VEC_DOT_AVX2_DEF(iq3_ks,  GGML_TYPE_IQ3_KS)
IQK_VEC_DOT_AVX2_DEF(iq2_kl,  GGML_TYPE_IQ2_KL)

#undef IQK_VEC_DOT_AVX2_DEF

bool iqk_mul_mat_moe(enum ggml_type type, int n, size_t nb1, int ir0, int ir1,
        const void * const * as, int n_expert,
        const int32_t * ids, int n_tokens, int top_k, size_t ids_stride,
        const void * y, size_t y_stride,
        float * dst, size_t dst_stride_t, size_t dst_stride_k) {
    const tile_entry t = get_tile(type);
    if (!t.fn || ir0 >= ir1) {
        return t.fn != nullptr;
    }
    // bucket (token, slot) pairs per expert so each expert row tile is decoded once per group of up to 16 tokens
    std::vector<int> count(n_expert + 1, 0);
    for (int it = 0; it < n_tokens; ++it) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[it*ids_stride + k];
            if (e >= 0 && e < n_expert && as[e]) {
                count[e + 1]++;
            }
        }
    }
    for (int e = 0; e < n_expert; ++e) {
        count[e + 1] += count[e];
    }
    std::vector<int> fill(count.begin(), count.end() - 1);
    std::vector<int> pairs(count[n_expert]);
    for (int it = 0; it < n_tokens; ++it) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[it*ids_stride + k];
            if (e >= 0 && e < n_expert && as[e]) {
                pairs[fill[e]++] = it*top_k + k;
            }
        }
    }
    const void * ys[k_max_cols];
    float      * ds[k_max_cols];
    constexpr int row_tile = 16;
    for (int e = 0; e < n_expert; ++e) {
        const int p0 = count[e];
        const int p1 = count[e + 1];
        for (int pc = p0; pc < p1; pc += k_max_cols) {
            const int nc = p1 - pc < k_max_cols ? p1 - pc : k_max_cols;
            for (int ir = ir0; ir < ir1; ir += row_tile) {
                const int nr = ir1 - ir < row_tile ? ir1 - ir : row_tile;
                for (int c = 0; c < nc; ++c) {
                    const int pair = pairs[pc + c];
                    const int it = pair / top_k;
                    const int k  = pair % top_k;
                    ys[c] = (const char *) y + it*y_stride;
                    ds[c] = (float *) ((char *) dst + it*dst_stride_t + k*dst_stride_k) + ir;
                }
                t.fn(n, (const char *) as[e] + ir*nb1, nb1, nr, nc, ys, ds);
            }
        }
    }
    return true;
}

} // extern "C"

#endif // GGML_IQK_AVX2
