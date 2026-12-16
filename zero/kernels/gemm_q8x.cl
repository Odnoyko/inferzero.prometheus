// The dense prompt GEMM for Q8_0 matrices on 8-lane XMX (Alchemist; ARC_Q8_XMX=1): the results of gemm.cl's DP4a
// kernel (QTYPE 8) bit for bit. Q8_0 keeps one f32 scale per 32 weights and the activations one per 32 (ACT32) or per
// 256 values, so only a 32-value dot product is one integer sum: a DPAS gives that sum for 8 tokens x 8 columns, and
// the float steps after it are gemm.cl's, in its order (per superblock and 64-value chunk the upper 32 values, then
// the lower ones, each sum times (activation scale * weight scale) in one fma).
// A sub-group (lane = column) holds 16 tokens x 32 columns. Weights: the repacked layout, 16 words per 64 values for
// each of 16 columns; a block read of 8 words gives lane l four words of columns l (even components) and 8 + l (odd).
// Activations: a block read of 2 words a row gives lane l values 4l..4l+3 of each half of the 64-value chunk.
// Grid: (8 * N / 32, M / 16), work-group 8 x 1.
#define SG 8
#define NG 2    // 16-column groups a sub-group
#define NH 4    // halves of 8 columns (2 a group)
#define TM 16   // tokens

#define EVEN(a, b) (int8)(as_int(a.s0), as_int(a.s2), as_int(a.s4), as_int(a.s6), as_int(b.s0), as_int(b.s2), as_int(b.s4), as_int(b.s6))
#define ODD(a, b) (int8)(as_int(a.s1), as_int(a.s3), as_int(a.s5), as_int(a.s7), as_int(b.s1), as_int(b.s3), as_int(b.s5), as_int(b.s7))

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q8x(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq, __global const float* restrict asc,
                       __global float* restrict C, int M, int N, int K, int ldc, int c_off, int accumulate,
                       int s_begin, int s_end) {
  const int g0 = (int)(get_global_id(0) / SG) * NG, m0 = (int)get_global_id(1) * TM, nsb = K / 256;
  float res[TM][NH];
#pragma unroll
  for (int m = 0; m < TM; ++m)
#pragma unroll
    for (int h = 0; h < NH; ++h) res[m][h] = 0.0f;

  for (int s = s_begin; s < s_end; ++s) {
    float d[8][NH];  // weight scales: 32-block, half
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      __global const uint* hp = wh + ((size_t)(g0 + g) * nsb + s) * (8 * 16);
      const uint8 a = intel_sub_group_block_read8(hp), b = intel_sub_group_block_read8(hp + 64);
      d[0][2 * g] = as_float(a.s0); d[0][2 * g + 1] = as_float(a.s1); d[1][2 * g] = as_float(a.s2); d[1][2 * g + 1] = as_float(a.s3);
      d[2][2 * g] = as_float(a.s4); d[2][2 * g + 1] = as_float(a.s5); d[3][2 * g] = as_float(a.s6); d[3][2 * g + 1] = as_float(a.s7);
      d[4][2 * g] = as_float(b.s0); d[4][2 * g + 1] = as_float(b.s1); d[5][2 * g] = as_float(b.s2); d[5][2 * g + 1] = as_float(b.s3);
      d[6][2 * g] = as_float(b.s4); d[6][2 * g + 1] = as_float(b.s5); d[7][2 * g] = as_float(b.s6); d[7][2 * g + 1] = as_float(b.s7);
    }
#ifndef ACT32
    float isum[TM][NH];
#pragma unroll
    for (int m = 0; m < TM; ++m)
#pragma unroll
      for (int h = 0; h < NH; ++h) isum[m][h] = 0.0f;
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int8 lo[NH], hi[NH];
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        __global const uint* dp = wq + (((size_t)(g0 + g) * nsb + s) * 4 + j) * 256;
        const uint8 r0 = intel_sub_group_block_read8(dp), r1 = intel_sub_group_block_read8(dp + 64);
        const uint8 r2 = intel_sub_group_block_read8(dp + 128), r3 = intel_sub_group_block_read8(dp + 192);
        lo[2 * g] = EVEN(r0, r1); lo[2 * g + 1] = ODD(r0, r1);
        hi[2 * g] = EVEN(r2, r3); hi[2 * g + 1] = ODD(r2, r3);
      }
#pragma unroll
      for (int tg = 0; tg < TM / 8; ++tg) {
        int al[8], ah[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint2 w = intel_sub_group_block_read2((__global const uint*)(aq + (size_t)(m0 + 8 * tg + p) * K + s * 256 + j * 64));
          al[p] = as_int(w.s0); ah[p] = as_int(w.s1);
        }
        const int8 a0 = vload8(0, al), a1 = vload8(0, ah);
#ifdef ACT32
        const float sl = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j) * M + m0 + 8 * tg)));
        const float sh = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j + 1) * M + m0 + 8 * tg)));
#endif
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          int cl[8], ch[8];
          vstore8(intel_sub_group_i8_i8_matrix_mad_k32(a0, lo[h], (int8)(0)), 0, cl);
          vstore8(intel_sub_group_i8_i8_matrix_mad_k32(a1, hi[h], (int8)(0)), 0, ch);
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int m = 8 * tg + p;
#ifdef ACT32
            res[m][h] = fma(sub_group_broadcast(sl, p) * d[2 * j][h], (float)cl[p],
                            fma(sub_group_broadcast(sh, p) * d[2 * j + 1][h], (float)ch[p], res[m][h]));
#else
            isum[m][h] = fma(d[2 * j][h], (float)cl[p], fma(d[2 * j + 1][h], (float)ch[p], isum[m][h]));
#endif
          }
        }
      }
    }
#ifndef ACT32
#pragma unroll
    for (int tg = 0; tg < TM / 8; ++tg) {
      const float a = as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)s * M + m0 + 8 * tg)));
#pragma unroll
      for (int p = 0; p < 8; ++p)
#pragma unroll
        for (int h = 0; h < NH; ++h)
          res[8 * tg + p][h] = fma(sub_group_broadcast(a, p), isum[8 * tg + p][h], res[8 * tg + p][h]);
    }
#endif
  }

#pragma unroll
  for (int m = 0; m < TM; ++m)
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      __global uint* cp = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + (g0 + h / 2) * 16 + (h & 1) * 8);
      float v = res[m][h];
      if (accumulate == 1) {
        v += as_float(intel_sub_group_block_read(cp));
      } else if (accumulate == 2) {
        const float gate = as_float(intel_sub_group_block_read(cp));
        v *= gate / (1.0f + exp(-gate));
      }
      intel_sub_group_block_write(cp, as_uint(v));
    }
}
