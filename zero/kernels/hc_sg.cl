// Qwen4 HC prompt. Same f32 multiply-add order as hc_gemm_f32.
// One SG computes 16 columns x HS_TM tokens (default 16; -DHS_TM=8 / 32: the order of every output's sum is the same). Lane j reads the jth
// activation of each token once, then broadcasts it to all columns.
#ifndef HS_TM
#define HS_TM 16
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_sg(__global const float* x, int ld_in, int K, int lo_in, int LR, int HC,
                    __global const uchar* wq, int N, __global float* C, int ldc, int M) {
  __local float xs[HS_TM * 256];
  const int li = get_local_id(0), lane = get_sub_group_local_id();
  const int n = get_global_id(0), m0 = get_group_id(1) * HS_TM;
  const float inv_hc = 1.0f / (float)HC;
  float acc[HS_TM] = {0};
  for (int sb = 0; sb < K / 256; ++sb) {
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HS_TM * 256; i += get_local_size(0)) {
      const int k = sb * 256 + i % 256, m = m0 + i / 256;
      float v = 0.0f;
      if (m < M) {
        v = x[(size_t)m * ld_in + k];
        if (lo_in) v = silu(v * inv_hc);
      }
      xs[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Keep every lane of a partial column group in the broadcast.
    if (n - lane >= N) continue;
    const int row = min(n, N - 1);
    for (int l = 0; l < 16; ++l) {
#ifdef HC_EXACT4
      const float16 weights = hc_unpack4((__global const float*)wq + (size_t)row * 48, l);
#else
      __global const uchar* p = wq + ((size_t)row * (K / 256) + sb) * HC_SBB;
      const float16 weights = HC_SBD(p, l) * convert_float16(vload16(l, (__global const char*)(p + HC_SBQ)));
#endif
      float stripe[HS_TM];
#pragma unroll
      for (int t = 0; t < HS_TM; ++t) stripe[t] = xs[t * 256 + l * 16 + lane];
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int t = 0; t < HS_TM; ++t)
          acc[t] += weights[j] * sub_group_broadcast(stripe[t], j);
    }
  }
  if (n < N)
#pragma unroll
    for (int t = 0; t < HS_TM; ++t)
      if (m0 + t < M) C[(size_t)(m0 + t) * ldc + n] = acc[t];
}
