#include <ATen/hip/HIPContext.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <algorithm>
#include <cstdint>

namespace {

using floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using uintx4  = __attribute__((__vector_size__(4 * sizeof(unsigned)))) unsigned;

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
  uint16_t res;
  asm volatile("v_cvt_bf16_f32 %0, %1" : "=v"(res) : "v"(f));
  return res;
}

__device__ __forceinline__ float fp8_to_f32(uint8_t v) {
  return __builtin_hcu_cvt_f32_fp8(v, false, 0, 0);
}

// ============================================================================
// 1. Dedup + Gather-Dequant for Sparse FP8 MLA Decode & Paged K-Cache Dequant
// ============================================================================

__global__ __launch_bounds__(256) void mark_kv_bitmap_kernel(
    const int32_t* __restrict__ indices,
    uint32_t* __restrict__ bitmap,
    int32_t* __restrict__ unique_count,
    int N_idx,
    int max_slots) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *unique_count = 0;
  }
  for (int i = blockIdx.x * 256 + threadIdx.x; i < N_idx; i += gridDim.x * 256) {
    int32_t s = indices[i];
    if (s >= 0 && s < max_slots) {
      atomicOr(&bitmap[s >> 5], 1u << (s & 31));
    }
  }
}

__global__ __launch_bounds__(256) void compact_kv_bitmap_kernel(
    uint32_t* __restrict__ bitmap,
    int32_t* __restrict__ phys_to_compact,
    int32_t* __restrict__ compact_to_phys,
    int32_t* __restrict__ unique_count,
    int bitmap_words,
    int max_unique) {
  for (int w = blockIdx.x * 256 + threadIdx.x; w < bitmap_words; w += gridDim.x * 256) {
    uint32_t mask = bitmap[w];
    if (mask != 0u) {
      bitmap[w] = 0u;
      int cnt = __popc(mask);
      int base = atomicAdd(unique_count, cnt);
      while (mask != 0u) {
        int bit = __ffs(mask) - 1;
        mask &= (mask - 1u);
        int phys = (w << 5) | bit;
        int cid = base++;
        if (cid < max_unique) {
          phys_to_compact[phys] = cid;
          compact_to_phys[cid] = phys;
        }
      }
    }
  }
}

__global__ __launch_bounds__(256) void remap_sparse_indices_kernel(
    const int32_t* __restrict__ indices_in,
    const int32_t* __restrict__ phys_to_compact,
    int32_t* __restrict__ indices_out,
    int N_idx,
    int max_slots) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < N_idx; i += gridDim.x * 256) {
    int32_t s = indices_in[i];
    indices_out[i] = (s >= 0 && s < max_slots) ? phys_to_compact[s] : -1;
  }
}

__global__ __launch_bounds__(256) void gather_dequant_unique_kv_kernel(
    const uint8_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ compact_to_phys,
    const int32_t* __restrict__ unique_count,
    uint16_t* __restrict__ kv_bf16_out,
    int fixed_count,
    int max_unique) {
  const int u_total = (fixed_count >= 0) ? fixed_count : min(*unique_count, max_unique);
  const int wave_global = (blockIdx.x * 256 + threadIdx.x) >> 6;
  const int num_waves = gridDim.x * 4;
  const int lane = threadIdx.x & 63;

  for (int u = wave_global; u < u_total; u += num_waves) {
    const int phys = compact_to_phys[u];
    const uint8_t* src = k_cache_ptr + static_cast<size_t>(phys) * 656;
    uint16_t* dst = kv_bf16_out + static_cast<size_t>(u) * 576;

    const int grp = lane >> 4;
    const float sc = reinterpret_cast<const float*>(src + 512)[grp];
    const uint64_t raw8 = reinterpret_cast<const uint64_t*>(src)[lane];
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw8);
    uint16_t out8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = f32_to_bf16_bits(fp8_to_f32(b[i]) * sc);
    reinterpret_cast<uintx4*>(dst)[lane] = *reinterpret_cast<const uintx4*>(out8);

    if (lane < 16) {
      reinterpret_cast<uint64_t*>(dst + 512)[lane] =
          reinterpret_cast<const uint64_t*>(src + 528)[lane];
    }
  }
}

// ============================================================================
// 2. v3 Contiguous-Block-Sampled 32-bit Radix-Guided 1-Pass Ragged Top-2048
//    - 64 contiguous 256B float4 sample bursts (16 KB = <2us, vs 100% cachelines!)
//    - Exact 32-bit IEEE-754 key threshold in LDS (immune to L0 coarse-bin skew!)
//    - Zero LDS histogram atomics during main float4 HBM streaming pass!
//    - Exact O(N) 32-bit in-LDS radix select + deterministic index tie-break!
//    - 32,304 B LDS <= 32 KB -> 2 CTAs/CU (16 waves/CU) full occupancy!
// ============================================================================

constexpr int kTopK = 2048;
constexpr int kRThreads = 512;
constexpr int kWave = 64;
constexpr int kRWaves = kRThreads / kWave;
constexpr int kCoarseBits = 11;
constexpr int kCoarseBins = 1 << kCoarseBits; // 2048 bins

__device__ __forceinline__ uint32_t to_key32(float x) {
  if (isnan(x)) return 0u;
  const uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint32_t extract_coarse11(float x) {
  if (isnan(x)) return 0u;
  __half hx = __float2half(x);
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(&hx);
  const uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
  return key >> (16 - kCoarseBits);
}

// Helper: find exact `target_rank`-th largest 32-bit key in `keys[0..n_keys)` purely in LDS!
// Writes exact 32-bit key to `s_res[0]` (as uint32) and strictly-greater count (`> key`) to `s_res[1]`.
__device__ __forceinline__ void lds_radix_select_u32(
    const uint32_t* keys,
    int n_keys,
    int target_rank,
    int* hist,
    int* s_wtot,
    int* s_res,
    int tid,
    int lane,
    int w) {
  uint32_t prefix32 = 0u;
  int strictly_above = 0;
  const int shifts[3] = {21, 10, 0};
  const int bits[3]   = {11, 11, 10};

  #pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int sh = shifts[pass];
    const int nb = bits[pass];
    const uint32_t mask = (1u << nb) - 1u;
    const int prev_sh = sh + nb;
    const int need = target_rank - strictly_above;

    for (int i = tid; i < kCoarseBins; i += kRThreads) hist[i] = 0;
    __syncthreads();

    for (int i = tid; i < n_keys; i += kRThreads) {
      const uint32_t k = keys[i];
      if (pass == 0 || (k >> prev_sh) == prefix32) {
        atomicAdd(&hist[(k >> sh) & mask], 1);
      }
    }
    __syncthreads();

    constexpr int BPT = kCoarseBins / kRThreads; // 4
    int h[BPT], s = 0;
    #pragma unroll
    for (int j = 0; j < BPT; ++j) { h[j] = hist[tid * BPT + j]; s += h[j]; }
    int x = s;
    #pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      int y = __shfl_down(x, o, kWave);
      if (lane + o < kWave) x += y;
    }
    if (lane == 0) s_wtot[w] = x;
    __syncthreads();

    int after = 0;
    for (int v = w + 1; v < kRWaves; ++v) after += s_wtot[v];
    const int suf = x + after, suf_next = suf - s;
    if (suf >= need && suf_next < need) {
      int acc = suf_next;
      #pragma unroll
      for (int j = BPT - 1; j >= 0; --j) {
        if (acc + h[j] >= need) {
          s_res[0] = static_cast<int>(tid * BPT + j);
          s_res[1] = strictly_above + acc;
          break;
        }
        acc += h[j];
      }
    }
    __syncthreads();
    prefix32 = (prefix32 << nb) | static_cast<uint32_t>(s_res[0]);
    strictly_above = s_res[1];
  }
  if (tid == 0) {
    s_res[0] = static_cast<int>(prefix32);
    s_res[1] = strictly_above;
  }
  __syncthreads();
}

__global__ __launch_bounds__(kRThreads, 2) void ragged_topk_2048_kernel(
    const float* __restrict__ score,
    int64_t score_stride,
    int width,
    const int32_t* __restrict__ lengths,
    const int32_t* __restrict__ out_offsets,
    const int32_t* __restrict__ row_starts,
    int32_t* __restrict__ dst_indices) {

  constexpr int kTieCap = 3008;
  __shared__ int hist[kCoarseBins];
  __shared__ uint32_t tie_keys[kTieCap];
  __shared__ int32_t  tie_idxs[kTieCap];
  __shared__ int s_wtot[kRWaves];
  __shared__ int s_res[4];

  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int w = tid >> 6;

  const int rs = row_starts ? std::max(0, static_cast<int>(row_starts[row])) : 0;
  const int max_len = std::max(0, width - rs);
  int len = lengths[row];
  if (len < 0) len = 0;
  if (len > max_len) len = max_len;
  const int32_t bias = out_offsets ? out_offsets[row] : 0;
  int32_t* dst = dst_indices + row * kTopK;

  if (len <= kTopK) {
    for (int i = tid; i < kTopK; i += kRThreads) {
      dst[i] = (i < len) ? (i + bias) : -1;
    }
    return;
  }

  const float* vals = score + row * score_stride + rs;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(vals);
  const int mis = static_cast<int>((addr >> 2) & 3u);
  const int prefix = (mis == 0) ? 0 : std::min(len, 4 - mis);
  const int vec_len = ((len - prefix) & ~3);
  const int tail_start = prefix + vec_len;
  const float4* vals4 = reinterpret_cast<const float4*>(vals + prefix);
  const int n_vec4 = vec_len >> 2;
  const uint64_t lt_mask = lane == 0 ? 0ull : (~0ull >> (64 - lane));

  // ---- Long-Context (n_vec4 >= 2048, i.e. len >= 8192) Contiguous-Burst 32-bit Guided 1-Pass ----
  if (n_vec4 >= 2048) {
    // Sample 4096 floats (1024 float4s = 64 bursts of 16 contiguous float4s = 16 KB total!)
    // Store temporarily in contiguous 6016-slot LDS union (tie_keys + tie_idxs) before scan!
    uint32_t* samp_buf = tie_keys; // tie_keys[3008] followed by tie_idxs[3008] -> use split store!
    uint32_t* samp_hi  = reinterpret_cast<uint32_t*>(tie_idxs);
    constexpr int kBursts = 64;
    constexpr int kVec4PerBurst = 16; // 64 * 16 = 1024 float4s = 4096 floats!
    // 512 threads: each thread loads 2 float4s (8 floats) -> 512 * 2 = 1024 float4s!
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int v_id = u * kRThreads + tid; // 0..1023
      const int burst = v_id >> 4;          // 0..63
      const int off   = v_id & 15;          // 0..15 (contiguous 256B cacheline burst!)
      const int base_v4 = static_cast<int>((static_cast<int64_t>(burst) * (n_vec4 - kVec4PerBurst)) / (kBursts - 1));
      const float4 f = vals4[base_v4 + off];
      const int out0 = v_id << 2;
      const uint32_t k0 = to_key32(f.x), k1 = to_key32(f.y), k2 = to_key32(f.z), k3 = to_key32(f.w);
      if (out0 + 3 < kTieCap) {
        samp_buf[out0 + 0] = k0; samp_buf[out0 + 1] = k1;
        samp_buf[out0 + 2] = k2; samp_buf[out0 + 3] = k3;
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t kj = (j == 0) ? k0 : ((j == 1) ? k1 : ((j == 2) ? k2 : k3));
          const int p = out0 + j;
          if (p < kTieCap) samp_buf[p] = kj;
          else samp_hi[p - kTieCap] = kj;
        }
      }
    }
    __syncthreads();

    // Exact 32-bit select of target_s out of 4096 sampled keys in LDS (~4 us, 0 HBM!):
    const int target_s = std::max(2, std::min(4094, static_cast<int>((2496ll * 4096) / len)));
    uint32_t cut_prefix32 = 0u;
    int cut_above = 0;
    {
      const int shifts[3] = {21, 10, 0};
      const int bits[3]   = {11, 11, 10};
      #pragma unroll
      for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const int nb = bits[pass];
        const uint32_t mask = (1u << nb) - 1u;
        const int prev_sh = sh + nb;
        const int need = target_s - cut_above;
        for (int i = tid; i < kCoarseBins; i += kRThreads) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < 4096; i += kRThreads) {
          const uint32_t k = (i < kTieCap) ? samp_buf[i] : samp_hi[i - kTieCap];
          if (pass == 0 || (k >> prev_sh) == cut_prefix32) {
            atomicAdd(&hist[(k >> sh) & mask], 1);
          }
        }
        __syncthreads();
        constexpr int BPT = kCoarseBins / kRThreads;
        int h[BPT], s = 0;
        #pragma unroll
        for (int j = 0; j < BPT; ++j) { h[j] = hist[tid * BPT + j]; s += h[j]; }
        int x = s;
        #pragma unroll
        for (int o = 1; o < kWave; o <<= 1) {
          int y = __shfl_down(x, o, kWave);
          if (lane + o < kWave) x += y;
        }
        if (lane == 0) s_wtot[w] = x;
        __syncthreads();
        int after = 0;
        for (int v = w + 1; v < kRWaves; ++v) after += s_wtot[v];
        const int suf = x + after, suf_next = suf - s;
        if (suf >= need && suf_next < need) {
          int acc = suf_next;
          #pragma unroll
          for (int j = BPT - 1; j >= 0; --j) {
            if (acc + h[j] >= need) {
              s_res[0] = static_cast<int>(tid * BPT + j);
              s_res[1] = cut_above + acc;
              break;
            }
            acc += h[j];
          }
        }
        __syncthreads();
        cut_prefix32 = (cut_prefix32 << nb) | static_cast<uint32_t>(s_res[0]);
        cut_above = s_res[1];
      }
    }
    const uint32_t cut_key32 = cut_prefix32;
    if (tid < 4) s_res[tid] = 0;
    __syncthreads();

    // Single-pass HBM scan with ZERO histogram atomics!
    if (tid < prefix) {
      const uint32_t k = to_key32(vals[tid]);
      if (k >= cut_key32) {
        const int p = atomicAdd(&s_res[2], 1);
        if (p < kTieCap) { tie_keys[p] = k; tie_idxs[p] = tid; }
      }
    }
    for (int base4 = w * kWave; base4 < n_vec4; base4 += kRThreads) {
      const int idx4 = base4 + lane;
      const float4 f = (idx4 < n_vec4) ? vals4[idx4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      const uint32_t kv[4] = {to_key32(f.x), to_key32(f.y), to_key32(f.z), to_key32(f.w)};
      int nc = 0;
      uint32_t mc = 0u;
      if (idx4 < n_vec4) {
        if (kv[0] >= cut_key32) { mc |= 1u; ++nc; }
        if (kv[1] >= cut_key32) { mc |= 2u; ++nc; }
        if (kv[2] >= cut_key32) { mc |= 4u; ++nc; }
        if (kv[3] >= cut_key32) { mc |= 8u; ++nc; }
      }
      const uint64_t b0 = __ballot(nc & 1), b1 = __ballot(nc & 2), b2 = __ballot(nc & 4);
      const int tot_c = __popcll(b0) + 2 * __popcll(b1) + 4 * __popcll(b2);
      if (tot_c > 0) {
        const int pre_c = __popcll(b0 & lt_mask) + 2 * __popcll(b1 & lt_mask) + 4 * __popcll(b2 & lt_mask);
        int base_c = 0;
        if (lane == 0) base_c = atomicAdd(&s_res[2], tot_c);
        base_c = __shfl(base_c, 0, kWave) + pre_c;
        const int i0 = prefix + (idx4 << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (mc & (1u << j)) {
            if (base_c < kTieCap) {
              tie_keys[base_c] = kv[j];
              tie_idxs[base_c] = i0 + j;
            }
            ++base_c;
          }
        }
      }
    }
    if (tail_start + tid < len) {
      const int idx = tail_start + tid;
      const uint32_t k = to_key32(vals[idx]);
      if (k >= cut_key32) {
        const int p = atomicAdd(&s_res[2], 1);
        if (p < kTieCap) { tie_keys[p] = k; tie_idxs[p] = idx; }
      }
    }
    __syncthreads();

    const int n_cand = s_res[2];
    if (n_cand >= kTopK && n_cand <= kTieCap) {
      // Exact O(n_cand) 32-bit radix select on tie_keys[0..n_cand) in LDS!
      lds_radix_select_u32(tie_keys, n_cand, kTopK, hist, s_wtot, s_res, tid, lane, w);
      const uint32_t exact_k32 = static_cast<uint32_t>(s_res[0]);
      const int fast_above = s_res[1];
      const int fast_rem = kTopK - fast_above;
      if (tid == 0) { s_res[2] = 0; s_res[3] = 0; }
      __syncthreads();

      for (int i = tid; i < n_cand; i += kRThreads) {
        const uint32_t k = tie_keys[i];
        if (k > exact_k32) {
          const int pos = atomicAdd(&s_res[2], 1);
          if (pos < kTopK) dst[pos] = tie_idxs[i] + bias;
        } else if (k == exact_k32 && fast_rem > 0) {
          const int tpos = atomicAdd(&s_res[3], 1);
          if (tpos < kCoarseBins) hist[tpos] = i;
        }
      }
      __syncthreads();

      if (fast_rem <= 0) return;
      const int n_bties = s_res[3];
      if (n_bties <= kCoarseBins) {
        if (n_bties <= fast_rem) {
          for (int t = tid; t < fast_rem; t += kRThreads) {
            dst[fast_above + t] = (t < n_bties) ? (tie_idxs[hist[t]] + bias) : -1;
          }
        } else {
          // Exact 32-bit float bit-ties (all have identical key == exact_k32 -> rank strictly by smaller index!)
          for (int t = tid; t < n_bties; t += kRThreads) {
            const int32_t my_idx = tie_idxs[hist[t]];
            int rnk = 0;
            for (int u = 0; u < n_bties; ++u) {
              rnk += (tie_idxs[hist[u]] < my_idx);
            }
            if (rnk < fast_rem) {
              dst[fast_above + rnk] = my_idx + bias;
            }
          }
        }
        return;
      }
    }
  }

  // ---- Exact 2-Pass Fallback (short sequences len < 8192 or extreme constant ties) ----
  for (int i = tid; i < kCoarseBins; i += kRThreads) hist[i] = 0;
  if (tid < 4) s_res[tid] = 0;
  __syncthreads();

  if (tid < prefix) {
    atomicAdd(&hist[extract_coarse11(vals[tid])], 1);
  }
  for (int idx4 = tid; idx4 < n_vec4; idx4 += kRThreads) {
    const float4 f = vals4[idx4];
    const uint32_t b0 = extract_coarse11(f.x);
    const uint32_t b1 = extract_coarse11(f.y);
    const uint32_t b2 = extract_coarse11(f.z);
    const uint32_t b3 = extract_coarse11(f.w);
    if (b0 == b1 && b1 == b2 && b2 == b3) {
      atomicAdd(&hist[b0], 4);
    } else {
      atomicAdd(&hist[b0], 1);
      atomicAdd(&hist[b1], 1);
      atomicAdd(&hist[b2], 1);
      atomicAdd(&hist[b3], 1);
    }
  }
  if (tail_start + tid < len) {
    atomicAdd(&hist[extract_coarse11(vals[tail_start + tid])], 1);
  }
  __syncthreads();

  {
    constexpr int BPT = kCoarseBins / kRThreads;
    int h[BPT], s = 0;
    #pragma unroll
    for (int j = 0; j < BPT; ++j) { h[j] = hist[tid * BPT + j]; s += h[j]; }
    int x = s;
    #pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      int y = __shfl_down(x, o, kWave);
      if (lane + o < kWave) x += y;
    }
    if (lane == 0) s_wtot[w] = x;
    __syncthreads();
    int after = 0;
    for (int v = w + 1; v < kRWaves; ++v) after += s_wtot[v];
    const int suf = x + after, suf_next = suf - s;
    if (suf >= kTopK && suf_next < kTopK) {
      int acc = suf_next;
      #pragma unroll
      for (int j = BPT - 1; j >= 0; --j) {
        if (acc + h[j] >= kTopK) {
          s_res[0] = tid * BPT + j;
          s_res[1] = acc;
          break;
        }
        acc += h[j];
      }
    }
  }
  __syncthreads();

  const uint32_t t_bin = static_cast<uint32_t>(s_res[0]);
  int bin_count = hist[t_bin];
  bool use_key32_refine = false;
  uint32_t t_prefix32 = 0;
  int shift32 = 32;

  if (bin_count > kTieCap) {
    use_key32_refine = true;
    int sub_sizes[3] = {11, 11, 10};
    for (int pass = 0; pass < 3 && bin_count > kTieCap; ++pass) {
      const int sb = sub_sizes[pass];
      const int next_shift = shift32 - sb;
      const uint32_t smask = (1u << sb) - 1u;
      const int need_now = kTopK - s_res[1];
      for (int i = tid; i < kCoarseBins; i += kRThreads) hist[i] = 0;
      __syncthreads();
      auto add_sub = [&](float v) {
        if (extract_coarse11(v) != t_bin) return;
        const uint32_t k = to_key32(v);
        if (shift32 < 32 && (k >> shift32) != t_prefix32) return;
        atomicAdd(&hist[(k >> next_shift) & smask], 1);
      };
      if (tid < prefix) add_sub(vals[tid]);
      for (int idx4 = tid; idx4 < n_vec4; idx4 += kRThreads) {
        const float4 f = vals4[idx4];
        add_sub(f.x); add_sub(f.y); add_sub(f.z); add_sub(f.w);
      }
      if (tail_start + tid < len) add_sub(vals[tail_start + tid]);
      __syncthreads();
      {
        constexpr int BPT = kCoarseBins / kRThreads;
        int h[BPT], s = 0;
        #pragma unroll
        for (int j = 0; j < BPT; ++j) { h[j] = hist[tid * BPT + j]; s += h[j]; }
        int x = s;
        #pragma unroll
        for (int o = 1; o < kWave; o <<= 1) {
          int y = __shfl_down(x, o, kWave);
          if (lane + o < kWave) x += y;
        }
        if (lane == 0) s_wtot[w] = x;
        __syncthreads();
        int after = 0;
        for (int v = w + 1; v < kRWaves; ++v) after += s_wtot[v];
        const int suf = x + after, suf_next = suf - s;
        if (suf >= need_now && suf_next < need_now) {
          int acc = suf_next;
          #pragma unroll
          for (int j = BPT - 1; j >= 0; --j) {
            if (acc + h[j] >= need_now) {
              s_res[0] = tid * BPT + j;
              s_res[1] += acc;
              break;
            }
            acc += h[j];
          }
        }
      }
      __syncthreads();
      const uint32_t sub_bin = static_cast<uint32_t>(s_res[0]);
      bin_count = hist[sub_bin];
      t_prefix32 = (t_prefix32 << sb) | sub_bin;
      shift32 = next_shift;
      __syncthreads();
    }
  }

  auto classify = [&](float v, uint32_t& k_out) -> int {
    const uint32_t b = extract_coarse11(v);
    if (b > t_bin) return 2;
    if (b < t_bin) return 0;
    k_out = to_key32(v);
    if (!use_key32_refine) return 1;
    const uint32_t p = (shift32 == 0) ? k_out : (k_out >> shift32);
    return (p > t_prefix32) ? 2 : ((p == t_prefix32) ? 1 : 0);
  };

  auto process_elem = [&](float v, int idx) {
    uint32_t k = 0;
    const int cls = classify(v, k);
    if (cls == 2) {
      int pos = atomicAdd(&s_res[2], 1);
      if (pos < kTopK) dst[pos] = idx + bias;
    } else if (cls == 1) {
      int tpos = atomicAdd(&s_res[3], 1);
      if (tpos < kTieCap) {
        tie_keys[tpos] = k;
        tie_idxs[tpos] = idx;
      }
    }
  };

  if (tid < prefix) process_elem(vals[tid], tid);
  for (int base4 = w * kWave; base4 < n_vec4; base4 += kRThreads) {
    int idx4 = base4 + lane;
    float4 f = (idx4 < n_vec4) ? vals4[idx4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    int i0 = prefix + (idx4 << 2);
    float fv[4] = {f.x, f.y, f.z, f.w};
    uint32_t kv[4] = {0, 0, 0, 0};
    int na = 0, nt = 0;
    uint32_t ma = 0, mt = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (idx4 < n_vec4) {
        const int cls = classify(fv[j], kv[j]);
        if (cls == 2) { ma |= (1u << j); ++na; }
        else if (cls == 1) { mt |= (1u << j); ++nt; }
      }
    }
    int tot_a = 0, tot_t = 0;
    int pre_a = 0, pre_t = 0;
    {
      uint64_t b0 = __ballot(na & 1), b1 = __ballot(na & 2), b2 = __ballot(na & 4);
      tot_a = __popcll(b0) + 2 * __popcll(b1) + 4 * __popcll(b2);
      pre_a = __popcll(b0 & lt_mask) + 2 * __popcll(b1 & lt_mask) + 4 * __popcll(b2 & lt_mask);
    }
    {
      uint64_t b0 = __ballot(nt & 1), b1 = __ballot(nt & 2), b2 = __ballot(nt & 4);
      tot_t = __popcll(b0) + 2 * __popcll(b1) + 4 * __popcll(b2);
      pre_t = __popcll(b0 & lt_mask) + 2 * __popcll(b1 & lt_mask) + 4 * __popcll(b2 & lt_mask);
    }
    int base_a = 0, base_t = 0;
    if (lane == 0) {
      if (tot_a > 0) base_a = atomicAdd(&s_res[2], tot_a);
      if (tot_t > 0) base_t = atomicAdd(&s_res[3], tot_t);
    }
    base_a = __shfl(base_a, 0, kWave) + pre_a;
    base_t = __shfl(base_t, 0, kWave) + pre_t;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (ma & (1u << j)) {
        if (base_a < kTopK) dst[base_a] = i0 + j + bias;
        ++base_a;
      } else if (mt & (1u << j)) {
        if (base_t < kTieCap) {
          tie_keys[base_t] = kv[j];
          tie_idxs[base_t] = i0 + j;
        }
        ++base_t;
      }
    }
  }
  if (tail_start + tid < len) process_elem(vals[tail_start + tid], tail_start + tid);
  __syncthreads();

  const int written_above = std::min(s_res[2], kTopK);
  const int rem = kTopK - written_above;
  if (rem <= 0) return;

  const int raw_ties = s_res[3];
  const int n_ties = std::min(raw_ties, kTieCap);
  if (n_ties <= rem) {
    for (int i = tid; i < rem; i += kRThreads) {
      dst[written_above + i] = (i < n_ties) ? (tie_idxs[i] + bias) : -1;
    }
    return;
  }

  for (int i = tid; i < n_ties; i += kRThreads) {
    const uint32_t my_k = tie_keys[i];
    const int32_t  my_idx = tie_idxs[i];
    int rank = 0;
    for (int j = 0; j < n_ties; ++j) {
      const uint32_t ok = tie_keys[j];
      rank += (ok > my_k) | ((ok == my_k) & (tie_idxs[j] < my_idx));
    }
    if (rank < rem) {
      dst[written_above + rank] = my_idx + bias;
    }
  }
}

// ============================================================================
// 3. Fast Vectorized BF16 KV Cat Kernel: [N, ..., 512] + [N, ..., 64] -> [N, ..., 576]
// ============================================================================

__global__ __launch_bounds__(256) void fast_cat_512_64_bf16_kernel(
    const uint16_t* __restrict__ k_nope,
    int64_t stride_nope,
    const uint16_t* __restrict__ k_rope,
    int64_t stride_rope,
    uint16_t* __restrict__ out,
    int N) {
  const int wave_global = (blockIdx.x * 256 + threadIdx.x) >> 6;
  const int num_waves = gridDim.x * 4;
  const int lane = threadIdx.x & 63;

  for (int row = wave_global; row < N; row += num_waves) {
    const uint16_t* sn = k_nope + static_cast<size_t>(row) * stride_nope;
    const uint16_t* sr = k_rope + static_cast<size_t>(row) * stride_rope;
    uint16_t* d = out + static_cast<size_t>(row) * 576;

    reinterpret_cast<uintx4*>(d)[lane] = reinterpret_cast<const uintx4*>(sn)[lane];
    if (lane < 8) {
      reinterpret_cast<uintx4*>(d + 512)[lane] = reinterpret_cast<const uintx4*>(sr)[lane];
    }
  }
}

} // namespace

void dedup_prepare_and_gather(
    torch::Tensor k_cache,
    torch::Tensor indices_in,
    torch::Tensor bitmap,
    torch::Tensor phys_to_compact,
    torch::Tensor compact_to_phys,
    torch::Tensor unique_count,
    torch::Tensor indices_out,
    torch::Tensor kv_bf16_out) {
  const at::DeviceGuard guard(k_cache.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int N_idx = indices_in.numel();
  const int max_slots = phys_to_compact.numel();
  const int bitmap_words = bitmap.numel();
  const int max_unique = kv_bf16_out.size(0);

  mark_kv_bitmap_kernel<<<std::min(256, std::max(1, (N_idx + 255) / 256)), 256, 0, stream>>>(
      indices_in.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(bitmap.data_ptr()),
      unique_count.data_ptr<int32_t>(),
      N_idx, max_slots);
  compact_kv_bitmap_kernel<<<std::min(128, std::max(1, (bitmap_words + 255) / 256)), 256, 0, stream>>>(
      reinterpret_cast<uint32_t*>(bitmap.data_ptr()),
      phys_to_compact.data_ptr<int32_t>(),
      compact_to_phys.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      bitmap_words, max_unique);
  remap_sparse_indices_kernel<<<std::min(256, std::max(1, (N_idx + 255) / 256)), 256, 0, stream>>>(
      indices_in.data_ptr<int32_t>(),
      phys_to_compact.data_ptr<int32_t>(),
      indices_out.data_ptr<int32_t>(),
      N_idx, max_slots);
  gather_dequant_unique_kv_kernel<<<256, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
      compact_to_phys.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(kv_bf16_out.data_ptr()),
      -1, max_unique);
}

void gather_only_dequant(
    torch::Tensor k_cache,
    torch::Tensor compact_to_phys,
    torch::Tensor unique_count,
    torch::Tensor kv_bf16_out) {
  const at::DeviceGuard guard(k_cache.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int max_unique = kv_bf16_out.size(0);
  gather_dequant_unique_kv_kernel<<<256, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
      compact_to_phys.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(kv_bf16_out.data_ptr()),
      -1, max_unique);
}

torch::Tensor paged_dequant_fast(
    torch::Tensor quant_k_cache,
    torch::Tensor page_table_flattened) {
  const at::DeviceGuard guard(quant_k_cache.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int N = page_table_flattened.size(0);
  auto out = torch::empty({N, 1, 576}, quant_k_cache.options().dtype(at::kBFloat16));
  if (N == 0) return out;
  int blocks = std::min(512, std::max(1, (N + 3) / 4));
  gather_dequant_unique_kv_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(quant_k_cache.data_ptr()),
      page_table_flattened.data_ptr<int32_t>(),
      nullptr,
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      N, N);
  return out;
}

torch::Tensor ragged_topk_2048(
    torch::Tensor score,
    torch::Tensor lengths,
    c10::optional<torch::Tensor> out_offsets,
    c10::optional<torch::Tensor> row_starts) {
  const at::DeviceGuard guard(score.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int64_t rows = score.size(0);
  const int width = static_cast<int>(score.size(1));
  auto dst = torch::empty({rows, kTopK}, score.options().dtype(at::kInt));
  if (rows == 0) return dst;
  ragged_topk_2048_kernel<<<static_cast<uint32_t>(rows), kRThreads, 0, stream>>>(
      score.data_ptr<float>(),
      score.stride(0),
      width,
      lengths.data_ptr<int32_t>(),
      out_offsets.has_value() ? out_offsets.value().data_ptr<int32_t>() : nullptr,
      row_starts.has_value() ? row_starts.value().data_ptr<int32_t>() : nullptr,
      dst.data_ptr<int32_t>());
  return dst;
}

torch::Tensor fast_cat_kv_bf16(torch::Tensor k_nope, torch::Tensor k_rope) {
  const at::DeviceGuard guard(k_nope.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int N = k_nope.size(0);
  auto out = (k_nope.dim() == 3)
      ? torch::empty({N, 1, 576}, k_nope.options())
      : torch::empty({N, 576}, k_nope.options());
  if (N == 0) return out;
  int blocks = std::min(512, std::max(1, (N + 3) / 4));
  fast_cat_512_64_bf16_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(k_nope.data_ptr()),
      k_nope.stride(0),
      reinterpret_cast<const uint16_t*>(k_rope.data_ptr()),
      k_rope.stride(0),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      N);
  return out;
}

template <typename IdT>
__global__ __launch_bounds__(256) void stage_w4a8_6144_k8_kernel(
    const uint16_t* __restrict__ x,
    const IdT* __restrict__ ids,
    const float* __restrict__ weights,
    int8_t* __restrict__ out_x,
    float* __restrict__ out_scale,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M) {
  __shared__ float s_wmax[4];
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wid = tid >> 6;

  for (int row = blockIdx.x; row < M; row += gridDim.x) {
    const uintx4* x_row4 = reinterpret_cast<const uintx4*>(x + static_cast<size_t>(row) * 6144);
    uint64_t* out_row8 = reinterpret_cast<uint64_t*>(out_x + static_cast<size_t>(row) * 6144);

    float fv[3][8];
    float amax = 1e-10f;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
      const uintx4 cur = x_row4[u * 256 + tid];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t w32 = cur[k];
        const float f0 = __uint_as_float(w32 << 16);
        const float f1 = __uint_as_float(w32 & 0xFFFF0000u);
        fv[u][2 * k + 0] = f0;
        fv[u][2 * k + 1] = f1;
        amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
      }
    }
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    }
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const float inv_scale = 127.0f / row_max;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
      int8_t q8[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        q8[j] = static_cast<int8_t>(rintf(fv[u][j] * inv_scale));
      }
      uint64_t packed64 = 0;
      __builtin_memcpy(&packed64, q8, sizeof(uint64_t));
      out_row8[u * 256 + tid] = packed64;
    }
    if (tid == 0) {
      out_scale[row] = row_max / 127.0f;
    }
    if (tid < 8) {
      const size_t roff = static_cast<size_t>(row) * 8 + tid;
      out_ids[roff] = static_cast<int32_t>(ids[roff]);
      out_weights[roff] = weights[roff];
    }
    if (row + gridDim.x < M) __syncthreads();
  }
}

void stage_w4a8_6144_k8(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor weights,
    torch::Tensor out_x,
    torch::Tensor out_scale,
    torch::Tensor out_ids,
    torch::Tensor out_weights) {
  const at::DeviceGuard guard(x.device());
  const auto stream = at::cuda::getCurrentHIPStream();
  const int M = static_cast<int>(x.size(0));
  if (M <= 0) return;
  const int blocks = std::min(512, M);
  if (ids.scalar_type() == at::kInt) {
    stage_w4a8_6144_k8_kernel<int32_t><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        ids.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        out_x.data_ptr<int8_t>(),
        out_scale.data_ptr<float>(),
        out_ids.data_ptr<int32_t>(),
        out_weights.data_ptr<float>(),
        M);
  } else {
    stage_w4a8_6144_k8_kernel<int64_t><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        ids.data_ptr<int64_t>(),
        weights.data_ptr<float>(),
        out_x.data_ptr<int8_t>(),
        out_scale.data_ptr<float>(),
        out_ids.data_ptr<int32_t>(),
        out_weights.data_ptr<float>(),
        M);
  }
}

PYBIND11_MODULE(hcu_w4a8_ext, m) {
  m.def("dedup_prepare_and_gather", &dedup_prepare_and_gather);
  m.def("gather_only_dequant", &gather_only_dequant);
  m.def("paged_dequant_fast", &paged_dequant_fast);
  m.def("ragged_topk_2048", &ragged_topk_2048);
  m.def("fast_cat_kv_bf16", &fast_cat_kv_bf16);
  m.def("stage_w4a8_6144_k8", &stage_w4a8_6144_k8);
}
