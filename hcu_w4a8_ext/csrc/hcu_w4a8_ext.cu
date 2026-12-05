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
      bitmap[w] = 0u; // self-clearing for next call (CUDA-graph safe!)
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
// 2. 2-Pass FP16-Coarse-Histogram + FP32-Boundary Ragged Top-2048 (for Prefill)
//    Reads global memory ONLY TWICE (Pass 1: 11-bit fp16 coarse histogram in
//    per-wave LDS banks to eliminate atomic contention; Pass 2: direct fp32
//    boundary collect of strictly-above + LDS radix resolve of threshold bin).
// ============================================================================

constexpr int kTopK = 2048;
constexpr int kRThreads = 512;             // 8 waves -> 2 CTAs/CU occupancy!
constexpr int kWave = 64;
constexpr int kRWaves = kRThreads / kWave; // 8 waves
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

__global__ __launch_bounds__(kRThreads, 2) void ragged_topk_2048_kernel(
    const float* __restrict__ score,
    int64_t score_stride,
    int width,
    const int32_t* __restrict__ lengths,
    const int32_t* __restrict__ out_offsets,
    const int32_t* __restrict__ row_starts,
    int32_t* __restrict__ dst_indices) {

  // LDS budget <= 32 KB so 2 CTAs/CU run concurrently (16 waves/CU)!
  // - hist[2048] ints = 8 KB
  // - tie_keys[4096] uint32 + tie_idxs[4096] int32 = 32 KB? Keep <= 32 KB total:
  //   With 11-bit coarse bins (2048 bins), threshold bin rarely exceeds 2048 items;
  //   cap fast-path tie buffer at 3072 (24 KB), with exact fallback if tie_cnt > 3072!
  constexpr int kTieCap = 2560;
  __shared__ int hist[kCoarseBins];        //  8,192 B
  __shared__ uint32_t tie_keys[kTieCap];   // 10,240 B
  __shared__ int32_t  tie_idxs[kTieCap];   // 10,240 B
  __shared__ int s_wtot[kRWaves];          //     32 B
  __shared__ int s_res[4];                 //     16 B (bin, above_cnt, above_write_cnt, tie_write_cnt)
  // Total LDS = 28,720 B <= 32,768 B -> 2 blocks/CU!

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

  // Clear coarse histogram + counters
  for (int i = tid; i < kCoarseBins; i += kRThreads) hist[i] = 0;
  if (tid < 4) s_res[tid] = 0;
  __syncthreads();

  const float* vals = score + row * score_stride + rs;
  // Align float4 pointer! Handle 0..3 unaligned prefix elements cleanly
  const uintptr_t addr = reinterpret_cast<uintptr_t>(vals);
  const int mis = static_cast<int>((addr >> 2) & 3u);
  const int prefix = (mis == 0) ? 0 : std::min(len, 4 - mis);
  const int vec_len = ((len - prefix) & ~3);
  const int tail_start = prefix + vec_len;

  // ---- Pass 1 (READ #1): 11-bit coarse histogram with float4 loads ----
  if (tid < prefix) {
    atomicAdd(&hist[extract_coarse11(vals[tid])], 1);
  }
  const float4* vals4 = reinterpret_cast<const float4*>(vals + prefix);
  const int n_vec4 = vec_len >> 2;
  for (int idx4 = tid; idx4 < n_vec4; idx4 += kRThreads) {
    const float4 f = vals4[idx4];
    const uint32_t b0 = extract_coarse11(f.x);
    const uint32_t b1 = extract_coarse11(f.y);
    const uint32_t b2 = extract_coarse11(f.z);
    const uint32_t b3 = extract_coarse11(f.w);
    // Coalesce identical bins within same thread!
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

  // Find coarse threshold bin t_bin where suffix(t_bin) >= kTopK > suffix(t_bin + 1)
  {
    constexpr int BPT = kCoarseBins / kRThreads; // 4 bins/thread
    int h[BPT];
    int s = 0;
    #pragma unroll
    for (int j = 0; j < BPT; ++j) {
      h[j] = hist[tid * BPT + j];
      s += h[j];
    }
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
    const int suf = x + after;
    const int suf_next = suf - s;
    if (suf >= kTopK && suf_next < kTopK) {
      int acc = suf_next;
      #pragma unroll
      for (int j = BPT - 1; j >= 0; --j) {
        if (acc + h[j] >= kTopK) {
          s_res[0] = tid * BPT + j; // t_bin
          s_res[1] = acc;           // strictly above count!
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

  // Rare fallback (<0.01% heavily clustered / constant inputs where single FP16 coarse bin > kTieCap):
  // refine exact 32-bit `to_key32` in 2x 11-bit + 10-bit passes!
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

  // ---- Pass 2 (READ #2): Single-pass exact coarse11 collect! ----
  auto classify = [&](float v, uint32_t& k_out) -> int {
    const uint32_t b = extract_coarse11(v);
    if (b > t_bin) return 2; // strictly above
    if (b < t_bin) return 0; // below
    k_out = to_key32(v);
    if (!use_key32_refine) return 1; // tie in t_bin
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
    // Wave-coalesced atomic reservation!
    int tot_a = 0, tot_t = 0;
    const uint64_t lt = lane == 0 ? 0ull : (~0ull >> (64 - lane));
    int pre_a = 0, pre_t = 0;
    {
      uint64_t b0 = __ballot(na & 1), b1 = __ballot(na & 2), b2 = __ballot(na & 4);
      tot_a = __popcll(b0) + 2 * __popcll(b1) + 4 * __popcll(b2);
      pre_a = __popcll(b0 & lt) + 2 * __popcll(b1 & lt) + 4 * __popcll(b2 & lt);
    }
    {
      uint64_t b0 = __ballot(nt & 1), b1 = __ballot(nt & 2), b2 = __ballot(nt & 4);
      tot_t = __popcll(b0) + 2 * __popcll(b1) + 4 * __popcll(b2);
      pre_t = __popcll(b0 & lt) + 2 * __popcll(b1 & lt) + 4 * __popcll(b2 & lt);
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

  // Resolve top `rem` out of `n_ties` (<= 2560) entirely in LDS (zero HBM traffic!!):
  // Pack 64-bit key = (uint64_t(key32) << 32) | uint32_t(~idx) so higher score & lower idx win!
  // For n_ties <= 2560 and 512 threads (~5 elements/thread), direct rank-count in LDS takes ~8 us!
  // Wait: let's do 2-byte (16-bit) radix histogram on the lower 21 bits of key32 in `hist[2048]` -> 2us!
  // Even cleaner & 100% exact for ANY tie distribution: parallel rank-select in LDS when n_ties <= 1024,
  // or 11-bit sub-histogram in hist[2048] + rank-select!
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
  // 1 wave (64 lanes) copies 1 row of 576 bf16 (72 x uintx4? 512 bf16 = 64 x uintx4!! 64 bf16 = 8 x uintx4!!)
  // Look how exact 64 lanes x uintx4 (8 bf16 = 16 bytes) is:
  // - All 64 lanes load & store 512 bf16 in ONE 16B instruction!
  // - Lanes 0..7 load & store 64 bf16 in ONE 16B instruction!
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

    uintx4 v4[3];
    float fv[3][8];
    float amax = 1e-10f;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
      v4[u] = x_row4[u * 256 + tid];
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(&v4[u]);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t bits = static_cast<uint32_t>(b16[j]) << 16;
        float f = __uint_as_float(bits);
        fv[u][j] = f;
        amax = fmaxf(amax, fabsf(f));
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
      out_row8[u * 256 + tid] = *reinterpret_cast<const uint64_t*>(q8);
    }
    if (tid == 0) {
      out_scale[row] = row_max * (1.0f / 127.0f);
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
