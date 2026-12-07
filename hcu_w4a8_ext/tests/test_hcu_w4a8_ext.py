#!/usr/bin/env python3
"""Bit-exact & numerical verification + microbenchmark suite for hcu_w4a8_ext."""
import argparse
import time
import warnings

warnings.filterwarnings("ignore", message=".*smallest subnormal.*")

import torch
import hcu_w4a8_ext


def _verify_ragged_topk_exact(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    offsets: torch.Tensor,
    row_starts: torch.Tensor,
    ref_tk: torch.Tensor,
    out_tk: torch.Tensor,
    label: str,
    topk: int = 2048,
):
    assert out_tk.shape == ref_tk.shape and out_tk.dtype == torch.int32, (
        f"{label}: shape/dtype mismatch ({out_tk.shape}, {out_tk.dtype})"
    )
    short_mask = lengths <= topk
    if short_mask.any():
        assert torch.equal(
            torch.sort(ref_tk[short_mask], dim=-1).values,
            torch.sort(out_tk[short_mask], dim=-1).values,
        ), f"{label}: short-row (len <= {topk}) mismatch!"

    long_mask = ~short_mask
    if long_mask.any():
        l_scores = scores[long_mask]
        l_lens = lengths[long_mask].unsqueeze(-1)
        l_offs = offsets[long_mask].unsqueeze(-1)
        l_rs = row_starts[long_mask].unsqueeze(-1)
        local_out = out_tk[long_mask] - l_offs
        local_ref = ref_tk[long_mask] - l_offs

        assert ((local_out >= 0) & (local_out < l_lens)).all().item(), (
            f"{label}: out-of-range selected index!"
        )
        sorted_local_out = torch.sort(local_out, dim=-1).values
        assert (sorted_local_out[:, 1:] > sorted_local_out[:, :-1]).all().item(), (
            f"{label}: duplicate selected index in row!"
        )

        col_out = (l_rs + local_out).long()
        col_ref = (l_rs + local_ref).long()
        sel_scores_out = torch.sort(l_scores.gather(1, col_out), dim=-1).values
        sel_scores_ref = torch.sort(l_scores.gather(1, col_ref), dim=-1).values
        assert torch.equal(
            sel_scores_ref.view(torch.int32), sel_scores_out.view(torch.int32)
        ), f"{label}: selected top-{topk} FP32 score multiset is NOT bit-identical!"


def run_tests(bench: bool = False):
    if not torch.cuda.is_available():
        print("[skip] No HIP/CUDA device visible; skipping GPU kernel verification.")
        return

    torch.manual_seed(123)

    # 1. fast_cat_kv_bf16: bit-exact check against torch.cat
    kn = torch.randn((8192, 1, 512), dtype=torch.bfloat16, device="cuda")
    kr = torch.randn((8192, 1, 64), dtype=torch.bfloat16, device="cuda")
    ref_cat = torch.cat([kn, kr], dim=-1)
    out_cat = hcu_w4a8_ext.fast_cat_kv_bf16(kn, kr)
    assert torch.equal(ref_cat.view(torch.int16), out_cat.view(torch.int16)), "fast_cat_kv_bf16 is NOT bit-exact!"
    print("[ok] fast_cat_kv_bf16: bit-identical to torch.cat")
    del kn, kr, ref_cat, out_cat

    # 2. paged_dequant_fast: bit-exact check against SGLang dequantize_k_cache_paged
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import dequantize_k_cache_paged

    k_u8 = torch.empty((16384, 656), dtype=torch.uint8, device="cuda")
    k_u8[:, :512] = (torch.randn((16384, 512), device="cuda") * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    k_u8[:, 512:528] = (torch.rand((16384, 4), device="cuda") * 0.02 + 0.005).view(torch.uint8)
    k_u8[:, 528:656] = (torch.randn((16384, 64), dtype=torch.bfloat16, device="cuda") * 0.2).view(torch.uint8)
    kc = k_u8.view(256, 64, 1, 656).view(torch.float8_e4m3fn)
    pt = torch.randint(0, 16384, (8192,), dtype=torch.int32, device="cuda")
    ref_dq = dequantize_k_cache_paged(kc, pt)
    out_dq = hcu_w4a8_ext.paged_dequant_fast(kc, pt)
    assert torch.equal(ref_dq.view(torch.int16), out_dq.view(torch.int16)), "paged_dequant_fast is NOT bit-exact!"
    print("[ok] paged_dequant_fast: bit-identical to dequantize_k_cache_paged")

    # 3. stage_w4a8_6144_k8: IEEE FP32 per-token INT8 quantization & route staging
    # In PyTorch, `127.0 / tensor` lowers to `tensor.reciprocal() * 127.0` (double rounding,
    # 1 ULP diff vs IEEE `127.0f / row_max` used by HIP & Triton `_w4a8_staging`), which can
    # flip half-integer `.5` ties by +/-1 LSB (~0.006% of elements). Validate against exact
    # FP64 unrounded scaling (<= 0.5001) and IEEE FP32 (<= 1 LSB, >99.9% exact).
    M = 256
    x_bf16 = torch.randn((M, 6144), dtype=torch.bfloat16, device="cuda") * 0.5
    ids = torch.randint(0, 256, (M, 8), dtype=torch.int64, device="cuda")
    wts = torch.rand((M, 8), dtype=torch.float32, device="cuda")
    out_x = torch.empty((M, 6144), dtype=torch.int8, device="cuda")
    out_s = torch.empty((M,), dtype=torch.float32, device="cuda")
    out_i = torch.empty((M, 8), dtype=torch.int32, device="cuda")
    out_w = torch.empty((M, 8), dtype=torch.float32, device="cuda")
    hcu_w4a8_ext.stage_w4a8_6144_k8(x_bf16, ids, wts, out_x, out_s, out_i, out_w)

    x_f32 = x_bf16.float()
    row_max = x_f32.abs().amax(dim=-1).clamp_min(1e-10)
    inv_scale_ieee = torch.full_like(row_max, 127.0) / row_max
    ref_x = torch.round(x_f32 * inv_scale_ieee.unsqueeze(-1)).to(torch.int8)
    ref_s = row_max / torch.full_like(row_max, 127.0)

    x_f64 = x_bf16.cpu().double()
    rmax_f64 = x_f64.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    y_true_f64 = (x_f64 * (127.0 / rmax_f64)).clamp(-128.0, 127.0)
    max_quant_err = (out_x.cpu().double() - y_true_f64).abs().max().item()
    max_int8_diff = (out_x.int() - ref_x.int()).abs().max().item()
    exact_ratio = (out_x == ref_x).float().mean().item()
    assert max_quant_err <= 0.5001 and max_int8_diff <= 1 and exact_ratio > 0.999, (
        f"stage_w4a8_6144_k8 INT8 mismatch (max_quant_err={max_quant_err:.6f}, "
        f"max_int8_diff={max_int8_diff}, exact_ratio={exact_ratio:.6f})!"
    )
    assert torch.allclose(out_s, ref_s, rtol=1e-6, atol=1e-7), "stage_w4a8_6144_k8 scale mismatch!"
    assert torch.equal(out_i, ids.to(torch.int32)) and torch.equal(out_w, wts), (
        "stage_w4a8_6144_k8 route ids/weights mismatch!"
    )
    print(
        f"[ok] stage_w4a8_6144_k8: exact INT8 quant (max_err={max_quant_err:.4f}, "
        f"exact={exact_ratio * 100:.3f}%) + scale/route staging"
    )

    # 4. ragged_topk_2048: v3 64-burst float4 sample + 3-pass 32-bit exact LDS radix select
    rows, cols = 512, 16384
    scores = torch.randn((rows, cols), dtype=torch.float32, device="cuda")
    row_starts = torch.randint(0, 128, (rows,), dtype=torch.int32, device="cuda")
    lengths = torch.randint(512, cols - 128, (rows,), dtype=torch.int32, device="cuda")
    lengths[0] = 512
    lengths[1] = 2048
    offsets = torch.randint(0, 4096, (rows,), dtype=torch.int32, device="cuda")
    from lightop import fast_topk_transform_ragged_fused

    ref_tk = fast_topk_transform_ragged_fused(scores, lengths, offsets, 2048, row_starts)
    out_tk = hcu_w4a8_ext.ragged_topk_2048(scores, lengths, offsets, row_starts)
    _verify_ragged_topk_exact(scores, lengths, offsets, row_starts, ref_tk, out_tk, "ragged_topk_2048_16k")
    print("[ok] ragged_topk_2048 (16K): 100% exact top-2048 match")

    # 4b. ragged_topk_2048 long-context 64K normal & Layer-0 clustered distributions
    rows64, cols64 = 128, 65536
    scores64 = torch.randn((rows64, cols64), dtype=torch.float32, device="cuda")
    starts64 = torch.zeros((rows64,), dtype=torch.int32, device="cuda")
    lens64 = torch.randint(58944, cols64 + 1, (rows64,), dtype=torch.int32, device="cuda")
    offs64 = torch.zeros((rows64,), dtype=torch.int32, device="cuda")
    ref64 = fast_topk_transform_ragged_fused(scores64, lens64, offs64, 2048, starts64)
    out64 = hcu_w4a8_ext.ragged_topk_2048(scores64, lens64, offs64, starts64)
    _verify_ragged_topk_exact(scores64, lens64, offs64, starts64, ref64, out64, "ragged_topk_2048_64k_normal")
    scores_clustered = scores64 * 1e-4 + 1.0
    scores_clustered[:, :64] += 5.0
    ref_cl = fast_topk_transform_ragged_fused(scores_clustered, lens64, offs64, 2048, starts64)
    out_cl = hcu_w4a8_ext.ragged_topk_2048(scores_clustered, lens64, offs64, starts64)
    _verify_ragged_topk_exact(scores_clustered, lens64, offs64, starts64, ref_cl, out_cl, "ragged_topk_2048_64k_clustered")
    print("[ok] ragged_topk_2048 (64K normal + Layer-0 clustered): 100% exact top-2048 match")
    del scores64, scores_clustered, ref64, out64, ref_cl, out_cl

    # 5. 4-layer amortized dedup_prepare_and_gather + gather_only_dequant
    M_q = 48
    idx_in = torch.randint(0, 16384, (M_q, 2048), dtype=torch.int32, device="cuda")
    bitmap = torch.zeros((16384 // 32,), dtype=torch.int32, device="cuda")
    p2c = torch.zeros((16384,), dtype=torch.int32, device="cuda")
    c2p = torch.zeros((M_q * 2048,), dtype=torch.int32, device="cuda")
    ucnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
    idx_out = torch.empty((M_q, 2048), dtype=torch.int32, device="cuda")
    kv_ws1 = torch.empty((M_q * 2048, 576), dtype=torch.bfloat16, device="cuda")
    kv_ws2 = torch.empty((M_q * 2048, 576), dtype=torch.bfloat16, device="cuda")
    hcu_w4a8_ext.dedup_prepare_and_gather(kc, idx_in, bitmap, p2c, c2p, ucnt, idx_out, kv_ws1)
    hcu_w4a8_ext.gather_only_dequant(kc, c2p, ucnt, kv_ws2)
    n_u = int(ucnt.item())
    assert (bitmap == 0).all().item(), "bitmap was not self-cleared!"
    assert torch.equal(kv_ws1[:n_u].view(torch.int16), kv_ws2[:n_u].view(torch.int16))
    ref_full = dequantize_k_cache_paged(kc, idx_in.reshape(-1)).view(M_q, 2048, 576)
    got_full = kv_ws1[idx_out]
    assert torch.equal(ref_full.view(torch.int16), got_full.view(torch.int16)), "dedup gather KV mismatch!"
    print(f"[ok] dedup_prepare_and_gather + gather_only_dequant: bit-exact ({n_u} unique slots)")

    if bench:
        from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

        q = (torch.randn((192, 64, 576), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
        idx_b = torch.randint(0, 16384, (192, 2048), dtype=torch.int32, device="cuda")
        c2p_b = torch.zeros((192 * 2048,), dtype=torch.int32, device="cuda")
        idx_ob = torch.empty((192, 2048), dtype=torch.int32, device="cuda")
        kv_b = torch.empty((192 * 2048, 1, 576), dtype=torch.bfloat16, device="cuda")
        for _ in range(3):
            hcu_w4a8_ext.dedup_prepare_and_gather(kc, idx_b, bitmap, p2c, c2p_b, ucnt, idx_ob, kv_b.squeeze(1))
            flash_mla_sparse_fwd(q, kv_b, idx_ob.unsqueeze(1), 576**-0.5, 512)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            hcu_w4a8_ext.dedup_prepare_and_gather(kc, idx_b, bitmap, p2c, c2p_b, ucnt, idx_ob, kv_b.squeeze(1))
            flash_mla_sparse_fwd(q, kv_b, idx_ob.unsqueeze(1), 576**-0.5, 512)
            for _ in range(3):
                hcu_w4a8_ext.gather_only_dequant(kc, c2p_b, ucnt, kv_b.squeeze(1))
                flash_mla_sparse_fwd(q, kv_b, idx_ob.unsqueeze(1), 576**-0.5, 512)
        torch.cuda.synchronize()
        dt_us = (time.perf_counter() - t0) * 1e6 / 40
        print(f"[bench] 4-layer amortized Dedup+MLS @ M=192: {dt_us:.1f} us/layer")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    run_tests(bench=ap.parse_args().bench)
