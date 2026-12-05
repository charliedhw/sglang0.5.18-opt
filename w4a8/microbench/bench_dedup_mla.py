#!/usr/bin/env python3
"""Standalone crossover benchmark: stock FlashMLA FP8 decode vs 4-layer amortized Dedup+MLS."""
import os
import time
import torch
import hcu_w4a8_ext
from flash_mla.flash_mla_interface import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)


def main():
    os.environ["FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV"] = "1"
    os.environ["FLASH_MLA_SPARSE_PAGE64_SPECIALIZE"] = "1"
    torch.manual_seed(42)

    num_pages, page_size = 512, 64
    total_slots = num_pages * page_size
    k_u8 = torch.empty((total_slots, 656), dtype=torch.uint8, device="cuda")
    k_u8[:, :512] = (torch.randn((total_slots, 512), device="cuda") * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    k_u8[:, 512:528] = (torch.rand((total_slots, 4), device="cuda") * 0.02 + 0.005).view(torch.uint8)
    k_u8[:, 528:656] = (torch.randn((total_slots, 64), device="cuda") * 0.2).view(torch.bfloat16).view(torch.uint8)
    kc = k_u8.view(num_pages, page_size, 1, 656).view(torch.float8_e4m3fn)

    bitmap = torch.zeros((total_slots // 32,), dtype=torch.int32, device="cuda")
    p2c = torch.zeros((total_slots,), dtype=torch.int32, device="cuda")
    ucnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
    sm_scale = 576**-0.5

    for bs in (2, 4, 6, 8, 16, 32):
        m_q = bs * 6
        q = (torch.randn((m_q, 1, 64, 576), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
        seqlens = torch.full((m_q,), 16384, dtype=torch.int32, device="cuda")
        # Simulate shared prefix + local suffix indices across speculative tokens
        shared = torch.randint(0, 8192, (bs, 1, 1536), dtype=torch.int32, device="cuda").expand(bs, 6, 1536)
        local = torch.randint(8192, total_slots, (bs, 6, 512), dtype=torch.int32, device="cuda")
        idx = torch.cat([shared, local], dim=-1).reshape(m_q, 1, 2048).contiguous()
        meta, splits = get_mla_metadata(seqlens, 64, 1, 64, True, 2048)
        empty_bt = torch.empty((m_q, 0), dtype=torch.int32, device="cuda")

        for _ in range(5):
            o_ref, _ = flash_mla_with_kvcache(
                q=q, k_cache=kc, block_table=empty_bt, cache_seqlens=seqlens,
                head_dim_v=512, tile_scheduler_metadata=meta, num_splits=splits,
                softmax_scale=sm_scale, indices=idx, is_fp8_kvcache=True,
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            flash_mla_with_kvcache(
                q=q, k_cache=kc, block_table=empty_bt, cache_seqlens=seqlens,
                head_dim_v=512, tile_scheduler_metadata=meta, num_splits=splits,
                softmax_scale=sm_scale, indices=idx, is_fp8_kvcache=True,
            )
        torch.cuda.synchronize()
        us_stock = (time.perf_counter() - t0) * 1e6 / 40

        max_u = min(total_slots, m_q * 2048)
        c2p = torch.zeros((max_u,), dtype=torch.int32, device="cuda")
        idx_out = torch.empty((m_q, 2048), dtype=torch.int32, device="cuda")
        kv_ws = torch.empty((max_u, 1, 576), dtype=torch.bfloat16, device="cuda")

        def run_4layers():
            hcu_w4a8_ext.dedup_prepare_and_gather(
                kc, idx[:, 0], bitmap, p2c, c2p, ucnt, idx_out, kv_ws.squeeze(1)
            )
            o0, _, _ = flash_mla_sparse_fwd(q[:, 0], kv_ws, idx_out.unsqueeze(1), sm_scale, 512)
            for _ in range(3):
                hcu_w4a8_ext.gather_only_dequant(kc, c2p, ucnt, kv_ws.squeeze(1))
                flash_mla_sparse_fwd(q[:, 0], kv_ws, idx_out.unsqueeze(1), sm_scale, 512)
            return o0

        o_dedup = run_4layers()
        cos = torch.nn.functional.cosine_similarity(
            o_ref[:, 0].flatten().float(), o_dedup.flatten().float(), dim=0
        ).item()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            run_4layers()
        torch.cuda.synchronize()
        us_dedup = (time.perf_counter() - t0) * 1e6 / 40
        print(
            f"bs={bs:2d} (M={m_q:3d}): stock={us_stock:6.1f} us/layer -> "
            f"Dedup+MLS={us_dedup:6.1f} us/layer ({us_stock / us_dedup:.2f}x), cos={cos:.6f}"
        )


if __name__ == "__main__":
    main()
