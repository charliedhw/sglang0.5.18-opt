#!/usr/bin/env python3
"""8-GPU DeepEP low_latency microbenchmark (ROCSHMEM_BACKEND=ipc vs gda, eager & HIP Graph).

Example:
  ROCSHMEM_BACKEND=ipc python3 w4a8/microbench/bench_deepep_ipc.py
  ROCSHMEM_BACKEND=gda python3 w4a8/microbench/bench_deepep_ipc.py
"""
import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world_size: int, port: int):
    torch.cuda.set_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    from deep_ep import Buffer

    num_max_dispatch = int(os.environ.get("DEEPEP_MAX_M", "192"))
    hidden, num_experts, num_topk = 6144, 256, 8
    nvl_bytes = Buffer.get_low_latency_rdma_size_hint(
        num_max_dispatch, hidden, world_size, num_experts
    )
    buf = Buffer(
        dist.group.WORLD,
        num_nvl_bytes=0,
        num_rdma_bytes=nvl_bytes,
        low_latency_mode=True,
        num_qps_per_rank=num_experts // world_size,
    )

    for m in (6, 24, 96, 192):
        if m > num_max_dispatch:
            continue
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device="cuda") * 0.2
        topk_idx = torch.randint(0, num_experts, (m, num_topk), dtype=torch.int64, device="cuda")
        topk_wts = torch.softmax(torch.randn((m, num_topk), dtype=torch.float32, device="cuda"), dim=-1)

        def step():
            recv_x, recv_cnt, handle, _, _ = buf.low_latency_dispatch(
                x, topk_idx, num_max_dispatch, num_experts, use_fp8=False, round_scale=False, use_ue8m0=False
            )
            out, _, _ = buf.low_latency_combine(recv_x, topk_idx, topk_wts, handle, zero_copy=False)
            return out

        for _ in range(5):
            step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = step()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        dist.barrier()

        t0 = time.perf_counter()
        iters = 80
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rank == 0:
            backend = os.environ.get("ROCSHMEM_BACKEND", "default")
            print(
                f"[ROCSHMEM_BACKEND={backend}] M={m:3d}: "
                f"80 layers = {dt_ms:6.2f} ms ({dt_ms * 1e3 / iters:6.1f} us/layer), "
                f"finite={torch.isfinite(out_g).all().item()}"
            )

    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(8, 29541), nprocs=8, join=True)
