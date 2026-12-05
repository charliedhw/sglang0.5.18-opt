#!/usr/bin/env python3
"""Build custom gfx938 HIP extension hcu_w4a8_ext.so and install into site-packages."""
import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import time


def main():
    ap = argparse.ArgumentParser(description="Build hcu_w4a8_ext.so for gfx938")
    ap.add_argument(
        "--arch",
        default=os.environ.get("PYTORCH_ROCM_ARCH", "gfx938"),
        help="Target offload architecture (default: gfx938)",
    )
    ap.add_argument(
        "--hipcc",
        default=os.environ.get("HIPCC", "/opt/dtk/bin/hipcc"),
        help="Path to hipcc compiler",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if hcu_w4a8_ext.so already exists in site-packages",
    )
    args = ap.parse_args()

    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    here = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(here, "csrc", "hcu_w4a8_ext.cu")
    local_so = os.path.join(here, "hcu_w4a8_ext.so")
    purelib = sysconfig.get_paths()["purelib"]
    installed_so = os.path.join(purelib, "hcu_w4a8_ext.so")

    if not args.force and os.path.isfile(installed_so):
        if os.path.getmtime(installed_so) >= os.path.getmtime(cu_path):
            print(f"[build] up-to-date {installed_so} found (pass --force to rebuild)")
            return

    hipcc = args.hipcc if os.path.isfile(args.hipcc) else (shutil.which("hipcc") or args.hipcc)
    incs = [f"-I{p}" for p in include_paths("cuda")] + [f"-I{sysconfig.get_path('include')}"]
    libs = [f"-L{p}" for p in library_paths("cuda")]
    cmd = [
        hipcc,
        "-shared",
        "-fPIC",
        "-O3",
        "-std=c++17",
        f"--offload-arch={args.arch}",
        "-D__HIP_PLATFORM_AMD__=1",
        "-DUSE_ROCM=1",
        "-Rpass-analysis=kernel-resource-usage",
        cu_path,
        "-o",
        local_so,
        *incs,
        *libs,
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_hip",
        "-lc10",
        "-lc10_hip",
        "-ltorch_python",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if any(k in line for k in ("Function Name", "VGPRs:", "ScratchSize", "Occupancy", "Spill:", "error:")):
            print(" ", line)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-2000:] + "\n")
        sys.exit(proc.returncode)

    shutil.copy2(local_so, installed_so)
    print(f"[build] built {local_so} in {dt:.2f}s and installed -> {installed_so}")


if __name__ == "__main__":
    main()
