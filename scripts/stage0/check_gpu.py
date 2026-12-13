"""Stage 0 check (issue #1): is the GPU usable for training, and in which precision?

Prints a JSON report: library versions, device, compute capability, memory, which
floating-point formats run natively, and measured fp16/fp32 matmul throughput.

Usage (inside WSL, project environment):
    uv run --extra train python scripts/stage0/check_gpu.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from pathlib import Path


def matmul_tflops(torch, dtype, n: int = 4096, iters: int = 20) -> float:
    """Throughput of an n x n matrix multiply in TFLOP/s (2 n^3 FLOPs per product)."""
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):  # warm-up: kernel selection and clocks
        a @ b
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / iters
    return 2 * n**3 / seconds / 1e12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the JSON report to this file")
    args = parser.parse_args()

    import torch

    report: dict = {
        "check": "gpu",
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        raise SystemExit("CUDA is not available")

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    major, minor = props.major, props.minor
    report |= {
        "device": props.name,
        "compute_capability": f"{major}.{minor}",
        "memory_total_gib": round(total / 2**30, 2),
        "memory_free_gib": round(free / 2**30, 2),
        "multiprocessors": props.multi_processor_count,
        # Native bf16 tensor cores arrive with Ampere (8.0). Below that, bf16 is emulated.
        "bf16_native": torch.cuda.is_bf16_supported(including_emulation=False),
        "fp16_matmul_tflops": round(matmul_tflops(torch, torch.float16), 2),
        "fp32_matmul_tflops": round(matmul_tflops(torch, torch.float32), 2),
        "sdpa_backends": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
        },
    }

    versions = {}
    for name in ("transformers", "peft", "trl", "accelerate", "bitsandbytes", "unsloth"):
        try:
            versions[name] = __import__(name).__version__
        except Exception as error:  # report, do not fail: this is a survey
            versions[name] = f"import failed: {type(error).__name__}: {error}"
    report["libraries"] = versions

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
