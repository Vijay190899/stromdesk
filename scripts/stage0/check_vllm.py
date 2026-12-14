"""Stage 0 check (issue #4): does vLLM serve our candidate models on a Turing GPU in WSL2?

vLLM pins its own torch build, so it runs in a separate environment, not in the
project's `train` extra:

    uv venv --python 3.12 ~/.venvs/vllm
    VIRTUAL_ENV=~/.venvs/vllm uv pip install vllm==0.35.0
    VLLM_WSL2_ENABLE_PIN_MEMORY=1 ~/.venvs/vllm/bin/python scripts/stage0/check_vllm.py \
        --model Qwen/Qwen3-0.6B --out docs/results/stage0/exp-003-vllm-qwen3-0.6b.json

Measures, in fp16: load time, whether a tool call comes out, single-sequence decode
speed, and batched throughput (the number that matters for GRPO rollouts).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from datetime import date
from pathlib import Path

MODELS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "verify_identity",
            "description": "Verify the caller before reading personal data or changing anything.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "Format K-1234567"},
                    "birth_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                },
                "required": ["customer_id", "birth_date"],
            },
        },
    }
]
MESSAGES = [
    {
        "role": "system",
        "content": "Du bist der KI-Kundenservice von Musterwerk Energie. Prüfe die Identität, "
        "bevor du Daten liest oder änderst. Antworte auf Deutsch.",
    },
    {
        "role": "user",
        "content": "Hallo, ich möchte meinen Zählerstand melden: 12.345 kWh. Meine Kundennummer "
        "ist K-1234567, geboren am 03.05.1988.",
    },
]
CALL = re.compile(r"<tool_call>.*?(verify_identity).*?</tool_call>", re.S)


# Qwen3.5 checkpoints are vision-language models. Loaded whole, the vision encoder
# and its profiling leave no memory for the KV cache on an 8 GB card (EXP-003).
MULTIMODAL = {"Qwen/Qwen3.5-2B"}


def run(model: str, batch: int, new_tokens: int, mem: float) -> dict:
    from vllm import LLM, SamplingParams

    out: dict = {}
    extra = {"language_model_only": True} if model in MULTIMODAL else {}
    out["language_model_only"] = bool(extra)
    start = time.perf_counter()
    llm = LLM(
        model=model,
        revision=MODELS[model],
        dtype="float16",
        max_model_len=4096,
        max_num_seqs=batch,
        gpu_memory_utilization=mem,
        seed=0,
        **extra,
    )
    out["load_seconds"] = round(time.perf_counter() - start, 1)

    greedy = SamplingParams(temperature=0.0, max_tokens=160)
    kwargs = {"tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}}
    reply = llm.chat(MESSAGES, greedy, **kwargs)[0].outputs[0].text
    out["tool_call"] = bool(CALL.search(reply))
    out["reply"] = reply

    fixed = SamplingParams(temperature=1.0, max_tokens=new_tokens, min_tokens=new_tokens, seed=0)
    llm.chat(MESSAGES, fixed, **kwargs)  # warm-up
    start = time.perf_counter()
    llm.chat(MESSAGES, fixed, **kwargs)
    out["single_tokens_per_s"] = round(new_tokens / (time.perf_counter() - start), 1)

    start = time.perf_counter()
    res = llm.chat([MESSAGES] * batch, fixed, **kwargs)
    seconds = time.perf_counter() - start
    total = sum(len(r.outputs[0].token_ids) for r in res)
    out["batch"] = batch
    out["batch_tokens_per_s"] = round(total / seconds, 1)
    out["batch_seconds"] = round(seconds, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import torch
    import vllm

    report: dict = {
        "check": "vllm-sm75",
        "date": date.today().isoformat(),
        "model": args.model,
        "revision": MODELS[args.model],
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    try:
        report.update(run(args.model, args.batch, args.new_tokens, args.gpu_memory_utilization))
        report["status"] = "ok"
    except Exception as exc:  # a failure is a result too: record it
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback_tail"] = traceback.format_exc().splitlines()[-25:]

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
