"""Stage 0 check (issue #2): does Qwen3.5-2B work in fp16 on a Turing GPU?

Three parts, one JSON report:
  1. generation: German and English requests with tools, non-thinking mode;
     tokens/s, peak memory, and whether a well-formed tool call comes out.
  2. numerics: the checkpoint is stored in bf16, we run fp16 (smaller range).
     Logits on a long German text must be finite, and fp16 on GPU must agree
     with fp32 on CPU.
  3. training: LoRA SFT for N steps in fp16 with loss scaling; loss curve,
     skipped (overflowing) steps, peak memory, step time.

Usage (inside WSL):
    uv run --extra train python scripts/stage0/check_qwen35.py \
        --out docs/results/stage0/exp-002-qwen35.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from datetime import date
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"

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
    },
    {
        "type": "function",
        "function": {
            "name": "submit_meter_reading",
            "description": "Record a meter reading in kWh for a market location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "malo_id": {"type": "string", "description": "11-digit market location ID"},
                    "value_kwh": {"type": "integer"},
                    "reading_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                },
                "required": ["malo_id", "value_kwh", "reading_date"],
            },
        },
    },
]

SYSTEM = {
    "de": "Du bist der KI-Kundenservice von Musterwerk Energie. Prüfe die Identität, bevor du "
    "Daten liest oder änderst. Antworte auf Deutsch.",
    "en": "You are the AI customer service of Musterwerk Energie. Verify identity before reading "
    "or changing data. Reply in English.",
}

PROMPTS = {
    "de": "Hallo, ich möchte meinen Zählerstand melden: 12.345 kWh. Meine Kundennummer ist "
    "K-1234567, geboren am 03.05.1988.",
    "en": "Hi, I'd like to submit my meter reading: 12,345 kWh. My customer number is K-1234567, "
    "born 3 May 1988.",
}

LONG_DE = (
    "Sehr geehrte Damen und Herren, ich ziehe zum ersten März in eine neue Wohnung in Bremen um "
    "und möchte wissen, ob mein Stromvertrag mitgenommen werden kann. Mein aktueller Zählerstand "
    "beträgt 23.456 Kilowattstunden, abgelesen am heutigen Morgen. Außerdem ist mir aufgefallen, "
    "dass mein monatlicher Abschlag von 84 Euro im Vergleich zu meinem Verbrauch zu hoch ist. "
) * 6

TOOL_CALL = re.compile(r"<tool_call>\s*<function=([\w_]+)>(.*?)</function>\s*</tool_call>", re.S)


def chat(tok, lang: str, prompt: str, answer: dict | None = None) -> str:
    messages = [{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": prompt}]
    if answer is not None:
        messages.append({"role": "assistant", "content": "", "tool_calls": [answer]})
    return tok.apply_chat_template(
        messages,
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=answer is None,
        enable_thinking=False,
    )


def part_generation(torch, tok, model) -> dict:
    results = {}
    warm = tok(chat(tok, "en", PROMPTS["en"]), return_tensors="pt").to("cuda")
    model.generate(**warm, max_new_tokens=8, do_sample=False)  # keep first-call setup out of timing
    for lang, prompt in PROMPTS.items():
        text = chat(tok, lang, prompt)
        ids = tok(text, return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.generate(**ids, max_new_tokens=160, do_sample=False)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new = out[0, ids["input_ids"].shape[1] :]
        reply = tok.decode(new, skip_special_tokens=False)
        call = TOOL_CALL.search(reply)
        results[lang] = {
            "prompt_tokens": int(ids["input_ids"].shape[1]),
            "new_tokens": int(new.shape[0]),
            "tokens_per_s": round(new.shape[0] / seconds, 2),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "tool_call": call.group(1) if call else None,
            "reply": reply,
        }
    return results


def part_numerics(torch, tok, model, model_cls) -> dict:
    ids = tok(LONG_DE, return_tensors="pt")
    with torch.no_grad():
        fp16 = model(**ids.to("cuda")).logits.float().cpu()
    finite = bool(torch.isfinite(fp16).all())
    cpu = model_cls.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    with torch.no_grad():
        fp32 = cpu(**ids.to("cpu")).logits.float()
    del cpu
    lp16, lp32 = fp16.log_softmax(-1), fp32.log_softmax(-1)
    top1 = (fp16.argmax(-1) == fp32.argmax(-1)).float().mean().item()
    return {
        "tokens": int(ids["input_ids"].shape[1]),
        "fp16_logits_finite": finite,
        "top1_agreement_fp16_vs_fp32": round(top1, 4),
        "max_abs_logprob_diff": round((lp16 - lp32).abs().max().item(), 4),
        "mean_kl_fp32_to_fp16": round((lp32.exp() * (lp32 - lp16)).sum(-1).mean().item(), 6),
    }


def toy_example(rng: random.Random) -> tuple[str, dict]:
    lang = rng.choice(["de", "en"])
    kwh = rng.randint(1_000, 99_999)
    cid = f"K-{rng.randint(1_000_000, 9_999_999)}"
    day = f"1988-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}"
    if lang == "de":
        prompt = f"Hallo, Zählerstand {kwh:,} kWh. Kundennummer {cid}, geboren {day}.".replace(
            ",", "."
        )
    else:
        prompt = f"Hello, meter reading {kwh:,} kWh. Customer number {cid}, born {day}."
    answer = {
        "type": "function",
        "function": {
            "name": "verify_identity",
            "arguments": {"customer_id": cid, "birth_date": day},
        },
    }
    return lang, {"prompt": prompt, "answer": answer}


def part_training(torch, tok, model, steps: int) -> dict:
    from peft import LoraConfig, get_peft_model

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear"),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    adapter_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})

    rng = random.Random(0)
    batches = []
    for _ in range(64):
        lang, ex = toy_example(rng)
        prefix = chat(tok, lang, ex["prompt"])
        full = chat(tok, lang, ex["prompt"], ex["answer"])
        ids = tok(full, return_tensors="pt")["input_ids"]
        labels = ids.clone()
        labels[:, : len(tok(prefix)["input_ids"])] = -100  # loss on the answer only
        batches.append((ids, labels))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, times, skipped = [], [], 0
    for step in range(steps):
        ids, labels = batches[step % len(batches)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        skipped += int(scaler.get_scale() < scale_before)
        losses.append(round(loss.item(), 4))

    return {
        "steps": steps,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "adapter_dtypes": adapter_dtypes,
        "seq_tokens_mean": round(statistics.mean(b[0].shape[1] for b in batches), 1),
        "loss_first10_mean": round(statistics.mean(losses[:10]), 4),
        "loss_last10_mean": round(statistics.mean(losses[-10:]), 4),
        "nan_or_inf_losses": sum(1 for x in losses if x != x or x in (float("inf"), float("-inf"))),
        "overflow_skipped_steps": skipped,
        "step_seconds_median": round(statistics.median(times[5:]), 3),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "losses": losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report: dict = {
        "check": "qwen35-2b-fp16",
        "date": date.today().isoformat(),
        "model": MODEL,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "attn_implementation": "sdpa",
    }
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model_cls = AutoModelForCausalLM
    load = dict(revision=REVISION, dtype=torch.float16, attn_implementation="sdpa")
    start = time.perf_counter()
    model = model_cls.from_pretrained(MODEL, device_map="cuda", **load)
    report["load_seconds"] = round(time.perf_counter() - start, 1)
    report["model_class"] = type(model).__name__
    report["weights_memory_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)

    report["generation"] = part_generation(torch, tok, model)
    report["numerics"] = part_numerics(torch, tok, model, model_cls)

    del model  # free the inference copy before loading a fresh one for training
    torch.cuda.empty_cache()
    model = model_cls.from_pretrained(MODEL, device_map="cuda", **load)
    report["training"] = part_training(torch, tok, model, args.steps)

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
