"""LoRA SFT of Qwen3.5-2B in fp16 on the workstation GPU (issue #30).

A plain PyTorch loop over PEFT, not TRL's SFTTrainer, for one reason: memory. A conversation is
about 3,000 tokens and the vocabulary about 248,000, so full logits in fp32 would take about
3 GB of the 8 GB card. Only about 8 % of the tokens are the agent's own, so the loop asks the
model for logits at those positions only (`logits_to_keep`), which keeps them under 0.5 GB.

Recipe (validated in EXP-002): base weights in fp16, LoRA adapters in fp32, `torch.autocast`
fp16 with a GradScaler, gradient checkpointing, AdamW, gradient clipping at 1.0. Batch size 1
with gradient accumulation; the loss is the mean over the trained tokens of the accumulated
conversations.

    uv run python scripts/sft/train_sft.py --data ~/data/sft/demo-v1.jsonl \
        --val ~/data/sft/demo-v1-val.jsonl --out ~/runs/sft/demo-v1 --log docs/results/stage4/...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import time
from datetime import date
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def load_rows(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return rows[:limit] if limit else rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--benchmark", choices=["0.1", "0.2"], default="0.1", help="whose tools the prompt lists"
    )
    parser.add_argument("--val", type=Path, help="held-out conversations for validation loss")
    parser.add_argument("--out", type=Path, required=True, help="adapter directory")
    parser.add_argument("--log", type=Path, help="JSON summary of the run")
    parser.add_argument("--limit", type=int, help="first N conversations (smoke runs)")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, help="optimizer steps (overrides --epochs)")
    parser.add_argument("--accum", type=int, default=8, help="conversations per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=20, help="warm-up steps")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--init-scale",
        type=float,
        default=2.0**10,
        help="GradScaler start (default 2^16 overflows)",
    )
    parser.add_argument("--save-every", type=int, default=100, help="optimizer steps")
    parser.add_argument("--val-every", type=int, default=100, help="optimizer steps")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from stromdesk.sft import encode, tool_schemas

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if args.benchmark == "0.2":
        from stromdesk.v02.env import StromdeskEnv as env_class
    tools = tool_schemas(env_class if args.benchmark == "0.2" else None)

    def tensors(rows: list[dict]) -> list[tuple]:
        out = []
        for row in rows:
            enc = encode(tok, row["messages"], tools)
            ids = torch.tensor(enc["input_ids"])
            labels = torch.tensor(enc["labels"])
            keep = (labels[1:] != -100).nonzero().squeeze(1)  # positions that predict a target
            out.append((ids, keep, ids[keep + 1]))
        return out

    t0 = time.perf_counter()
    train = tensors(load_rows(args.data, args.limit))
    val = tensors(load_rows(args.val, None)) if args.val else []
    encode_seconds = time.perf_counter() - t0

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)

    steps = args.max_steps or math.ceil(len(train) * args.epochs / args.accum)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:  # linear warm-up, then cosine decay to 10 %
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    scaler = torch.amp.GradScaler("cuda", init_scale=args.init_scale)

    def loss_sum(ids, keep, targets):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids[None].cuda(), logits_to_keep=keep.cuda()).logits[0]
        return torch.nn.functional.cross_entropy(logits.float(), targets.cuda(), reduction="sum")

    def validate() -> float | None:
        if not val:
            return None
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for ids, keep, targets in val:
                total += loss_sum(ids, keep, targets).item()
                n += len(targets)
        model.train()
        return round(total / n, 4)

    order = []
    while len(order) < steps * args.accum:
        epoch = list(range(len(train)))
        random.shuffle(epoch)
        order += epoch

    args.out.mkdir(parents=True, exist_ok=True)
    history, times, skipped = [], [], 0
    val_history = [{"step": 0, "val_loss": validate()}] if val else []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch = [train[i] for i in order[step * args.accum : (step + 1) * args.accum]]
        n_tokens = sum(len(b[2]) for b in batch)
        total = 0.0
        for ids, keep, targets in batch:
            loss = loss_sum(ids, keep, targets) / n_tokens
            scaler.scale(loss).backward()
            total += loss.item()
        scale_before = scaler.get_scale()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        skipped += int(scaler.get_scale() < scale_before)
        history.append(
            {
                "step": step + 1,
                "loss": round(total, 4),
                "lr": round(lr_at(step), 7),
                "grad_norm": round(grad_norm, 3),
                "scale": scale_before,
                "seconds": round(times[-1], 2),
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if (step + 1) % args.val_every == 0 and step + 1 < steps and val:
            val_history.append({"step": step + 1, "val_loss": validate()})
            print(json.dumps(val_history[-1]), flush=True)
        if (step + 1) % args.save_every == 0:
            model.save_pretrained(args.out / f"step-{step + 1}")
    if val:
        val_history.append({"step": steps, "val_loss": validate()})
        print(json.dumps(val_history[-1]), flush=True)
    model.save_pretrained(args.out / "final")

    summary = {
        "run": args.out.name,
        "git_sha": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "date": date.today().isoformat(),
        "base_model": f"{MODEL}@{REVISION}",
        "data": str(args.data.name),
        "benchmark": args.benchmark,
        "conversations": len(train),
        "val_conversations": len(val),
        "optimizer_steps": steps,
        "conversations_per_step": args.accum,
        "epochs": round(steps * args.accum / len(train), 3),
        "lora": {"rank": args.rank, "alpha": args.alpha, "dropout": 0.0, "targets": "all-linear"},
        "trainable_params": trainable,
        "lr": args.lr,
        "warmup_steps": args.warmup,
        "schedule": "linear warm-up, cosine decay to 10 %",
        "precision": "fp16 base, fp32 adapters, autocast fp16 + GradScaler",
        "seed": args.seed,
        "encode_seconds": round(encode_seconds, 1),
        "step_seconds_median": round(statistics.median(times), 2),
        "train_hours": round(sum(times) / 3600, 3),
        "init_scale": args.init_scale,
        "overflow_skipped_steps": skipped,
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "hardware": torch.cuda.get_device_name(0),
        "loss_first10_mean": round(statistics.mean(h["loss"] for h in history[:10]), 4),
        "loss_last10_mean": round(statistics.mean(h["loss"] for h in history[-10:]), 4),
        "val": val_history,
        "history": history,
    }
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
