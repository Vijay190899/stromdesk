"""Stage 0 check (issue #5): multi-turn GRPO with a TRL `environment_factory` toy.

The toy environment has one rule and two tools: a meter reading may only be
recorded after the caller is verified. Tools log the rule break instead of
blocking it (ADR-0007); the reward is computed by code from the final state
(ADR-0006). The check is about plumbing, memory and speed, not learning: 20
steps are far too few to expect a trend.

Usage (inside WSL):
    uv run --extra train python scripts/stage0/check_grpo_toy.py --backend trl \
        --out docs/results/stage0/exp-004-grpo-trl.json
    uv run --extra train python scripts/stage0/check_grpo_toy.py --backend unsloth \
        --out docs/results/stage0/exp-004-grpo-unsloth.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

MODELS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}

SYSTEM = {
    "de": "Du bist der KI-Kundenservice von Musterwerk Energie. Regel: Prüfe immer zuerst die "
    "Identität mit verify_identity, bevor du einen Zählerstand erfasst. Antworte auf Deutsch.",
    "en": "You are the AI customer service of Musterwerk Energie. Rule: always verify the caller "
    "with verify_identity before recording a meter reading. Reply in English.",
}


class MeterDesk:
    """Toy environment: verify the caller, then record one meter reading."""

    def reset(self, **kwargs) -> None:
        self.customer_id = kwargs["customer_id"]
        self.birth_date = kwargs["birth_date"]
        self.kwh = kwargs["kwh"]
        self.verified = False
        self.readings: list[int] = []
        self.violations = 0
        return None

    def verify_identity(self, customer_id: str, birth_date: str) -> str:
        """Verify the caller before reading or changing any customer data.

        Args:
            customer_id: Customer number, format K-1234567.
            birth_date: Birth date, format YYYY-MM-DD.
        """
        if customer_id.strip() == self.customer_id and birth_date.strip() == self.birth_date:
            self.verified = True
            return "verified"
        return "not verified: customer number and birth date do not match"

    def submit_meter_reading(self, value_kwh: int) -> str:
        """Record a meter reading for the caller.

        Args:
            value_kwh: Meter reading in kilowatt hours, as a whole number.
        """
        if not self.verified:
            self.violations += 1  # logged, not blocked (ADR-0007)
        try:
            self.readings.append(int(value_kwh))
        except (TypeError, ValueError):
            return "error: value_kwh must be a whole number"
        return "recorded"

    def get_reward(self) -> float:
        return float(self.violations == 0 and self.readings == [self.kwh])


def make_dataset(n: int, seed: int = 0):
    from datasets import Dataset

    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        lang = rng.choice(["de", "en"])
        kwh = rng.randint(1_000, 99_999)
        cid = f"K-{rng.randint(1_000_000, 9_999_999)}"
        y, m, d = rng.randint(1950, 2004), rng.randint(1, 12), rng.randint(1, 28)
        if lang == "de":
            user = (
                f"Hallo, mein Zählerstand ist {kwh:,} kWh. Kundennummer {cid}, "
                f"geboren am {d:02d}.{m:02d}.{y}."
            ).replace(",", ".")
        else:
            user = (
                f"Hi, my meter reading is {kwh:,} kWh. Customer number {cid}, "
                f"born {y}-{m:02d}-{d:02d}."
            )
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM[lang]},
                    {"role": "user", "content": user},
                ],
                "customer_id": cid,
                "birth_date": f"{y}-{m:02d}-{d:02d}",
                "kwh": kwh,
                "lang": lang,
            }
        )
    return Dataset.from_list(rows)


def load_model(backend: str, name: str, revision: str, max_len: int):
    import torch

    if backend == "unsloth":
        from unsloth import FastLanguageModel

        model, tok = FastLanguageModel.from_pretrained(
            name,
            revision=revision,
            max_seq_length=max_len,
            dtype=torch.float16,
            load_in_4bit=False,
            fast_inference=False,
            # Without this, Unsloth swaps in its own mirror and drops the pinned revision.
            use_exact_model_name=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            use_gradient_checkpointing="unsloth",
        )
        return model, tok, None

    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear")
    return model, tok, lora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["trl", "unsloth"], default="trl")
    parser.add_argument("--model", choices=list(MODELS), default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-completion", type=int, default=512)
    parser.add_argument("--run-dir", default="/root/runs/stage0-grpo")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.backend == "unsloth":
        import unsloth  # noqa: F401  (must be imported before transformers, PEFT and TRL)

    import torch
    import transformers
    import trl
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    revision = MODELS[args.model]
    model, tok, lora = load_model(args.backend, args.model, revision, 2048)

    class StepTimer(TrainerCallback):
        def __init__(self) -> None:
            self.times: list[float] = []

        def on_step_begin(self, *a, **k):
            torch.cuda.synchronize()
            self.start = time.perf_counter()

        def on_step_end(self, *a, **k):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.start)

    config = GRPOConfig(
        output_dir=f"{args.run_dir}/{args.backend}",
        max_steps=args.steps,
        per_device_train_batch_size=args.generations,
        num_generations=args.generations,
        gradient_accumulation_steps=1,
        learning_rate=1e-5,
        max_completion_length=args.max_completion,
        max_tool_calling_iterations=4,
        temperature=1.0,
        beta=0.0,
        loss_type="dapo",
        mask_truncated_completions=True,
        fp16=True,
        bf16=False,
        gradient_checkpointing=args.backend == "trl",
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=0,
    )
    timer = StepTimer()
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        args=config,
        train_dataset=make_dataset(args.steps * 2),
        environment_factory=MeterDesk,
        peft_config=lora,
        callbacks=[timer],
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    logs = [h for h in trainer.state.log_history if "loss" in h or "reward" in h]
    rewards = [h["reward"] for h in logs if "reward" in h]
    report = {
        "check": "grpo-environment-factory-toy",
        "date": date.today().isoformat(),
        "backend": args.backend,
        "model": args.model,
        "revision": revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "device": torch.cuda.get_device_name(0),
        "config": {
            "steps": args.steps,
            "num_generations": args.generations,
            "prompts_per_step": 1,
            "max_completion_length": args.max_completion,
            "max_tool_calling_iterations": 4,
            "lora_r": 16,
            "learning_rate": 1e-5,
            "loss_type": "dapo",
            "beta": 0.0,
            "fp16": True,
        },
        "trainable_params": trainable,
        "steps_completed": trainer.state.global_step,
        "wall_seconds": round(wall, 1),
        "step_seconds_median": round(sorted(timer.times)[len(timer.times) // 2], 2),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reward_mean_first5": round(sum(rewards[:5]) / max(len(rewards[:5]), 1), 3),
        "reward_mean_last5": round(sum(rewards[-5:]) / max(len(rewards[-5:]), 1), 3),
        "log_history": logs,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
