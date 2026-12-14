"""Stage 1 smoke test (issue #14): GRPO on the real stromdesk environment through TRL.

Not a training run: a few steps to show that `StromdeskEnv` works as a TRL
`environment_factory` (tools, customer turns, closing message, reward) and to
measure memory and step time with real prompts (policy + 12 tool schemas,
about 2,400 tokens).

Usage (inside WSL):
    uv run --extra train python scripts/stage1/smoke_grpo.py --steps 3 \
        --out docs/results/stage1/smoke-grpo-qwen35-2b.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage0"))
from check_grpo_toy import MODELS, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), default="Qwen/Qwen3.5-2B")
    parser.add_argument("--backend", choices=["trl", "unsloth"], default="unsloth")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-completion", type=int, default=1536)
    parser.add_argument("--max-tool-iterations", type=int, default=12)
    parser.add_argument("--run-dir", default="/root/runs/stage1-smoke")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.backend == "unsloth":
        import unsloth  # noqa: F401  (must be imported before trl)
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from stromdesk import env as stromdesk_env

    episodes: list[dict] = []

    def reward(completions, environments, **kwargs):
        values = stromdesk_env.reward(completions, environments, **kwargs)
        for e in environments:
            r = e.result
            episodes.append(
                {
                    "task": e.task.task_id,
                    "intent": e.task.intent,
                    "complications": list(e.task.complications),
                    "language": e.task.language,
                    "reward": r.reward,
                    "gates": [r.g_policy, r.g_state, r.g_communication],
                    "violations": [v.clause for v in r.violations],
                    "missing_facts": r.missing_facts,
                    **r.diagnostics,
                    "messages": [[m.role, m.text] for m in e.episode.messages],
                    "calls": [c.name for c in e.episode.calls],
                }
            )
        return values

    reward.__name__ = "stromdesk"
    seeds = range(args.steps)  # one prompt per step
    data = Dataset.from_list(stromdesk_env.dataset_rows(seeds))
    model, tok, lora = load_model(
        args.backend, args.model, MODELS[args.model], 2400 + args.max_completion + 256
    )

    times: list[float] = []

    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        def on_step_begin(self, *a, **k):
            self.t = time.perf_counter()

        def on_step_end(self, *a, **k):
            times.append(time.perf_counter() - self.t)

    config = GRPOConfig(
        output_dir=args.run_dir,
        max_steps=args.steps,
        per_device_train_batch_size=args.generations,
        num_generations=args.generations,
        max_completion_length=args.max_completion,
        max_tool_calling_iterations=args.max_tool_iterations,
        chat_template_kwargs={"enable_thinking": False},
        temperature=1.0,
        learning_rate=1e-5,
        loss_type="dapo",
        beta=0.0,
        fp16=True,
        bf16=False,
        mask_truncated_completions=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=0,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        args=config,
        train_dataset=data,
        reward_funcs=[reward],
        environment_factory=stromdesk_env.StromdeskEnv,
        peft_config=lora,
        callbacks=[StepTimer()],
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - start

    import transformers
    import trl

    report = {
        "check": "stage1-grpo-smoke",
        "date": date.today().isoformat(),
        "backend": args.backend,
        "model": args.model,
        "revision": MODELS[args.model],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "device": torch.cuda.get_device_name(0),
        "config": {
            "steps": args.steps,
            "num_generations": args.generations,
            "max_completion_length": args.max_completion,
            "max_tool_calling_iterations": args.max_tool_iterations,
        },
        "steps_completed": len(times),
        "wall_seconds": round(wall, 1),
        "step_seconds": [round(t, 1) for t in times],
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "mean_reward": round(sum(e["reward"] for e in episodes) / max(len(episodes), 1), 3),
        "episodes": episodes,
        "log_history": trainer.state.log_history,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    print(text[:3000])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
