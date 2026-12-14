"""Fold a LoRA adapter into a copy of the base checkpoint, for evaluation with vLLM (issue #30).

The evaluation loads Qwen3.5-2B as its original multimodal checkpoint and uses only the language
model (`language_model_only=True`). The merged model must look the same to vLLM, so this script
keeps the checkpoint's files and tensor names and only changes the weights the adapter trained:
W' = W + (alpha / r) * B @ A, computed in fp32 and stored in fp16 (the dtype the evaluation
runs in; bf16 would round away part of the small update). Everything else is copied unchanged.

`stromdesk_merge.json` in the output records base model, revision and adapter, so the
evaluation can report them.

    python scripts/sft/merge_adapter.py \
        --adapter ~/runs/sft/demo-v1/final --out ~/models/sft-demo-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
ADAPTER_KEY = re.compile(r"base_model\.model\.model\.(layers\.\d+\..+)\.lora_([AB])\.weight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verify", action="store_true", help="compare logits with base + adapter (GPU)"
    )
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    base = Path(snapshot_download(MODEL, revision=REVISION))
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    lora: dict[str, dict[str, torch.Tensor]] = {}
    adapter_file = args.adapter / "adapter_model.safetensors"
    with safe_open(adapter_file, "pt") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open handles are not iterable
            m = ADAPTER_KEY.fullmatch(key)
            if not m:
                raise SystemExit(f"unexpected adapter tensor {key}")
            target = f"model.language_model.{m[1]}.weight"
            lora.setdefault(target, {})[m[2]] = f.get_tensor(key).float()

    args.out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for path in sorted(base.iterdir()):
        if path.suffix == ".safetensors":
            tensors = {}
            with safe_open(path, "pt") as f:
                metadata = f.metadata()
                for key in f.keys():  # noqa: SIM118 - safe_open handles are not iterable
                    w = f.get_tensor(key)
                    if key in lora:
                        a, b = lora[key]["A"], lora[key]["B"]
                        w = (w.float() + scale * (b @ a)).to(torch.float16)
                        merged += 1
                    tensors[key] = w.contiguous()
            save_file(tensors, args.out / path.name, metadata=metadata or {"format": "pt"})
        elif path.is_file():
            shutil.copyfile(path, args.out / path.name)
    if merged != len(lora):
        raise SystemExit(f"merged {merged} of {len(lora)} adapted weights")

    info = {
        "base_model": MODEL,
        "base_revision": REVISION,
        "adapter": str(args.adapter),
        "adapter_sha256": hashlib.sha256(adapter_file.read_bytes()).hexdigest(),
        "lora": {"r": config["r"], "alpha": config["lora_alpha"]},
        "merged_weights": merged,
        "merged_dtype": "float16",
    }
    if args.verify:
        info["verification"] = verify(args.adapter, args.out)
    (args.out / "stromdesk_merge.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def verify(adapter: Path, merged: Path) -> dict:
    """Logits of the merged model against base + adapter on one demonstrator conversation."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from stromdesk import splits
    from stromdesk.demonstrator import run_demonstrator
    from stromdesk.sft import openai_chat, tool_schemas

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    _, messages = run_demonstrator(splits.dev_seeds(1)[0])
    text = tok.apply_chat_template(
        openai_chat(messages), tools=tool_schemas(), tokenize=False, enable_thinking=False
    )
    ids = tok(text, return_tensors="pt")["input_ids"].cuda()

    def logits(model) -> torch.Tensor:
        with torch.no_grad():
            return model(input_ids=ids).logits[0, -512:].float().cpu()

    load = {"dtype": torch.float16, "device_map": "cuda"}
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, **load)
    untrained = logits(model)  # control: how far the adapter moves the model at all
    reference = logits(PeftModel.from_pretrained(model, adapter))
    del model
    torch.cuda.empty_cache()
    test = logits(AutoModelForCausalLM.from_pretrained(merged, **load))
    return {
        "tokens_compared": reference.shape[0],
        "top1_agreement": round((reference.argmax(-1) == test.argmax(-1)).float().mean().item(), 4),
        "max_abs_logit_diff": round((reference - test).abs().max().item(), 4),
        "control_base_top1_agreement": round(
            (reference.argmax(-1) == untrained.argmax(-1)).float().mean().item(), 4
        ),
        "control_base_max_abs_logit_diff": round((reference - untrained).abs().max().item(), 4),
    }


if __name__ == "__main__":
    main()
