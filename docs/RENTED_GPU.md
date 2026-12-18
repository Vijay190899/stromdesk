# Running on a rented GPU

How a job runs on a rented machine, with RunPod as the example. Rules and budget: [COMPUTE](COMPUTE.md). Scripts: `scripts/gpu/`.

## Protection against running costs

A machine left running overnight costs more than most experiments. Three independent limits apply to every job:

1. **Prepaid credit.** Automatic top-up stays off, so the balance is the most that can be lost.
2. **Stop time in the console** (Edit Pod → Lifecycle → "Stop automatically"). It works even if the machine hangs. The option is not offered for every Pod; then only the other two limits apply.
3. **The scripts.** `model_customer.sh` stops the machine when it finishes or fails, and `deadline.sh HOURS` stops it at a fixed time.

A stopped machine still costs its storage ($0.20 per GB and month). It is deleted once the results have been copied.

## Machine for EXP-018

| Setting | Value |
|---|---|
| GPU | 1 × L40S 48 GB, Secure Cloud |
| Template | Runpod PyTorch (has SSH) |
| Volume disk (`/workspace`) | 150 GB; keeps its data when the machine stops |
| Container disk | 50 GB (the template's minimum) |
| Ports | TCP 22 (needed for copying files) |
| Stop time | 9 hours after the start |

## Steps

On the machine:

```bash
cd /workspace && mkdir -p adapters results && git clone https://github.com/Vijay190899/stromdesk
bash stromdesk/scripts/gpu/deadline.sh 8.5
```

On the workstation, copy the five LoRA adapters (about 70 MB each):

```bash
for run in demo-v3-s0 demo-v3-s1 demo-v3-s2 demo-v2 demo-v2-s1; do
  scp -P PORT -r ~/runs/sft/$run/final root@HOST:/workspace/adapters/$run
done
```

On the machine again:

```bash
cd /workspace/stromdesk
export PY=/root/venvs/vllm/bin/python UV_CACHE_DIR=/root/uv-cache   # see below
bash scripts/gpu/setup.sh
nohup bash scripts/gpu/model_customer.sh > /workspace/results/run.log 2>&1 &
```

`/workspace` can be a network disk, which is slow with the many small files of a Python environment, so the environment goes to the container disk. After a stop, `setup.sh` has to run again; models and results are kept.

The job skips finished steps, so the last command can be repeated after an interruption. Copy `/workspace/results` to the workstation while the job runs and once more after it ends. Enter the cost in [COMPUTE](COMPUTE.md#cost-log) and delete the machine.

## Queues of your own

Run each evaluation through [`eval_job.sh`](../scripts/gpu/eval_job.sh), not `run_eval.py` directly: it stops vLLM's engine with the run, enforces a time limit and reports success only if the result file exists ([FAIL-002](failures/FAIL-002-failed-runs-logged-as-ok.md), [FAIL-003](failures/FAIL-003-orphaned-engines-held-the-gpu.md)).

```bash
bash scripts/gpu/eval_job.sh v02/dev-qwen3.5-9b 120 --benchmark 0.2 --model Qwen/Qwen3.5-9B --gpu-memory-utilization 0.85
```
