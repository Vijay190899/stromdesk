# Running on a rented GPU

How a job runs on a rented machine, with RunPod as the example. Rules and budget: [COMPUTE](COMPUTE.md). Scripts: `scripts/gpu/`.

## Protection against running costs

A machine left running overnight costs more than most experiments. Three independent limits apply to every job:

1. **Prepaid credit.** Automatic top-up stays off, so the balance is the most that can be lost.
2. **Stop time in the console** (Edit Pod → Lifecycle → "Stop automatically"). It works even if the machine hangs.
3. **The scripts.** `model_customer.sh` stops the machine when it finishes or fails, and `deadline.sh HOURS` stops it at a fixed time.

A stopped machine still costs its storage ($0.20 per GB and month). It is deleted once the results have been copied.

## Machine for EXP-018

| Setting | Value |
|---|---|
| GPU | 1 × L40S 48 GB, Secure Cloud |
| Template | Runpod PyTorch (has SSH) |
| Volume disk (`/workspace`) | 150 GB; keeps its data when the machine stops |
| Container disk | 20 GB |
| Ports | TCP 22 (needed for copying files) |
| Stop time | 9 hours after the start |

## Steps

On the machine:

```bash
cd /workspace && mkdir -p adapters results && git clone https://github.com/Vijay190899/stromdesk
bash stromdesk/scripts/gpu/deadline.sh 8.5
```

On the workstation, copy the two LoRA adapters (about 70 MB each):

```bash
scp -P PORT -r ~/runs/sft/demo-v1/final root@HOST:/workspace/adapters/demo-v1
scp -P PORT -r ~/runs/sft/demo-v2/final root@HOST:/workspace/adapters/demo-v2
```

On the machine again:

```bash
cd /workspace/stromdesk
bash scripts/gpu/setup.sh
nohup bash scripts/gpu/model_customer.sh > /workspace/results/run.log 2>&1 &
```

The job skips finished steps, so the last command can be repeated after an interruption. Copy `/workspace/results` to the workstation while the job runs and once more after it ends. Enter the cost in [COMPUTE](COMPUTE.md#cost-log) and delete the machine.
