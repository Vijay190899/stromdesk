# FAIL-003: Stopped evaluations left their inference engines on the GPU

- **Date:** 2026-12-18
- **Severity:** medium (two runs lost, about an hour of rented GPU time)
- **Related:** [EXP-021](../experiments/EXP-021-v02-first-contact.md), [EXP-022](../experiments/EXP-022-plain-answers.md), [FAIL-002](FAIL-002-failed-runs-logged-as-ok.md)

## Summary

Two evaluations on the rented GPU were stopped on purpose: one at 21:50 UTC because the contact mode had changed, and Qwen3.5-9B on v0.2 at a time limit at 00:30, to leave room for the queued jobs. Only the Python main process was killed. vLLM runs the model in a separate engine process, and both engines stayed alive, holding 6 and 27 GB of GPU memory. The next job, the repeated acceptance check of the model customer, failed at start with "CUDA out of memory". The phrase writing after it failed the same way and logged "exit 0" (the bug of FAIL-002, in a script that had not been fixed).

## Impact

- The first v0.2 run of Qwen3.5-9B (2 h 50 min) produced no result.
- Every run between 21:50 and 22:35 shared the GPU with 6 GB that nobody used.
- The acceptance check and the phrase writing started about 6 minutes late, after a manual clean-up.

## Root cause

`kill PID` of the evaluation script does not reach the engine process vLLM starts. The committed server script (`customer_server.sh`) starts its server in its own process group and stops the group, and the workstation does the same for evaluations. The queues for this rental were written by hand on the machine, and they did not.

## Detection

The out-of-memory message of the next job, which listed the memory held by the two old processes.

## Fix

The engine processes were stopped by their process IDs, and both jobs were restarted. Their status is now judged by the result file.

## Prevention

[`eval_job.sh`](../../scripts/gpu/eval_job.sh) runs one evaluation the way it should have been done: in its own process group, with a time limit it enforces itself, optionally only on an empty GPU, and with success judged by the result file. Queues on a rented machine call it instead of `run_eval.py`.
