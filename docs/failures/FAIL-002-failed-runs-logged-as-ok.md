# FAIL-002: Crashed evaluation runs were logged as "exit 0"

- **Date:** 2026-12-17
- **Severity:** low (about one hour until noticed, no wrong result)
- **Related:** [EXP-020](../experiments/EXP-020-memorisation-audit.md), commit `037b6f8`

## Summary

Two of 36 audit runs on the rented GPU crashed: one could not get its share of the GPU memory at the start, one stopped with a CUDA memory fault inside vLLM. The log said `exit 0` for both.

## Root cause

```bash
echo "$(date) $(basename "$file") exit $?"
```

The shell expands the line from left to right. When it reaches `$?`, the last command is `basename`, which always succeeds. The status of the evaluation was already gone.

## Detection

[`report.py`](../../scripts/audit/report.py) needs all three training runs of every test and stopped at the missing file. A report that averages "the runs that exist" would have hidden it.

## Fix

The status is stored before anything else runs, and a run without a result file is logged as `FAILED`. Both runs were repeated with the same code version.

## Prevention

Success is judged by the result file, not by the exit status. Reports list the runs they need and fail when one is missing.
