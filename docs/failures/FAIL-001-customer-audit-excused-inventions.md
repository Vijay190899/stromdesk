# FAIL-001: The audit of the model customer excused values that the agent had made up

- **Date:** 2026-12-17
- **Severity:** medium (wrong intermediate result, corrected before publication)
- **Related:** [EXP-018](../experiments/EXP-018-model-customer.md), issue #19, commit `223422a`

## Summary

In EXP-018 a model plays the caller, and an audit checks that this caller gives no number, date or ID that is not on its fact sheet. A value the agent had mentioned was excused, because callers repeat what they hear. The audit looked at the whole conversation for that, so a value that the **caller** invented was also excused if the agent repeated it afterwards.

## Impact

For the best model 66 contacts were flagged instead of 72 of 3,000. The pass rates do not use the audit and did not change. No leaked values in either count.

## Root cause

The audit compared two sets, "said by the caller" and "said by the agent", and ignored the order in time.

## Detection

Reading all 97 failed contacts of the best model by hand: several showed an invented reading that the audit had not flagged. The audit's unit tests contained no conversation in which the agent repeats an invented value.

## Fix

`llm_customer.audit` goes through the conversation in order. Only what the agent said before a reply excuses a value in that reply. All six runs were counted again, and the acceptance check of the customer model was repeated with the corrected audit: the same result, still accepted.

## Prevention

A test with exactly this case (`tests/test_llm_customer.py`). Checks that excuse something get a test for the excuse as well as for the catch.
