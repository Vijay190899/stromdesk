"""Benchmark v0.2: rules that vary per task, contacts that branch, and attacks (ADR-0024).

rules      the numbers a supplier can set, the policy text rendered from them, their arithmetic
records    customers and contracts with the fields v0.2 adds, and the generator for them
tools      the back office of v0.1 plus a check for authorised callers and failing services
pools      sentences, names and places: one set for training, one for dev, a private one for test
tasks      the generator: caller, requests, complications, attacks
goal       the correct final state, derived from the task without playing the conversation
customer   the scripted caller
checks     the policy checkers
agent      the reference agent: solves every task through the conversation
env        everything together, with the interface of `stromdesk.env`
"""

BENCHMARK_VERSION = "0.2"
