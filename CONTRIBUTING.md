# Contributing

stromdesk is built in public by one maintainer. Issues and pull requests are welcome, especially reports of benchmark errors: a wrong gold outcome, an ambiguous policy clause, or a way to game the scorer.

## Reporting

- **Benchmark errors:** use the *Task or policy error* issue form. Include the benchmark version and task ID.
- **Bugs:** use the *Bug report* form.
- **Experiments:** use the *Experiment proposal* form.
- **Security issues:** report privately through GitHub security advisories.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Optional: `pre-commit install` runs the same checks before each commit.

## Rules for changes

- Changes to tasks, policy or scoring bump the benchmark version and come with an ADR.
- Every policy clause cites its source.
- No real personal data, no real supplier names or branding, no test-split seeds, no TTS voices outside the licence allow-list.
- Results are added only as result files produced by the evaluation harness, with full provenance.

## Commit messages

Imperative mood, one subject line under 72 characters, a body that explains why when it is not obvious.

By contributing you agree that your contributions are licensed under Apache-2.0 (code) and CC-BY-4.0 (data).
