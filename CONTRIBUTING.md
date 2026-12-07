# Contributing

Start with [AGENTS.md](AGENTS.md) and the [v1.0 revamp plan](docs/revamp/V1_REVAMP_PLAN.md).
Code removed in v1.0 is listed, with retrieval commands, in [docs/revamp/ARCHIVE.md](docs/revamp/ARCHIVE.md).
Implementation Issues must specify prerequisites, tests and completion evidence.

Preserve the invariant:

```text
observedTranscript != normalizedTranscript
```

Before opening a pull request:

```bash
python -m pip install -e '.[dev]' 'numpy>=1.26'
python -m compileall -q src tests scripts
python -m ruff format --check src tests scripts
python -m ruff check src tests scripts
python -m pytest -q -rs
semantic-asr demo --output runs/demo.json
python -m build --wheel
```

With NumPy installed every test must run; CI fails on a skipped test. Without NumPy only the
array-dependent tests skip. Engine tests inject fake runtimes, so no model is downloaded.
CI checks Linux with Python 3.11, 3.12 and 3.13, Windows and macOS with Python 3.12, the base
install without optional dependencies, and a clean wheel installation.
Workflows validate the event revision without formatting, committing, or pushing source changes.

Requirements:

- A new engine implements `semantic_asr.engines.base.Engine`, pins its model by Hub commit or
  local SHA-256, and ships tests with a fake runtime.
- A confidence value needs a calibration fitted on held-out data for the exact engine and policy
  digest; otherwise it stays `None`.
- Normalization changes need deterministic tests and semantic-change warnings for numbers,
  negation and named entities.
- Schema changes must update `schemas/` and the validation tests.
- Recognition-quality claims require a named held-out corpus, exact model revisions and
  reproducible metrics (`semantic-asr eval report`).
- Do not commit recordings, weights, credentials, absolute private paths or transcripts containing
  personal information.
