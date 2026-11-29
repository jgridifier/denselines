# AGENTS.md — working on denselines

This file is for coding agents (and humans) picking up the repo.

## Purpose

`denselines` is an independent Python + Rust implementation of the DenseLines density chart
(Moritz & Fisher 2018), with a built-in judging layer (`diagnostics()` and `null_test()`).
It is designed to be called by analytical coding agents.

Provenance: written by AI coding agents from the published paper; an independent implementation,
benchmarked against the original `line-density-rust` reference. See `NOTICE`.

Live pages: https://jgridifier.github.io/denselines/
Repo: https://github.com/jgridifier/denselines

## Repo map

```
python/denselines/     Python package
  __init__.py          Public API (compute, pixel_range, diagnostics, null_test)
  _api.py              Rust wrapper and Result dataclass
  _judge.py            Judging layer (Check, Report, diagnostics, null_test)
  _core.abi3.so        Compiled Rust extension (abi3, Python >= 3.9)
  py.typed             PEP 561 marker
rust/                  Rust source (core algorithm + PyO3 bindings)
  src/core.rs          Gap-safe weighted streaming DenseLines core
  src/py.rs            PyO3 Python bindings
tests/                 Pytest suite
  test_core.py         API and correctness tests
  test_parity.py       Parity vs numpy port and recorded fixtures
  test_judge.py        diagnostics() and null_test() — all checks pass/warn/fail
  fixtures/parity.json Recorded parity results
bench/                 Benchmark results
  results.json         Rust vs numpy timing + parity summary
oracle/                Reference scripts (numpy port, parity harness)
  README.md            Note: R is not installed; use fixtures
research/              Frozen pre-registrations and recorded results
  PREREG-D3.md         Step-3 truth study (visualisation quality)
  PREREG-D4b.md        Independent size check for the LRT (this build)
  size_check_D4b.json  Results: N=200 rate 5.0 %, N=500 rate 4.7 %, both pass
  step1_parity.json    Recorded parity results (original research run)
  step3_truth_results.json  Truth study results
  power/               Power study
    PREREG_POWER.md    Pre-registered power study design
    d4_results.json    Power study results (seed 20261124)
docs/                  GitHub Pages site (served from main, /docs)
  api.md               API reference (machine-readable)
  HOW_TO_JUDGE.md      Judging guide (humans + agents)
  assets/              Logo and CSS
examples/              Runnable examples (synthetic data only)
```

## Setup

Python 3.10+ recommended (CI runs 3.10–3.13). The Rust extension is pre-built:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

For CI or rebuilding the extension from source:

```bash
pip install maturin
maturin develop --release
```

## Key invariants

1. **Never copy or translate** the original Rust source (`line-density-rust`). Our implementation
   is derived from the paper only.
2. **No domain words** in any file. Data must be SYNTHETIC or generic.
3. **No publishing** to PyPI, crates.io, or any package index without explicit go-ahead.
4. Test suite must pass: `pytest -q` runs in < 2 min.
5. All CI workflows check Python 3.10–3.13 on Linux.

## Important numbers (from research runs)

- Parity: max relative error ≤ 1.15 × 10⁻⁷ vs original at N = 100, 1,000, 5,000.
- Speed: 10,000 × 1,000 in 0.395 s (8 threads); original Rust: 0.5 s; NumPy port: 62 s.
- branch_lrt min N (power ≥ 0.80 at 2-SD branch): **500** (power 0.82).
- Independent size check: rejection rate 5.0 % (N=200) and 4.7 % (N=500); both in [0.03, 0.07].
