# oracle/

Scripts that produced the parity fixtures and benchmarks.

## Contents

- `numpy_port_reference.py` — faithful NumPy port of DenseLines (Moritz & Fisher 2018). Used as
  the intermediate oracle: its outputs were compared against the original `line-density-rust`
  binary (@083890c) in the research runs, confirming they agree to max relative error 1.15 × 10⁻⁷.
  The parity tests in `tests/test_parity.py` compare our Rust core against this numpy port.

- `parity_vs_reference_rust.py` — script from the 2026-11-23 research run that compared our core
  against the original Rust reference binary. Requires the `ldr-ref` and `dl` CLI binaries which
  are not shipped; the results are recorded in `research/step1_parity.json`.

## Note on R and external binaries

**R is not installed** on this box. The parity tests do not run R. All reference outputs were
recorded in `research/step1_parity.json` and `tests/fixtures/parity.json` during the research
runs (2026-11-13 and 2026-11-23) and are used as static fixtures.
