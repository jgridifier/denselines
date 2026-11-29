# Changelog

All notable changes to `denselines` are documented here.

## [0.1.0] — 2026-11-29

Initial release.

### Added

- Rust core: gap-safe, weighted, streaming DenseLines computation (Moritz & Fisher 2018).
  Parity ≤ 1.15 × 10⁻⁷ relative error vs the original `line-density-rust` reference.
- PyO3 bindings (`_core`, abi3, Python ≥ 3.9): `density()` and `Streamer`.
- Python API: `compute()`, `pixel_range()`, `Result`.
- Judging layer: `diagnostics()` (sparse columns, weight concentration, gap fraction),
  `null_test()` (year-shuffle envelope + mixture-LRT branch test), `Check`, `Report`.
- Pre-registered power study (`research/power/PREREG_POWER.md`) and results
  (`research/power/d4_results.json`): min 500 series for ≥ 0.80 power at a 2-SD branch.
- Pre-registered independent size check (`research/PREREG-D4b.md`):
  rejection rates 5.0 % (N = 200) and 4.7 % (N = 500), both in [0.03, 0.07].
- Full test suite (48 tests, Python 3.10–3.13 Linux CI).
- GitHub Pages site: nine pages built from the library-site template.
- AGENTS.md, llms.txt, docs/api.md, docs/HOW_TO_JUDGE.md, SKILL.md, NOTICE, CITATION.cff.
