# Changelog

## 0.2.0 — 2026-12-27

- `benchprobe.records` reads Every Eval Ever evaluation records, aggregate and item-level, into a
  `ScoreMatrix`, and compares item-level files with the scores they were published as.
- `benchprobe.plan` estimates, from a small pilot, how many items and runs an evaluation needs to
  separate two models and the smallest difference a design detects, each with a 95 % interval.
- SPEC §1a amends the scope.
- The unused `irt` extra, which only installed PyTorch, is removed. `benchprobe.irt` never needed it.
- `CITATION.cff` and the README badge now carry the DOI that covers all versions,
  10.5281/zenodo.22705350. They previously carried the DOI of 0.1.0.
- No existing estimator or published number changed.

## 0.1.1 — 2026-10-22

First PyPI release; packaging and docs only, no code changes.

## 0.1.0 — 2026-09-11

First tagged release (GitHub and Zenodo, DOI 10.5281/zenodo.22705351); see
`docs/RELEASE_NOTES_v0.1.0.md`.
