# Fabric-Induced Memory — maintained implementation

## Scope
Canonical Python/PyTorch implementation of a structured latent memory system, including neural dynamics, tensor-memory semantics, numerical analysis and explicit experimental controls.

## Source tour (pre-maintenance snapshot)

- [Core model](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/fim/models/fim_model.py)
- [State and dynamics](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/fim/core/dynamics.py)
- [Trace storage](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/fim/memory/trace_bank.py)
- [Retrieval](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/fim/memory/retrieval.py)
- [Fourier diagnostics](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/fim/analysis/spectral.py)
- [Regression tests](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/a196b3a71ed0357f6f0378c262350427958f082e/tests/test_cached_state_continuity.py)

## How to inspect
`python -m pip install -e . pytest` then `python -m pytest -q` as in CI. Do not dispatch the scientific campaign merely to check the code.

## Recorded Git provenance
- GitHub repository creation: 2026-05-17 (not a completion or invention date).
- Source snapshot inspected: [a196b3a71ed0](https://github.com/THE-BU1LD/Fabric-Induced-Memory/commit/a196b3a71ed0357f6f0378c262350427958f082e), 2026-11-19, GitHub author account `build-the-future-11`.
- File history for `fim/models/fim_model.py`: the earliest entry returned by the file-history query is [9b862bf63529](https://github.com/THE-BU1LD/Fabric-Induced-Memory/commit/9b862bf63529f4b6379ea0b479457378003c8c23) (2026-05-17, author `build-the-future-11`, message: fresh restart commit).
- Most recent entry for that file in the same query: [2d2ba462e4af](https://github.com/THE-BU1LD/Fabric-Induced-Memory/commit/2d2ba462e4af53ce3b89a51a345ceaa21e229095) (2026-10-05, author `build-the-future-11`).
- [Full repository history](https://github.com/THE-BU1LD/Fabric-Induced-Memory/commits/main/) remains the authoritative record; public Git author accounts, existing contributor records and disclosed AI/tool assistance are not proof of sole human authorship. No historical identity or credit has been changed.

## Research and engineering boundaries
Use RESEARCH_TRUTH.md and the frozen protocol. The historical archive is not independent evidence; the 40-cell trajectory-isolated protocol is not a completed result. No scientific experiment was run during this maintenance pass.

## Maintenance verification (2026-12-11)
Prior pinned CI run 44521787430 completed successfully. New radial-spectrum candidate received syntax checking and an independent NumPy witness; The subsequent exact-head [CI](https://github.com/THE-BU1LD/Fabric-Induced-Memory/actions/runs/48758161743) and [repository tests](https://github.com/THE-BU1LD/Fabric-Induced-Memory/actions/runs/48758161772) passed; the protected scientific job was skipped. PR #56 was merged.

This navigation document and any new maintenance changes dated 2026-12-11 were prepared with AI assistance. They are not evidence of pre-existing human programming contributions; the pinned source history above can be inspected independently.
