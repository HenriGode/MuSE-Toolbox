# Archive Snapshot: `journal3.tex` (2026-12-16 — Event Metrics & `T_sub=1` Causal Baselines)

**Archived on:** 2026-12-26 (Track A, Step A1)  
**Source snapshot:** `paper_draft_notes/journal3.tex` (commit `78f7a1b` state)

## Contents
- `journal3.tex` — Complete LaTeX manuscript draft as of 2026-12-16.
- `journal3.pdf` — Compiled PDF corresponding to this exact snapshot.
- `J3bib.bib` — Bibliography snapshot so this archive compiles standalone.
- `IEEEtran.cls` — Document class snapshot for standalone compilation.
- `figures/*.pdf` — All 11 vector PDF figures referenced by `journal3.tex` at the time of archiving (preserved so regenerating active figures never mutates this snapshot).

## Why This Snapshot Was Archived
Per the Dec 17, 2026 supervisor research meeting notes (`research_meeting_20261217/notes_20261217.txt`), the active working version of `journal3.tex` is being refocused onto:
1. Complexity-matched strictly causal baselines (`N_ctx = 15`, `T_sub = 5` and `T_sub = 10` instead of `N_ctx = 8, T_sub = 1`).
2. Frame-wise classification metrics (`Macro / Micro / Weighted Precision, Recall, and F1`, `Balanced Accuracy`, `Accuracy`, `MAE`, `AP`), removing event detection metrics (`TolerantEventF1`) from the active paper.
3. Retaining post-processing only if it improves frame-wise classification F1.

This archive permanently preserves:
- Full direction-matched and exact-step `TolerantEventF1` evaluation protocol (Sec. VI-D) and results (Sec. VII-A, VII-B).
- Complete `N_ctx = 8, T_sub = 1` strictly causal baseline benchmark and comparison against non-causal baselines (Sec. VII-B).
- Complete 9-strategy validation-tuned temporal post-processing evaluation and `2×2×2` factorial synthesis (Sec. VII-C).

Note: `TolerantEventF1` and `postprocessors/` remain fully intact in `src/muse_toolbox/` so event metrics and post-processors can be re-examined or restored at any time.
