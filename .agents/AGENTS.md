# MuSE-Toolbox Project Rules & Agent Directives

When operating in this workspace, you MUST adhere to the following rules at all times. These rules ensure that the codebase remains clean, highly modular, and consistent across all development sessions.

## 1. Master Context
**ALWAYS read `agent_history/PROJECT_OVERVIEW.md` (and any recent status summaries in `agent_history/`) BEFORE taking any action.**
These files contain the persistent context, architectural decisions, past accomplishments, open/deferred items, and immediate roadmap of the `MuSE-Toolbox` project (kept synchronized 1:1 with `documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex`).

## 2. The 5-Point SOP
Any time you edit an existing file or create a new Python file, you must strictly apply the 5-Point Standard Operating Procedure:
1. **Absolute Imports:** Never use relative imports (e.g., `from . import` or `from ... import`). Always use absolute paths originating from the package root: `from muse_toolbox.module import ...`.
2. **Professional Logging:** Never use `print()` inside library modules. Always use Python's built-in `logging` module (`import logging; log = logging.getLogger(__name__)`).
3. **Strict Type-Hinting:** Every function and method signature must have complete Python 3.10+ type hints (e.g., `torch.Tensor`, `dict[str, Any]`, `int | None`).
4. **Google-Style Docstrings:** All classes, methods, and functions must be documented strictly using Google-style docstrings.
5. **Clean Interfaces:** Feature extractors and estimators must inherit from their respective base classes (`BaseFeatureExtractor`, `BaseSourceCountEstimator`, `BaseRTFestimator`), implementing `get_config()` and standardized forward signatures. Never use deprecated PyTorch patterns.

## 3. Architectural Boundaries
- **Generic Components:** Neural network building blocks (`nn_blocks/`) and feature extractors (`feature_extractors/`: `LogMel`, `PureSTFT`, `IPD`/`CSIPD`, `PSC`, `GMSC`, `wGMSC`) belong strictly in `src/muse_toolbox/models/components/`.
- **Domain-Specific Models & Estimators:** Online source counting (`OSCmodule` + `estimators/`) belongs in `src/muse_toolbox/models/source_counting/`. RTF estimation (`RTFmodule` + `estimators/`) belongs in `src/muse_toolbox/models/rtf_estimation/`.
- **Configurations:** The project uses **Hydra** (`scripts/main.py`). Never hardcode experiment parameters in Python files; define them in modular YAML files inside `configs/` and instantiate via `hydra.utils.instantiate()`.
- **Data Modules:** Data logic is decoupled into raw corpus managers (`data/databases/`), acoustic scenario generators (`data/simulation/`), memory-mapped sliding-window datasets (`DynamicChunkDataset` + `raw_audio_collate_fn` in `data/components/`), and PyTorch Lightning DataModules (`data/datamodules/`).

## 4. Execution Protocol
- When refactoring large sections of code, **work file-by-file**. Present the completed file (or significant chunks) to the user before moving on to the next.
- Before executing commands that modify multiple files simultaneously, always seek explicit user approval via a plan.
