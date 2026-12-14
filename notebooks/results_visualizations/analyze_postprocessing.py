#%% [markdown]
# # Post-Processing In-Depth Analysis & Journal 3 Comparison Suite
#
# Modular, notebook-style (`#%%` cells) AND CLI-runnable analysis script covering
# all **10 Cornell AMI baseline runs** (5 Non-Causal `subsample=10` + 5 Strictly
# Causal `subsample=1`) across **Raw (No Post-Processing)** and **all 9 validation-tuned
# post-processing strategies** (5 strictly causal strategies on all 10 runs + 4 non-causal
# / bounded-lag strategies on the 5 non-causal runs = 70 tuned `(system, strategy)` pairs).
#
# What this script produces:
#   1. **Exact `journal3.tex` Replicas** (Tables 1 & 2, Figures 1, 2, 3) for:
#      - Without post-processing (`raw`) — both Non-Causal and Causal regimes
#      - Any chosen post-processor (e.g., `"tuned_causal_hmm"`, `"tuned_sticky_viterbi"`,
#        or `"best_exact_f1"` auto-selected per model)
#   2. **In-Depth Post-Processing & Validation-Tuning Analysis (Raw vs. All 9 Strategies)**:
#      - Master CSV & LaTeX leaderboards + validation-selected hyperparameter optima tables
#      - Validation hyperparameter tuning curves across all 10 runs with selected maxima (★)
#      - Model × Post-Processor heatmaps (Exact Event F1, Δ Exact F1, FP/GT, Delay)
#      - Event Precision–Recall & Chattering-Reduction trajectories (`Raw -> PP`)
#      - Multi-objective trade-off frontiers (F1 vs. Delay, Lookahead, Accuracy, Bal. Acc, mAP)
#      - Per-transition step breakdown (`0<->1`, `1<->2`, `2<->3`, `3<->4`)
#      - Signed Activation vs. Deactivation detection delay split violins (`Raw vs. PPs`)
#      - Confusion matrix delta (`Post-Processed - Raw` in percentage points)
#      - Before/after stitched timeline microscope (replaying exact post-processors
#        directly on saved `test_frame_outputs.npz` — zero GPU re-inference!)
#      - Validation-to-Test generalization across all 70 validation-tuned evaluations
#
# How to use & adjust:
#   - In VS Code / Spyder / Jupyter: run Cell 1 & Cell 2 once (builds a fast local
#     cache in `outputs/analysis/postprocessing_study/cache/`), then tweak any knob
#     in Cell 1 or Cell 12 and re-run individual plot/table cells in `< 1 s`.
#   - From CLI:
#     `python notebooks/results_visualizations/analyze_postprocessing.py --no-show`

#%% Cell 1: Imports & Centralized User Configuration (ADJUST KNOBS HERE)
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib

IN_INTERACTIVE: bool = "ipykernel" in sys.modules
if IN_INTERACTIVE:
    try:
        from IPython import get_ipython

        _ipy = get_ipython()
        if _ipy is not None:
            _ipy.run_line_magic("matplotlib", "inline")
        else:
            matplotlib.use("module://matplotlib_inline.backend_inline")
    except Exception:
        matplotlib.use("module://matplotlib_inline.backend_inline")
else:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path("/data4/Henri/MuSE-Toolbox")
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from muse_toolbox.metrics.source_counting.eventF1 import (
    recompute_exact_events_from_relative_df,
)
from muse_toolbox.models.source_counting.postprocessors import (
    BasePostProcessor,
    CascadePostProcessor,
    CausalHysteresisPostProcessor,
    IdentityPostProcessor,
    MarkovPostProcessor,
    TemporalSmoothingPostProcessor,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

# ==============================================================================
# 1. PATHS & GENERAL OUTPUT OPTIONS
# ==============================================================================
RUNS_BASE_DIR = PROJECT_ROOT / "outputs/source_counting/J3_cornell_ami_baselines"
OUT_ROOT = PROJECT_ROOT / "outputs/analysis/postprocessing_study"
CACHE_DIR = OUT_ROOT / "cache"
TABLES_DIR = OUT_ROOT / "tables"
FIGURES_DIR = OUT_ROOT / "figures"
PAPER_FIGURES_DIR = (
    PROJECT_ROOT
    / "documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/figures"
)
SAVE_TO_PAPER_FIGURES: bool = True

SAVE_PDF = True
SAVE_PNG = True
PREVIEW_DPI = 250

CLASS_LABELS = ["0", "1", "2", "3", "4"]
TRANSITION_STEPS = ["0->1", "1->0", "1->2", "2->1", "2->3", "3->2", "3->4", "4->3"]
TRANSITION_PAIRS = [
    ("0->1", "1->0", "0 <-> 1"),
    ("1->2", "2->1", "1 <-> 2"),
    ("2->3", "3->2", "2 <-> 3"),
    ("3->4", "4->3", "3 <-> 4"),
]

# ==============================================================================
# 2. ALL 10 CORNELL AMI BASELINE RUNS (5 NON-CAUSAL + 5 STRICTLY CAUSAL)
# ==============================================================================
@dataclass(frozen=True)
class RunSpec:
    """Metadata and visual styling for one evaluated model run."""

    key: str
    rel_dir: str
    regime: str  # "noncausal" | "causal"
    arch_key: str  # "logmel" | "early_fur4" | "early_all28" | "film_fur4" | "film_all28"
    label: str
    short_label: str
    table_label: str
    pairs_label: str
    num_pairs: int
    d_spec: int
    d_spat: int
    fusion_family: str  # "spectral" | "early" | "film"
    color: str
    marker: str
    linestyle: str = "-"


RUN_SPECS: dict[str, RunSpec] = {
    # --- 5 Non-Causal Runs (subsample=10, 3.0 s window / 1.5 s hop) ---
    "nc_logmel": RunSpec(
        key="nc_logmel",
        rel_dir="ami_8ch_logmel_transformer_noncausal/2026-12-02_11-10-33",
        regime="noncausal",
        arch_key="logmel",
        label="LogMel (1-ch, NC)",
        short_label="LogMel",
        table_label=r"Spectral (\texttt{LogMel})",
        pairs_label="--",
        num_pairs=0,
        d_spec=80,
        d_spat=0,
        fusion_family="spectral",
        color="#4D4D4D",
        marker="o",
        linestyle="-",
    ),
    "nc_early_fur4": RunSpec(
        key="nc_early_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_noncausal/2026-12-03_15-19-56",
        regime="noncausal",
        arch_key="early_fur4",
        label="Early (P=4, NC)",
        short_label="Early (P=4)",
        table_label=r"Early Fusion ($\mathcal{P}_{\max}(4)$)",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="early",
        color="#2B83BA",
        marker="s",
        linestyle="-",
    ),
    "nc_early_all28": RunSpec(
        key="nc_early_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_early_noncausal/2026-12-02_11-10-35",
        regime="noncausal",
        arch_key="early_all28",
        label="Early (P=28, NC)",
        short_label="Early (P=28)",
        table_label=r"Early Fusion ($\mathcal{P}_{\mathrm{all}}$)",
        pairs_label=r"$28$",
        num_pairs=28,
        d_spec=80,
        d_spat=11144,
        fusion_family="early",
        color="#0B3C68",
        marker="D",
        linestyle="-",
    ),
    "nc_film_fur4": RunSpec(
        key="nc_film_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_noncausal/2026-12-03_16-38-55",
        regime="noncausal",
        arch_key="film_fur4",
        label="FiLM (P=4, NC)",
        short_label="FiLM (P=4)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\max}(4)$)",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="film",
        color="#E66100",
        marker="^",
        linestyle="--",
    ),
    "nc_film_all28": RunSpec(
        key="nc_film_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_film_noncausal/2026-12-02_11-10-37",
        regime="noncausal",
        arch_key="film_all28",
        label="FiLM (P=28, NC)",
        short_label="FiLM (P=28)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\mathrm{all}}$)",
        pairs_label=r"$28$",
        num_pairs=28,
        d_spec=80,
        d_spat=11144,
        fusion_family="film",
        color="#9E1B1E",
        marker="v",
        linestyle="--",
    ),
    # --- 5 Strictly Causal Runs (subsample=1, 7.0 s window / 5.0 s hop) ---
    "c_logmel": RunSpec(
        key="c_logmel",
        rel_dir="ami_8ch_logmel_transformer_causal/2026-12-03_17-36-08",
        regime="causal",
        arch_key="logmel",
        label="LogMel (1-ch, Causal)",
        short_label="LogMel",
        table_label=r"Spectral (\texttt{LogMel})",
        pairs_label="--",
        num_pairs=0,
        d_spec=80,
        d_spat=0,
        fusion_family="spectral",
        color="#4D4D4D",
        marker="o",
        linestyle="-",
    ),
    "c_early_fur4": RunSpec(
        key="c_early_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_causal/2026-12-03_17-36-08",
        regime="causal",
        arch_key="early_fur4",
        label="Early (P=4, Causal)",
        short_label="Early (P=4)",
        table_label=r"Early Fusion ($\mathcal{P}_{\max}(4)$)",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="early",
        color="#2B83BA",
        marker="s",
        linestyle="-",
    ),
    "c_early_all28": RunSpec(
        key="c_early_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_early_causal/2026-12-03_17-36-08",
        regime="causal",
        arch_key="early_all28",
        label="Early (P=28, Causal)",
        short_label="Early (P=28)",
        table_label=r"Early Fusion ($\mathcal{P}_{\mathrm{all}}$)",
        pairs_label=r"$28$",
        num_pairs=28,
        d_spec=80,
        d_spat=11144,
        fusion_family="early",
        color="#0B3C68",
        marker="D",
        linestyle="-",
    ),
    "c_film_fur4": RunSpec(
        key="c_film_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_causal/2026-12-03_17-36-08",
        regime="causal",
        arch_key="film_fur4",
        label="FiLM (P=4, Causal)",
        short_label="FiLM (P=4)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\max}(4)$)",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="film",
        color="#E66100",
        marker="^",
        linestyle="--",
    ),
    "c_film_all28": RunSpec(
        key="c_film_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_film_causal/2026-12-03_17-36-08",
        regime="causal",
        arch_key="film_all28",
        label="FiLM (P=28, Causal)",
        short_label="FiLM (P=28)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\mathrm{all}}$)",
        pairs_label=r"$28$",
        num_pairs=28,
        d_spec=80,
        d_spat=11144,
        fusion_family="film",
        color="#9E1B1E",
        marker="v",
        linestyle="--",
    ),
}

NONCAUSAL_RUNS: list[str] = [
    "nc_logmel",
    "nc_early_fur4",
    "nc_early_all28",
    "nc_film_fur4",
    "nc_film_all28",
]
CAUSAL_RUNS: list[str] = [
    "c_logmel",
    "c_early_fur4",
    "c_early_all28",
    "c_film_fur4",
    "c_film_all28",
]
ALL_RUNS: list[str] = NONCAUSAL_RUNS + CAUSAL_RUNS

# Cornell et al. (2022) reference rows (for Journal 3 Table 1 context)
CORNELL_2022_REFERENCES: list[dict[str, Any]] = [
    {
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (1-ch, Tab.~6/10/11)",
        "pairs": "--",
        "AP_0spk": 50.9,
        "AP_1spk": 87.2,
        "AP_2spk": 41.8,
        "AP_3spk": 11.2,
        "AP_4spk": 0.03,
        "mAP": (50.9 + 87.2 + 41.8 + 11.2 + 0.03) / 5.0,
        "AP_VAD": 98.5,
        "AP_OSD": 57.8,
    },
    {
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (Early CSIPD, Tab.~10--11)",
        "pairs": "4",
        "AP_0spk": np.nan,
        "AP_1spk": np.nan,
        "AP_2spk": np.nan,
        "AP_3spk": np.nan,
        "AP_4spk": np.nan,
        "mAP": np.nan,
        "AP_VAD": 98.7,
        "AP_OSD": 58.9,
    },
    {
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (Late FiLM CSIPD, Tab.~10--12)",
        "pairs": "4 / 2",
        "AP_0spk": 52.9,
        "AP_1spk": 88.4,
        "AP_2spk": 45.1,
        "AP_3spk": 12.7,
        "AP_4spk": 0.03,
        "mAP": (52.9 + 88.4 + 45.1 + 12.7 + 0.03) / 5.0,
        "AP_VAD": 98.7,
        "AP_OSD": 60.4,
    },
]

# ==============================================================================
# 3. POST-PROCESSOR METADATA, GROUPING & STYLING (ALL VALIDATION-TUNED)
# ==============================================================================
@dataclass(frozen=True)
class PostProcSpec:
    """Display metadata and plotting aesthetics for one validation-tuned post-processor."""

    tag: str
    label: str
    short_label: str
    family: str  # "raw" | "ema" | "boxcar" | "hysteresis" | "hmm" | "viterbi" | "cascade"
    group: str  # "Raw" | "Causal" | "Non-Causal"
    is_causal: bool
    is_tuned: bool
    color: str
    marker: str


POSTPROC_SPECS: dict[str, PostProcSpec] = {
    "raw": PostProcSpec(
        tag="raw",
        label="Raw (No Post-Proc.)",
        short_label="Raw",
        family="raw",
        group="Raw",
        is_causal=True,
        is_tuned=False,
        color="#333333",
        marker="X",
    ),
    # --- 5 Strictly Causal Strategies (0 ms Look-Ahead, Validation-Tuned) ---
    "tuned_causal_ema": PostProcSpec(
        tag="tuned_causal_ema",
        label="Causal EMA",
        short_label="C-EMA",
        family="ema",
        group="Causal",
        is_causal=True,
        is_tuned=True,
        color="#08519C",
        marker="o",
    ),
    "tuned_causal_rect": PostProcSpec(
        tag="tuned_causal_rect",
        label="Causal Boxcar",
        short_label="C-Box",
        family="boxcar",
        group="Causal",
        is_causal=True,
        is_tuned=True,
        color="#238B45",
        marker="s",
    ),
    "tuned_causal_hysteresis": PostProcSpec(
        tag="tuned_causal_hysteresis",
        label="Causal Hysteresis",
        short_label="C-Hyst",
        family="hysteresis",
        group="Causal",
        is_causal=True,
        is_tuned=True,
        color="#D94801",
        marker="^",
    ),
    "tuned_causal_hmm": PostProcSpec(
        tag="tuned_causal_hmm",
        label="Causal HMM",
        short_label="C-HMM",
        family="hmm",
        group="Causal",
        is_causal=True,
        is_tuned=True,
        color="#54278F",
        marker="D",
    ),
    "tuned_cascade_ema_hmm": PostProcSpec(
        tag="tuned_cascade_ema_hmm",
        label="Causal EMA + HMM",
        short_label="C-EMA+HMM",
        family="cascade",
        group="Causal",
        is_causal=True,
        is_tuned=True,
        color="#AE017E",
        marker="P",
    ),
    # --- 4 Bounded-Lag & Full-Recording Non-Causal Strategies (Validation-Tuned) ---
    "tuned_boxcar_centered": PostProcSpec(
        tag="tuned_boxcar_centered",
        label="Centered Boxcar",
        short_label="NC-Box",
        family="boxcar",
        group="Non-Causal",
        is_causal=False,
        is_tuned=True,
        color="#005A32",
        marker="s",
    ),
    "tuned_fixed_lag_viterbi": PostProcSpec(
        tag="tuned_fixed_lag_viterbi",
        label="Fixed-Lag Viterbi",
        short_label="FL-Vit",
        family="viterbi",
        group="Non-Causal",
        is_causal=False,
        is_tuned=True,
        color="#CB181D",
        marker="v",
    ),
    "tuned_sticky_viterbi": PostProcSpec(
        tag="tuned_sticky_viterbi",
        label="Sticky Viterbi",
        short_label="Stick-Vit",
        family="viterbi",
        group="Non-Causal",
        is_causal=False,
        is_tuned=True,
        color="#67000D",
        marker="*",
    ),
    "tuned_cascade_boxcar_viterbi": PostProcSpec(
        tag="tuned_cascade_boxcar_viterbi",
        label="Boxcar + Viterbi",
        short_label="Box+Vit",
        family="cascade",
        group="Non-Causal",
        is_causal=False,
        is_tuned=True,
        color="#8C6D31",
        marker="h",
    ),
}

# Ignore any legacy non-tuned directories on disk so all tables/figures stay purely val-tuned
ONLY_KEEP_DEFINED_POSTPROCS: bool = True

# Ordered list of all post-processor tags (controls heatmap & table column order)
ORDERED_PP_TAGS: list[str] = list(POSTPROC_SPECS.keys())

# Curated focal sets for uncluttered detailed plots (easy to edit!)
FOCAL_CAUSAL_PPS: list[str] = [
    "raw",
    "tuned_causal_ema",
    "tuned_causal_rect",
    "tuned_causal_hysteresis",
    "tuned_causal_hmm",
    "tuned_cascade_ema_hmm",
]

FOCAL_NONCAUSAL_PPS: list[str] = [
    "raw",
    "tuned_causal_ema",
    "tuned_causal_hysteresis",
    "tuned_causal_hmm",
    "tuned_cascade_ema_hmm",
    "tuned_boxcar_centered",
    "tuned_fixed_lag_viterbi",
    "tuned_sticky_viterbi",
    "tuned_cascade_boxcar_viterbi",
]

# ==============================================================================
# 4. ANALYSIS & FIGURE KNOBS (EDIT THESE TO EXPLORE DIFFERENT VIEWS!)
# ==============================================================================
# Which post-processor tag to render in the Journal 3 Replica views alongside `raw`
# Set to any tag name (e.g., "tuned_causal_hmm", "tuned_sticky_viterbi")
# OR "best_exact_f1" to auto-pick each model's highest test Exact Event F1 tag!
JOURNAL3_COMPARE_PP_NONCAUSAL: str = "tuned_sticky_viterbi"
JOURNAL3_COMPARE_PP_CAUSAL: str = "tuned_causal_hmm"

# Representative model for single-model deep-dive plots (Transitions, Delays, CM Delta, Timeline)
DEEP_DIVE_MODEL_NONCAUSAL: str = "nc_early_fur4"
DEEP_DIVE_MODEL_CAUSAL: str = "c_early_fur4"

# Timeline microscope settings (replayed directly from saved test_frame_outputs.npz)
TIMELINE_CONFIG: dict[str, Any] = {
    "recording_id": "EN2002a_Array1",  # Any AMI test recording ID in test_frame_outputs.npz
    "window_s": (511.0, 531.0),        # (start_s, end_s)
    "single_ch_mic": 0,                # Mic channel used for 1-ch LogMel runs
    "journal3_models_nc": ["nc_logmel", "nc_early_fur4", "nc_film_all28"],
    "journal3_models_c": ["c_logmel", "c_early_fur4", "c_film_all28"],
    "microscope_pps_nc": [
        "raw",
        "tuned_causal_ema",
        "tuned_causal_hmm",
        "tuned_fixed_lag_viterbi",
        "tuned_sticky_viterbi",
    ],
    "microscope_pps_c": [
        "raw",
        "tuned_causal_ema",
        "tuned_causal_hysteresis",
        "tuned_causal_hmm",
        "tuned_cascade_ema_hmm",
    ],
}

# Publication styling tuned for IEEEtran / high-readability analysis
STYLE_CONFIG: dict[str, Any] = {
    "font_family": "serif",
    "base_fontsize": 8.0,
    "title_fontsize": 8.6,
    "label_fontsize": 8.0,
    "tick_fontsize": 7.2,
    "legend_fontsize": 7.0,
    "annot_fontsize": 6.6,
}


def get_pp_spec(tag: str) -> PostProcSpec:
    """Returns PostProcSpec for ``tag``, generating a clean fallback for custom tags."""
    if tag in POSTPROC_SPECS:
        return POSTPROC_SPECS[tag]
    is_tuned = tag.startswith("tuned_")
    is_causal = ("causal" in tag) and ("center" not in tag) and ("viterbi" not in tag)
    return PostProcSpec(
        tag=tag,
        label=tag.replace("tuned_", "").replace("_", " "),
        short_label=tag.replace("tuned_", "")[:14],
        family="other",
        group="Causal" if is_causal else "Non-Causal",
        is_causal=is_causal,
        is_tuned=is_tuned,
        color="#7F7F7F",
        marker="o",
    )


def apply_publication_style(cfg: dict[str, Any] = STYLE_CONFIG) -> None:
    """Applies consistent IEEE-style Matplotlib rcParams."""
    plt.rcParams.update(
        {
            "font.family": cfg["font_family"],
            "font.size": cfg["base_fontsize"],
            "axes.titlesize": cfg["title_fontsize"],
            "axes.labelsize": cfg["label_fontsize"],
            "xtick.labelsize": cfg["tick_fontsize"],
            "ytick.labelsize": cfg["tick_fontsize"],
            "legend.fontsize": cfg["legend_fontsize"],
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def save_figure(
    fig: plt.Figure,
    stem: str,
    subdir: str = "",
    close: bool = False,
    save_to_paper: bool = False,
    show_inline: bool | None = None,
) -> list[Path]:
    """Saves a figure as vector PDF and/or high-DPI PNG, and optionally displays inline."""
    out_dir = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if SAVE_PDF:
        p_pdf = out_dir / f"{stem}.pdf"
        fig.savefig(p_pdf, format="pdf")
        saved.append(p_pdf)
        if save_to_paper and SAVE_TO_PAPER_FIGURES:
            PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            paper_pdf = PAPER_FIGURES_DIR / f"{stem}.pdf"
            fig.savefig(paper_pdf, format="pdf")
            saved.append(paper_pdf)
    if SAVE_PNG:
        p_png = out_dir / f"{stem}.png"
        fig.savefig(p_png, format="png", dpi=PREVIEW_DPI)
        saved.append(p_png)

    do_inline = IN_INTERACTIVE if show_inline is None else show_inline
    if do_inline:
        try:
            from IPython.display import display

            display(fig)
        except Exception:
            plt.show()
        plt.close(fig)
    elif close:
        plt.close(fig)
    return saved


#%% Cell 2: Read-Only Artifact Loader, Fast Local Cache & Exact Timeline Replay
def _safe_div(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray | float:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den != 0)


def compute_cm_derived_metrics(cm: np.ndarray) -> dict[str, Any]:
    """Computes balanced accuracy, macro-F1, recall/precision vectors, and Cohen's kappa."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    if total <= 0.0:
        n = cm.shape[0]
        z = np.zeros(n, dtype=np.float64)
        return {
            "total_frames": 0,
            "true_dist_pct": z,
            "pred_dist_pct": z,
            "recall_pct": z,
            "precision_pct": z,
            "f1_pct": z,
            "accuracy_pct": 0.0,
            "balanced_acc_pct": 0.0,
            "macro_f1_pct": 0.0,
            "cohen_kappa": 0.0,
        }
    tp = np.diag(cm_f)
    true_sup = cm_f.sum(axis=1)
    pred_sup = cm_f.sum(axis=0)
    recall = _safe_div(tp, true_sup)
    precision = _safe_div(tp, pred_sup)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)

    expected = np.outer(true_sup, pred_sup) / total
    acc = float(tp.sum() / total)
    pe = float(np.diag(expected).sum() / total)
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    return {
        "total_frames": int(cm.sum()),
        "true_dist_pct": 100.0 * true_sup / total,
        "pred_dist_pct": 100.0 * pred_sup / total,
        "recall_pct": 100.0 * recall,
        "precision_pct": 100.0 * precision,
        "f1_pct": 100.0 * f1,
        "accuracy_pct": 100.0 * acc,
        "balanced_acc_pct": 100.0 * float(np.mean(recall)),
        "macro_f1_pct": 100.0 * float(np.mean(f1)),
        "cohen_kappa": float(kappa),
    }


def _find_best_ckpt_in_run(run_dir: Path, last_ckpt_meta: dict[str, Any]) -> Path:
    """Resolves best checkpoint path locally even if the run trained on another machine."""
    raw_best = str(last_ckpt_meta.get("best_model_path", ""))
    ckpt_dir = run_dir / "checkpoints"
    if raw_best:
        candidate = ckpt_dir / Path(raw_best).name
        if candidate.exists():
            return candidate
    candidates = sorted(p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt")
    if not candidates:
        raise FileNotFoundError(f"No best checkpoint found in {ckpt_dir}")
    return candidates[0]


def _load_run_static_meta(spec: RunSpec, recompute: bool = False) -> dict[str, Any]:
    """Loads system profile, wandb summary, and checkpoint epochs (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"static_{spec.key}.json"
    if cache_path.is_file() and not recompute:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    run_dir = RUNS_BASE_DIR / spec.rel_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    prof_path = run_dir / "train/results/system_profile.json"
    if not prof_path.is_file():
        prof_path = run_dir / "test/results/system_profile.json"
    sys_prof = json.loads(prof_path.read_text(encoding="utf-8"))

    wb_files = glob.glob(str(run_dir / "logging/wandb/run-*/files/wandb-summary.json"))
    wb_sum = json.loads(Path(wb_files[0]).read_text(encoding="utf-8")) if wb_files else {}

    last_ckpt_path = run_dir / "checkpoints/last.ckpt"
    ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
    stopped_epoch_0idx = int(ckpt.get("epoch", 0))
    best_val_loss = float("nan")
    best_ckpt_path: Path | None = None
    for cb_name, cb_state in ckpt.get("callbacks", {}).items():
        if "ModelCheckpoint" in cb_name:
            best_val_loss = float(cb_state.get("best_model_score", float("nan")))
            best_ckpt_path = _find_best_ckpt_in_run(run_dir, cb_state)
        elif "EarlyStopping" in cb_name and stopped_epoch_0idx == 0:
            stopped_epoch_0idx = int(cb_state.get("stopped_epoch", 0))
    if best_ckpt_path is None:
        best_ckpt_path = _find_best_ckpt_in_run(run_dir, {})
    best_ckpt_head = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    best_epoch_0idx = int(best_ckpt_head.get("epoch", 0))

    caus = sys_prof.get("causality_and_latency", {}) or {}
    comp = sys_prof.get("complexity", {}) or {}
    payload = {
        "key": spec.key,
        "run_dir": str(run_dir),
        "best_epoch": best_epoch_0idx + 1,
        "stopped_epoch": stopped_epoch_0idx + 1,
        "best_val_loss": None if np.isnan(best_val_loss) else best_val_loss,
        "test_loss": float(wb_sum.get("test/loss", float("nan"))),
        "params_m": float(comp.get("total_params", 0.0)) / 1e6,
        "gflops_per_sec": float(comp.get("gflops_per_sec", float("nan"))),
        "gflops_per_sec_effective": float(comp.get("gflops_per_sec_effective", float("nan"))),
        "train_vram_gb": float(comp.get("gpu_train_peak_alloc_mb", 0.0)) / 1024.0,
        "rtf_cpu_1t_stitched": float(comp.get("rtf_cpu_1t_stitched", float("nan"))),
        "rtf_gpu_stitched": float(comp.get("rtf_gpu_stitched", float("nan"))),
        "model_is_causal": bool(caus.get("is_strictly_causal", spec.regime == "causal")),
        "model_alg_latency_ms": float(
            caus.get(
                "max_sample_to_label_alg_latency_ms",
                10.0 if spec.regime == "causal" else 3000.0,
            )
        ),
        "model_lookahead_ms": float(
            caus.get("measured_lookahead_ms", 0.0 if spec.regime == "causal" else 3000.0)
        ),
        "subsample_factor": int(caus.get("subsample_factor", 1 if spec.regime == "causal" else 10)),
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _extract_event_counts_and_transitions(
    events_csv: Path,
    exact_csv: Path,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    """Extracts FP/GT counts, per-step transition stats, and signed delay arrays."""
    use_cols = ["status", "event_type", "true_step", "pred_step", "delay_s"]
    ev_df = pd.read_csv(events_csv, usecols=use_cols, low_memory=False)

    tp_ev = ev_df[ev_df["status"] == "TP"]
    tp_dir = int(len(tp_ev))
    fp_dir = int((ev_df["status"] == "FP").sum())
    fn_dir = int((ev_df["status"] == "FN").sum())
    gt_dir = tp_dir + fn_dir

    if exact_csv.is_file():
        ex_df = pd.read_csv(exact_csv, usecols=use_cols, low_memory=False)
    else:
        _, ex_df = recompute_exact_events_from_relative_df(
            pd.read_csv(events_csv, low_memory=False),
            past_tolerance_frames=100,
            future_tolerance_frames=100,
            frame_shift_s=0.01,
        )

    tp_ex_df = ex_df[ex_df["status"] == "TP"]
    tp_ex = int(len(tp_ex_df))
    fp_ex = int((ex_df["status"] == "FP").sum())
    fn_ex = int((ex_df["status"] == "FN").sum())
    gt_ex = tp_ex + fn_ex

    dir_act_ms = (
        tp_ev.loc[tp_ev["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    dir_deact_ms = (
        tp_ev.loc[tp_ev["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    ex_act_ms = (
        tp_ex_df.loc[tp_ex_df["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    ex_deact_ms = (
        tp_ex_df.loc[tp_ex_df["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)

    all_dir = np.concatenate([dir_act_ms, dir_deact_ms]) if (len(dir_act_ms) + len(dir_deact_ms)) else np.array([], dtype=np.float32)
    all_ex = np.concatenate([ex_act_ms, ex_deact_ms]) if (len(ex_act_ms) + len(ex_deact_ms)) else np.array([], dtype=np.float32)

    counts = {
        "tp_dir": tp_dir,
        "fp_dir": fp_dir,
        "fn_dir": fn_dir,
        "gt_dir": gt_dir,
        "fp_to_gt_ratio": float(fp_dir / gt_dir) if gt_dir > 0 else float("nan"),
        "tp_ex": tp_ex,
        "fp_ex": fp_ex,
        "fn_ex": fn_ex,
        "gt_ex": gt_ex,
        "exact_fp_to_gt_ratio": float(fp_ex / gt_ex) if gt_ex > 0 else float("nan"),
        "dir_abs_delay_std_ms": float(np.std(np.abs(all_dir.astype(np.float64)), ddof=0)) if len(all_dir) else 0.0,
        "exact_abs_delay_std_ms": float(np.std(np.abs(all_ex.astype(np.float64)), ddof=0)) if len(all_ex) else 0.0,
    }

    trans_rows: list[dict[str, Any]] = []
    for step in TRANSITION_STEPS:
        ex_tp_s = int(((ex_df["status"] == "TP") & (ex_df["true_step"] == step)).sum())
        ex_fn_s = int(((ex_df["status"] == "FN") & (ex_df["true_step"] == step)).sum())
        ex_fp_s = int(((ex_df["status"] == "FP") & (ex_df["pred_step"] == step)).sum())
        ex_rec = ex_tp_s / (ex_tp_s + ex_fn_s) if (ex_tp_s + ex_fn_s) > 0 else float("nan")
        ex_prec = ex_tp_s / (ex_tp_s + ex_fp_s) if (ex_tp_s + ex_fp_s) > 0 else float("nan")
        ex_f1 = (2.0 * ex_prec * ex_rec / (ex_prec + ex_rec)) if (ex_prec + ex_rec) > 0 else float("nan")

        d_tp_t = int(((ev_df["status"] == "TP") & (ev_df["true_step"] == step)).sum())
        d_fn_t = int(((ev_df["status"] == "FN") & (ev_df["true_step"] == step)).sum())
        d_tp_p = int(((ev_df["status"] == "TP") & (ev_df["pred_step"] == step)).sum())
        d_fp_p = int(((ev_df["status"] == "FP") & (ev_df["pred_step"] == step)).sum())
        d_rec = d_tp_t / (d_tp_t + d_fn_t) if (d_tp_t + d_fn_t) > 0 else float("nan")
        d_prec = d_tp_p / (d_tp_p + d_fp_p) if (d_tp_p + d_fp_p) > 0 else float("nan")
        d_f1 = (2.0 * d_prec * d_rec / (d_prec + d_rec)) if (d_prec + d_rec) > 0 else float("nan")

        d_step = (
            ex_df.loc[(ex_df["status"] == "TP") & (ex_df["true_step"] == step), "delay_s"]
            .astype(float)
            * 1000.0
        )
        trans_rows.append(
            {
                "step": step,
                "gt_count": ex_tp_s + ex_fn_s,
                "pred_count": ex_tp_s + ex_fp_s,
                "fp_count": ex_fp_s,
                "exact_precision_pct": 100.0 * ex_prec,
                "exact_recall_pct": 100.0 * ex_rec,
                "exact_f1_pct": 100.0 * ex_f1,
                "dir_precision_pct": 100.0 * d_prec,
                "dir_recall_pct": 100.0 * d_rec,
                "dir_f1_pct": 100.0 * d_f1,
                "mean_delay_ms": float(d_step.mean()) if len(d_step) else float("nan"),
                "abs_delay_ms": float(d_step.abs().mean()) if len(d_step) else float("nan"),
            }
        )
    delays = {
        "dir_act_ms": dir_act_ms,
        "dir_deact_ms": dir_deact_ms,
        "exact_act_ms": ex_act_ms,
        "exact_deact_ms": ex_deact_ms,
    }
    return counts, pd.DataFrame(trans_rows), delays


def _summarize_pp_hyperparams(cfg: dict[str, Any] | None) -> str:
    """Formats a compact human-readable hyperparameter summary from ``postprocessor_config.yaml``."""
    if not cfg:
        return "None (raw argmax)"
    cls = str(cfg.get("class", ""))
    if cls == "TemporalSmoothingPostProcessor":
        mode = cfg.get("mode", "?")
        dom = cfg.get("domain", "probs")
        if mode == "ema":
            return f"EMA tau={cfg.get('tau_ms', '?')}ms ({dom}, causal={cfg.get('causal')})"
        return f"Boxcar W={cfg.get('window_ms', '?')}ms ({dom}, causal={cfg.get('causal')})"
    if cls == "CausalHysteresisPostProcessor":
        return f"Hyst dwell={cfg.get('min_dwell_ms', '?')}ms, margin={cfg.get('min_prob_margin', 0.0)}"
    if cls == "MarkovPostProcessor":
        dm = str(cfg.get("decoding_mode", "?"))
        tm = str(cfg.get("transition_mode", "?"))
        parts = [f"{dm}({tm})"]
        if tm in {"sticky", "single_step_sticky"}:
            parts.append(f"stay={cfg.get('stay_prob')}")
        elif tm == "step_penalized":
            parts.append(f"pen={cfg.get('transition_penalty')}")
        if cfg.get("fixed_lag_ms") is not None:
            parts.append(f"lag={cfg.get('fixed_lag_ms')}ms")
        if float(cfg.get("temperature", 1.0)) != 1.0:
            parts.append(f"T={cfg.get('temperature')}")
        if float(cfg.get("prior_exponent", 0.0)) != 0.0:
            parts.append(f"pri={cfg.get('prior_exponent')}")
        return ", ".join(parts)
    if cls == "CascadePostProcessor":
        steps = cfg.get("steps", [])
        return " -> ".join(_summarize_pp_hyperparams(s) for s in steps)
    return cls or "custom"


def _row_from_summary_and_cm(
    spec: RunSpec,
    static_meta: dict[str, Any],
    split: str,
    pp_tag: str,
    metrics: dict[str, Any],
    cm: np.ndarray,
    pp_cfg: dict[str, Any] | None,
    causality_info: dict[str, Any] | None,
    fp_gt_dir: float,
    fp_gt_ex: float,
) -> dict[str, Any]:
    """Standardizes one `(run, split, pp_tag)` row into the master DataFrame schema."""
    pp_spec = get_pp_spec(pp_tag)
    cm_d = compute_cm_derived_metrics(cm)

    def _f(key: str, default: float = float("nan")) -> float:
        v = metrics.get(key, default)
        return float(default) if v is None else float(v)

    pp_lookahead_ms = 0.0
    pp_is_causal = True
    if causality_info is not None:
        pp_is_causal = bool(causality_info.get("postprocessor_is_causal", pp_spec.is_causal))
        la_s = causality_info.get("postprocessor_lookahead_s", 0.0)
        if la_s is None:
            pp_lookahead_ms = float("inf") if not pp_is_causal else 0.0
        else:
            pp_lookahead_ms = 1000.0 * float(la_s)
    elif pp_cfg is not None:
        pp_is_causal = bool(pp_cfg.get("is_causal", pp_spec.is_causal))
        la_s = pp_cfg.get("lookahead_s", 0.0)
        pp_lookahead_ms = float("inf") if (la_s is None and not pp_is_causal) else 1000.0 * float(la_s or 0.0)

    req_full = bool(pp_cfg.get("requires_full_recording", False)) if pp_cfg else False
    # Only treat as unbounded ("Full Rec.") when lookahead_s is truly None/unbounded
    # (e.g. full-recording Viterbi), NOT centered boxcar which has finite lookahead_s.
    if (
        (causality_info is not None and causality_info.get("postprocessor_lookahead_s") is None)
        or (causality_info is None and pp_cfg is not None and pp_cfg.get("lookahead_s") is None)
    ) and not pp_is_causal:
        pp_lookahead_ms = float("inf")

    return {
        "run_key": spec.key,
        "regime": spec.regime,
        "arch_key": spec.arch_key,
        "model_label": spec.label,
        "model_short": spec.short_label,
        "fusion_family": spec.fusion_family,
        "pairs": spec.num_pairs,
        "split": split,
        "pp_tag": pp_tag,
        "pp_label": pp_spec.label,
        "pp_short": pp_spec.short_label,
        "pp_family": pp_spec.family,
        "pp_group": pp_spec.group,
        "pp_is_causal": pp_is_causal,
        "pp_is_tuned": pp_spec.is_tuned,
        "pp_lookahead_ms": pp_lookahead_ms,
        "pp_requires_full_rec": req_full,
        "pp_hparams": _summarize_pp_hyperparams(pp_cfg),
        "params_m": static_meta["params_m"],
        "gflops_per_sec": static_meta["gflops_per_sec"],
        "train_vram_gb": static_meta["train_vram_gb"],
        "best_epoch": static_meta["best_epoch"],
        "stopped_epoch": static_meta["stopped_epoch"],
        "best_val_loss": static_meta["best_val_loss"],
        "test_loss": static_meta["test_loss"],
        "model_alg_latency_ms": static_meta["model_alg_latency_ms"],
        "AP_0spk_pct": 100.0 * _f("AP_0spk"),
        "AP_1spk_pct": 100.0 * _f("AP_1spk"),
        "AP_2spk_pct": 100.0 * _f("AP_2spk"),
        "AP_3spk_pct": 100.0 * _f("AP_3spk"),
        "AP_4spk_pct": 100.0 * _f("AP_4spk"),
        "mAP_pct": 100.0 * _f("mAP"),
        "AP_VAD_pct": 100.0 * _f("AP_VAD"),
        "AP_OSD_pct": 100.0 * _f("AP_OSD"),
        "Accuracy_pct": 100.0 * _f("Accuracy"),
        "Balanced_Acc_pct": cm_d["balanced_acc_pct"],
        "Macro_F1_pct": cm_d["macro_f1_pct"],
        "Cohen_Kappa": cm_d["cohen_kappa"],
        "MAE": _f("MAE"),
        "MSE": _f("MSE"),
        "Dir_Event_P_pct": 100.0 * _f("precision_overall"),
        "Dir_Event_R_pct": 100.0 * _f("recall_overall"),
        "Dir_Event_F1_pct": 100.0 * _f("F1score_overall"),
        "Dir_Event_F1_act_pct": 100.0 * _f("F1score_act"),
        "Dir_Event_F1_deact_pct": 100.0 * _f("F1score_deact"),
        "Dir_Abs_Delay_ms": 1000.0 * _f("delay_abs_mean_overall"),
        "Dir_Abs_Delay_std_ms": 1000.0 * _f("delay_abs_std_overall"),
        "Dir_Mean_Delay_act_ms": 1000.0 * _f("delay_mean_act"),
        "Dir_Mean_Delay_deact_ms": 1000.0 * _f("delay_mean_deact"),
        "Exact_Event_P_pct": 100.0 * _f("precision_exact_overall"),
        "Exact_Event_R_pct": 100.0 * _f("recall_exact_overall"),
        "Exact_Event_F1_pct": 100.0 * _f("F1score_exact_overall"),
        "Exact_Event_F1_act_pct": 100.0 * _f("F1score_exact_act"),
        "Exact_Event_F1_deact_pct": 100.0 * _f("F1score_exact_deact"),
        "Exact_Abs_Delay_ms": 1000.0 * _f("delay_abs_mean_exact_overall"),
        "Exact_Abs_Delay_std_ms": 1000.0 * _f("delay_abs_std_exact_overall"),
        "Exact_Mean_Delay_act_ms": 1000.0 * _f("delay_mean_exact_act"),
        "Exact_Mean_Delay_deact_ms": 1000.0 * _f("delay_mean_exact_deact"),
        "Exact_Median_Delay_act_ms": 1000.0 * _f("delay_median_exact_act"),
        "Exact_Median_Delay_deact_ms": 1000.0 * _f("delay_median_exact_deact"),
        "Exact_IQR_Delay_act_ms": 1000.0 * _f("delay_iqr_exact_act"),
        "Exact_IQR_Delay_deact_ms": 1000.0 * _f("delay_iqr_exact_deact"),
        "fp_to_gt_ratio": float(fp_gt_dir),
        "exact_fp_to_gt_ratio": float(fp_gt_ex),
        "recall_0_pct": float(cm_d["recall_pct"][0]),
        "recall_1_pct": float(cm_d["recall_pct"][1]),
        "recall_2_pct": float(cm_d["recall_pct"][2]),
        "recall_3_pct": float(cm_d["recall_pct"][3]),
        "recall_4_pct": float(cm_d["recall_pct"][4]),
    }


def load_val_tuning_grids(
    run_keys: list[str] = ALL_RUNS,
    recompute_cache: bool = False,
) -> pd.DataFrame:
    """Loads all stored ``val_tuning_grid.csv`` sweeps across runs and tuned strategies."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grid_cache = CACHE_DIR / "val_tuning_grids.parquet"
    if not recompute_cache and grid_cache.is_file():
        gdf = pd.read_parquet(grid_cache)
        if set(run_keys).issubset(set(gdf["run_key"].unique())):
            return gdf

    frames: list[pd.DataFrame] = []
    tuned_tags = [t for t in ORDERED_PP_TAGS if t != "raw"]
    for rk in run_keys:
        spec = RUN_SPECS[rk]
        pp_root = RUNS_BASE_DIR / spec.rel_dir / "val" / "postprocessed"
        for tag in tuned_tags:
            csv_p = pp_root / tag / "val_tuning_grid.csv"
            if not csv_p.is_file():
                continue
            df = pd.read_csv(csv_p)
            ps = get_pp_spec(tag)
            df.insert(0, "pp_short", ps.short_label)
            df.insert(0, "pp_label", ps.label)
            df.insert(0, "pp_tag", tag)
            df.insert(0, "model_short", spec.short_label)
            df.insert(0, "arch_key", spec.arch_key)
            df.insert(0, "regime", spec.regime)
            df.insert(0, "run_key", rk)
            df["val_Exact_Event_F1_pct"] = 100.0 * df["F1score_exact_overall"].astype(float)
            df["val_Dir_Event_F1_pct"] = 100.0 * df["F1score_overall"].astype(float)
            df["val_Accuracy_pct"] = 100.0 * df["Accuracy"].astype(float)
            df["val_Balanced_Acc_pct"] = 100.0 * df["Balanced_Accuracy"].astype(float)
            df["val_Exact_Delay_ms"] = 1000.0 * df["delay_abs_mean_exact_overall"].astype(float)
            frames.append(df)

    out_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out_df.empty:
        out_df.to_parquet(grid_cache, index=False)
    return out_df


def load_all_results(
    run_keys: list[str] = ALL_RUNS,
    splits: tuple[str, ...] = ("test", "val"),
    recompute_cache: bool = False,
) -> dict[str, Any]:
    """Loads all runs × validation-tuned post-processors across splits with disk caching.

    Returns a dictionary with:
        - ``master_df``: DataFrame of all `(run_key, split, pp_tag)` rows + `delta_*` vs raw.
        - ``tuning_df``: DataFrame of all validation grid candidates (`val_tuning_grid.csv`).
        - ``cms``: Nested dict `cms[split][run_key][pp_tag] -> (5, 5) int64 ndarray`.
        - ``pp_configs``: Nested dict `pp_configs[run_key][pp_tag] -> config dict`.
        - ``static_meta``: Dict `static_meta[run_key] -> run metadata`.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    master_cache = CACHE_DIR / "master_metrics_val_tuned.parquet"
    cm_cache = CACHE_DIR / "all_confusion_matrices_val_tuned.npz"
    cfg_cache = CACHE_DIR / "all_pp_configs_val_tuned.json"

    static_meta = {
        k: _load_run_static_meta(RUN_SPECS[k], recompute=recompute_cache)
        for k in run_keys
    }
    tuning_df = load_val_tuning_grids(run_keys=run_keys, recompute_cache=recompute_cache)

    if (
        not recompute_cache
        and master_cache.is_file()
        and cm_cache.is_file()
        and cfg_cache.is_file()
    ):
        master_df = pd.read_parquet(master_cache)
        pp_configs = json.loads(cfg_cache.read_text(encoding="utf-8"))
        cms: dict[str, dict[str, dict[str, np.ndarray]]] = {s: {} for s in splits}
        with np.load(cm_cache) as z:
            for flat_k in z.files:
                s, rk, tag = flat_k.split("__", 2)
                cms.setdefault(s, {}).setdefault(rk, {})[tag] = z[flat_k].astype(np.int64)
        if set(run_keys).issubset(set(master_df["run_key"].unique())):
            log.info(
                "Loaded cached val-tuned dataset (%d rows across %d runs).",
                len(master_df),
                len(run_keys),
            )
            return {
                "master_df": master_df,
                "tuning_df": tuning_df,
                "cms": cms,
                "pp_configs": pp_configs,
                "static_meta": static_meta,
            }

    log.info("Scanning all %d runs across splits %s (first-time cache build)...", len(run_keys), splits)
    rows: list[dict[str, Any]] = []
    cms_out: dict[str, dict[str, dict[str, np.ndarray]]] = {s: {} for s in splits}
    cm_flat: dict[str, np.ndarray] = {}
    pp_configs_out: dict[str, dict[str, Any]] = {}

    for rk in run_keys:
        spec = RUN_SPECS[rk]
        run_dir = RUNS_BASE_DIR / spec.rel_dir
        pp_configs_out[rk] = {}
        for split in splits:
            cms_out[split][rk] = {}
            raw_res_dir = run_dir / split / "results"
            raw_sum_csv = raw_res_dir / f"{split}_metrics_summary.csv"
            raw_cm_npy = raw_res_dir / f"{split}_confusion_matrix.npy"
            if raw_sum_csv.is_file() and raw_cm_npy.is_file():
                raw_metrics = pd.read_csv(raw_sum_csv).iloc[0].to_dict()
                raw_cm = np.load(raw_cm_npy).astype(np.int64)
                cms_out[split][rk]["raw"] = raw_cm
                cm_flat[f"{split}__{rk}__raw"] = raw_cm

                # Get raw FP/GT ratios (and exact delay std if absent from older CSVs)
                ev_csv = raw_res_dir / f"{split}_events.csv"
                ex_csv = raw_res_dir / f"{split}_events_exact.csv"
                counts = _get_or_cache_event_counts(rk, split, "raw", ev_csv, ex_csv, recompute=recompute_cache)
                if "delay_abs_std_overall" not in raw_metrics or pd.isna(raw_metrics.get("delay_abs_std_overall")):
                    raw_metrics["delay_abs_std_overall"] = counts["dir_abs_delay_std_ms"] / 1000.0
                if "delay_abs_std_exact_overall" not in raw_metrics or pd.isna(raw_metrics.get("delay_abs_std_exact_overall")):
                    raw_metrics["delay_abs_std_exact_overall"] = counts["exact_abs_delay_std_ms"] / 1000.0

                rows.append(
                    _row_from_summary_and_cm(
                        spec=spec,
                        static_meta=static_meta[rk],
                        split=split,
                        pp_tag="raw",
                        metrics=raw_metrics,
                        cm=raw_cm,
                        pp_cfg=None,
                        causality_info=None,
                        fp_gt_dir=counts["fp_to_gt_ratio"],
                        fp_gt_ex=counts["exact_fp_to_gt_ratio"],
                    )
                )

            pp_root = run_dir / split / "postprocessed"
            if not pp_root.is_dir():
                continue
            for pp_dir in sorted(p for p in pp_root.iterdir() if p.is_dir()):
                tag = pp_dir.name
                if ONLY_KEEP_DEFINED_POSTPROCS and tag not in POSTPROC_SPECS:
                    continue
                sum_json_path = pp_dir / "postprocessor_summary.json"
                cfg_yaml_path = pp_dir / "postprocessor_config.yaml"
                cm_path = pp_dir / "results" / f"{split}_confusion_matrix.npy"
                if not (sum_json_path.is_file() and cm_path.is_file()):
                    continue

                sum_data = json.loads(sum_json_path.read_text(encoding="utf-8"))
                pp_cfg = (
                    yaml.safe_load(cfg_yaml_path.read_text(encoding="utf-8"))
                    if cfg_yaml_path.is_file()
                    else sum_data.get("postprocessor_config")
                )
                if split == "test" or tag not in pp_configs_out[rk]:
                    pp_configs_out[rk][tag] = pp_cfg

                cm = np.load(cm_path).astype(np.int64)
                cms_out[split][rk][tag] = cm
                cm_flat[f"{split}__{rk}__{tag}"] = cm

                m_pooled = sum_data.get("metrics_overall_pooled", {})
                fp_gt_dir = float(m_pooled.get("fp_to_gt_ratio", float("nan")))
                fp_gt_ex = float(m_pooled.get("exact_fp_to_gt_ratio", float("nan")))
                rows.append(
                    _row_from_summary_and_cm(
                        spec=spec,
                        static_meta=static_meta[rk],
                        split=split,
                        pp_tag=tag,
                        metrics=m_pooled,
                        cm=cm,
                        pp_cfg=pp_cfg,
                        causality_info=sum_data.get("causality"),
                        fp_gt_dir=fp_gt_dir,
                        fp_gt_ex=fp_gt_ex,
                    )
                )

    master_df = pd.DataFrame(rows)

    # Compute clean `delta_*` columns relative to each `(run_key, split)` raw baseline
    delta_cols = [
        "mAP_pct",
        "AP_OSD_pct",
        "Accuracy_pct",
        "Balanced_Acc_pct",
        "Macro_F1_pct",
        "MAE",
        "Dir_Event_P_pct",
        "Dir_Event_R_pct",
        "Dir_Event_F1_pct",
        "Dir_Abs_Delay_ms",
        "Exact_Event_P_pct",
        "Exact_Event_R_pct",
        "Exact_Event_F1_pct",
        "Exact_Abs_Delay_ms",
        "fp_to_gt_ratio",
        "exact_fp_to_gt_ratio",
    ]
    raw_lookup = (
        master_df[master_df["pp_tag"] == "raw"]
        .set_index(["run_key", "split"])[delta_cols]
    )
    for col in delta_cols:
        base_vals = [
            float(raw_lookup.loc[(rk, sp), col])
            if (rk, sp) in raw_lookup.index
            else float("nan")
            for rk, sp in zip(master_df["run_key"], master_df["split"])
        ]
        master_df[f"delta_{col}"] = master_df[col] - np.asarray(base_vals, dtype=np.float64)

    master_df.to_parquet(master_cache, index=False)
    np.savez_compressed(cm_cache, **cm_flat)
    cfg_cache.write_text(json.dumps(pp_configs_out, indent=2), encoding="utf-8")
    log.info("Cached %d master rows & %d confusion matrices to %s", len(master_df), len(cm_flat), CACHE_DIR)

    return {
        "master_df": master_df,
        "tuning_df": tuning_df,
        "cms": cms_out,
        "pp_configs": pp_configs_out,
        "static_meta": static_meta,
    }


def _event_cache_paths(run_key: str, split: str, pp_tag: str) -> tuple[Path, Path, Path]:
    ev_dir = CACHE_DIR / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{split}__{run_key}__{pp_tag}"
    return (
        ev_dir / f"{stem}__counts.json",
        ev_dir / f"{stem}__trans.csv",
        ev_dir / f"{stem}__delays.npz",
    )


def _resolve_event_csvs(run_key: str, split: str, pp_tag: str) -> tuple[Path, Path]:
    run_dir = RUNS_BASE_DIR / RUN_SPECS[run_key].rel_dir
    if pp_tag == "raw":
        res_dir = run_dir / split / "results"
    else:
        res_dir = run_dir / split / "postprocessed" / pp_tag / "results"
    return res_dir / f"{split}_events.csv", res_dir / f"{split}_events_exact.csv"


def _get_or_cache_event_counts(
    run_key: str,
    split: str,
    pp_tag: str,
    ev_csv: Path,
    ex_csv: Path,
    recompute: bool = False,
) -> dict[str, Any]:
    c_path, t_path, d_path = _event_cache_paths(run_key, split, pp_tag)
    if not recompute and c_path.is_file() and t_path.is_file() and d_path.is_file():
        return json.loads(c_path.read_text(encoding="utf-8"))
    counts, trans_df, delays = _extract_event_counts_and_transitions(ev_csv, ex_csv)
    c_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    trans_df.to_csv(t_path, index=False)
    np.savez_compressed(d_path, **delays)
    return counts


def load_event_details(
    run_key: str,
    pp_tag: str,
    split: str = "test",
    recompute: bool = False,
) -> dict[str, Any]:
    """Lazily loads & caches per-transition stats and signed delay arrays for `(run_key, pp_tag)`."""
    c_path, t_path, d_path = _event_cache_paths(run_key, split, pp_tag)
    if recompute or not (c_path.is_file() and t_path.is_file() and d_path.is_file()):
        ev_csv, ex_csv = _resolve_event_csvs(run_key, split, pp_tag)
        _get_or_cache_event_counts(run_key, split, pp_tag, ev_csv, ex_csv, recompute=True)

    counts = json.loads(c_path.read_text(encoding="utf-8"))
    trans_df = pd.read_csv(t_path)
    trans_df.insert(0, "pp_tag", pp_tag)
    trans_df.insert(0, "run_key", run_key)
    with np.load(d_path) as d:
        delays = {k: d[k] for k in d.files}
    return {"counts": counts, "trans_df": trans_df, "delays": delays}


def reconstruct_postprocessor_from_config(cfg: dict[str, Any] | None) -> BasePostProcessor:
    """Reconstructs an exact :class:`BasePostProcessor` from saved ``postprocessor_config.yaml``."""
    if not cfg:
        return IdentityPostProcessor(enabled=False, frame_shift_s=0.01)
    cls_name = str(cfg.get("class", ""))
    frame_shift_s = float(cfg.get("frame_shift_s", 0.01))
    tag = cfg.get("tag")

    if cls_name == "IdentityPostProcessor":
        return IdentityPostProcessor(
            enabled=bool(cfg.get("is_enabled", False)),
            frame_shift_s=frame_shift_s,
            tag=tag,
        )
    if cls_name == "TemporalSmoothingPostProcessor":
        return TemporalSmoothingPostProcessor(
            mode=str(cfg.get("mode", "boxcar")),
            causal=bool(cfg.get("causal", True)),
            domain=str(cfg.get("domain", "probs")),
            window_frames=cfg.get("window_frames"),
            window_ms=cfg.get("window_ms"),
            alpha=cfg.get("alpha"),
            tau_ms=cfg.get("tau_ms"),
            temperature=float(cfg.get("temperature", 1.0)),
            frame_shift_s=frame_shift_s,
            tag=tag,
        )
    if cls_name == "CausalHysteresisPostProcessor":
        return CausalHysteresisPostProcessor(
            min_dwell_frames=cfg.get("min_dwell_frames"),
            min_dwell_ms=float(cfg.get("min_dwell_ms", 100.0)),
            min_prob_margin=float(cfg.get("min_prob_margin", 0.0)),
            preserve_soft_scores_for_ap=bool(cfg.get("preserve_soft_scores_for_ap", True)),
            decision_margin=float(cfg.get("decision_margin", 20.0)),
            frame_shift_s=frame_shift_s,
            tag=tag,
        )
    if cls_name == "MarkovPostProcessor":
        pp = MarkovPostProcessor(
            decoding_mode=str(cfg.get("decoding_mode", "forward_filter")),
            transition_mode=str(cfg.get("transition_mode", "sticky")),
            stay_prob=float(cfg.get("stay_prob", 0.995)),
            transition_penalty=float(cfg.get("transition_penalty", 6.0)),
            proportional_step_cost=bool(cfg.get("proportional_step_cost", False)),
            multi_step_eps=float(cfg.get("multi_step_eps", 1e-4)),
            lookahead_frames=cfg.get("fixed_lag_frames"),
            lookahead_ms=cfg.get("fixed_lag_ms"),
            temperature=float(cfg.get("temperature", 1.0)),
            prior_exponent=float(cfg.get("prior_exponent", 0.0)),
            empirical_smoothing_alpha=float(cfg.get("empirical_smoothing_alpha", 1.0)),
            empirical_stickiness_boost=float(cfg.get("empirical_stickiness_boost", 0.0)),
            preserve_soft_scores_for_ap=bool(cfg.get("preserve_soft_scores_for_ap", True)),
            decision_margin=float(cfg.get("decision_margin", 20.0)),
            frame_shift_s=frame_shift_s,
            tag=tag,
        )
        fit_stats = cfg.get("fitted_validation_stats") or {}
        if "class_priors" in fit_stats and fit_stats["class_priors"]:
            pp._fitted_class_priors = np.asarray(fit_stats["class_priors"], dtype=np.float64)
            pp._fit_summary = dict(fit_stats)
        return pp
    if cls_name == "CascadePostProcessor":
        steps = [reconstruct_postprocessor_from_config(s) for s in cfg.get("steps", [])]
        return CascadePostProcessor(steps=steps, frame_shift_s=frame_shift_s, tag=tag)

    raise ValueError(f"Unsupported post-processor class in config: {cls_name!r}")


_NPZ_MEM_CACHE: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}


def load_recording_logits_from_npz(
    run_key: str,
    recording_id: str,
    split: str = "test",
    single_ch_mic: int = 0,
) -> dict[str, np.ndarray]:
    """Loads saved stitched ``logits`` & ``targets`` for one recording (zero GPU needed)."""
    spec = RUN_SPECS[run_key]
    target_rec_id = f"{recording_id}_ch{single_ch_mic}" if spec.fusion_family == "spectral" else recording_id
    cache_key = (run_key, split, target_rec_id)
    if cache_key in _NPZ_MEM_CACHE:
        return _NPZ_MEM_CACHE[cache_key]

    npz_path = RUNS_BASE_DIR / spec.rel_dir / split / "predictions" / f"{split}_frame_outputs.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing frame outputs npz: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        rec_ids = [str(r) for r in z["recording_ids"]]
        if target_rec_id not in rec_ids:
            avail = ", ".join(rec_ids[:8])
            raise KeyError(
                f"Recording '{target_rec_id}' not found in {npz_path.name}. Sample IDs: {avail}..."
            )
        idx = rec_ids.index(target_rec_id)
        start = int(z["start_frames"][idx])
        length = int(z["num_frames"][idx])
        logits = z["logits"][start : start + length].astype(np.float32)
        targets = z["targets"][start : start + length].astype(np.int16)
        frame_shift_s = float(z["frame_shift_s"]) if "frame_shift_s" in z.files else 0.01

    out = {
        "recording_id": target_rec_id,
        "logits": logits,
        "targets": targets,
        "frame_shift_s": frame_shift_s,
    }
    _NPZ_MEM_CACHE[cache_key] = out
    return out


def replay_postprocessor_on_recording(
    run_key: str,
    pp_tag: str,
    pp_configs: dict[str, dict[str, Any]],
    recording_id: str = TIMELINE_CONFIG["recording_id"],
    split: str = "test",
    single_ch_mic: int = TIMELINE_CONFIG["single_ch_mic"],
) -> dict[str, np.ndarray]:
    """Replays ``pp_tag`` on a saved recording slice and returns probs, preds, and targets."""
    rec = load_recording_logits_from_npz(
        run_key=run_key,
        recording_id=recording_id,
        split=split,
        single_ch_mic=single_ch_mic,
    )
    logits_t = torch.from_numpy(rec["logits"])
    raw_probs = torch.softmax(logits_t, dim=-1).numpy()
    raw_preds = np.argmax(raw_probs, axis=-1).astype(np.int16)

    if pp_tag == "raw":
        return {
            "recording_id": rec["recording_id"],
            "targets": rec["targets"],
            "probs": raw_probs,
            "preds": raw_preds,
            "raw_preds": raw_preds,
            "frame_shift_s": rec["frame_shift_s"],
        }

    cfg = pp_configs[run_key][pp_tag]
    pp = reconstruct_postprocessor_from_config(cfg)
    out = pp.process_recording(logits_t)
    pp_preds = out.counts.detach().cpu().numpy().astype(np.int16)
    pp_probs = torch.softmax(out.soft_logits.detach().float(), dim=-1).cpu().numpy()
    return {
        "recording_id": rec["recording_id"],
        "targets": rec["targets"],
        "probs": pp_probs,
        "preds": pp_preds,
        "raw_preds": raw_preds,
        "frame_shift_s": rec["frame_shift_s"],
    }


def resolve_pp_selection(
    master_df: pd.DataFrame,
    run_keys: list[str],
    pp_choice: str,
    split: str = "test",
    metric: str = "Exact_Event_F1_pct",
    causal_only: bool = False,
) -> dict[str, str]:
    """Resolves a fixed tag or ``'best_exact_f1'`` into a ``{run_key: pp_tag}`` mapping."""
    sub = master_df[master_df["split"] == split]
    if causal_only:
        sub = sub[sub["pp_is_causal"]]
    mapping: dict[str, str] = {}
    for rk in run_keys:
        if pp_choice != "best_exact_f1":
            mapping[rk] = pp_choice
        else:
            rsub = sub[sub["run_key"] == rk]
            best_row = rsub.sort_values(metric, ascending=False).iloc[0]
            mapping[rk] = str(best_row["pp_tag"])
    return mapping


if IN_INTERACTIVE:
    BUNDLE = load_all_results(run_keys=ALL_RUNS, splits=("test", "val"), recompute_cache=False)


#%% Cell 3: Load All Data & Build Master Summary / LaTeX Tables
def build_regime_slice_df(
    master_df: pd.DataFrame,
    run_keys: list[str],
    pp_map: dict[str, str],
    split: str = "test",
) -> pd.DataFrame:
    """Extracts a 1-row-per-model DataFrame for the selected ``pp_map``."""
    sub = master_df[master_df["split"] == split]
    rows = []
    for rk in run_keys:
        tag = pp_map[rk]
        hit = sub[(sub["run_key"] == rk) & (sub["pp_tag"] == tag)]
        if hit.empty:
            raise KeyError(f"Missing ({rk}, {split}, {tag}) in master_df")
        rows.append(hit.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def export_journal3_tables(
    master_df: pd.DataFrame,
    run_keys: list[str],
    pp_map: dict[str, str],
    prefix: str,
    include_cornell_refs: bool = False,
    split: str = "test",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exports Journal 3 Table 1 (Benchmark) & Table 2 (Diagnostics + Exact Transitions)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = build_regime_slice_df(master_df, run_keys, pp_map, split=split)

    # Gather per-transition exact F1 for Table 2
    trans_frames = []
    for rk in run_keys:
        ev = load_event_details(rk, pp_map[rk], split=split)
        trans_frames.append(ev["trans_df"])
    trans_df = pd.concat(trans_frames, ignore_index=True)

    df.to_csv(TABLES_DIR / f"{prefix}_table1_benchmark.csv", index=False)
    trans_df.to_csv(TABLES_DIR / f"{prefix}_table2_transitions.csv", index=False)

    def _fmt(val: float, best_val: float, dec: int = 1) -> str:
        if pd.isna(val):
            return "--"
        s = f"{val:.{dec}f}"
        return rf"\textbf{{{s}}}" if np.isclose(val, best_val, atol=10 ** (-dec - 1)) else s

    best_map = df["mAP_pct"].max()
    best_ap = {k: df[f"AP_{k}spk_pct"].max() for k in range(5)}
    best_vad = df["AP_VAD_pct"].max()
    best_osd = df["AP_OSD_pct"].max()
    best_acc = df["Accuracy_pct"].max()
    best_bacc = df["Balanced_Acc_pct"].max()
    best_mae = df["MAE"].min()
    best_p = df["Dir_Event_P_pct"].max()
    best_r = df["Dir_Event_R_pct"].max()
    best_f1 = df["Dir_Event_F1_pct"].max()
    best_del = df["Dir_Abs_Delay_ms"].min()

    t1 = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcrrcccccccccccrrr}",
        r"\toprule",
        r"\textbf{System} & \textbf{$P$} & \textbf{Params} & \textbf{GFLOP} & "
        r"\textbf{$\mathrm{AP}_0$} & \textbf{$\mathrm{AP}_1$} & \textbf{$\mathrm{AP}_2$} & "
        r"\textbf{$\mathrm{AP}_3$} & \textbf{$\mathrm{AP}_4$} & \textbf{$\mathrm{mAP}$} & "
        r"\textbf{$\mathrm{AP}_{\mathrm{VAD}}$} & \textbf{$\mathrm{AP}_{\mathrm{OSD}}$} & "
        r"\textbf{Acc} & \textbf{Bal.\,Acc} & \textbf{MAE} & "
        r"\textbf{Dir.\,Event} & \textbf{$\overline{|\Delta t_e|}$} \\",
        r" & & \textbf{[M]} & \textbf{/s} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & "
        r"\textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & "
        r"\textbf{[\%]} & \textbf{[\%]} & & \textbf{P / R / F1 [\%]} & \textbf{[ms]} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        spec = RUN_SPECS[r["run_key"]]
        prf = (
            f"{_fmt(r['Dir_Event_P_pct'], best_p)} / "
            f"{_fmt(r['Dir_Event_R_pct'], best_r)} / "
            f"{_fmt(r['Dir_Event_F1_pct'], best_f1)}"
        )
        t1.append(
            f"{spec.table_label} & {spec.pairs_label} & {r['params_m']:.2f} & {r['gflops_per_sec']:.3f} & "
            f"{_fmt(r['AP_0spk_pct'], best_ap[0])} & {_fmt(r['AP_1spk_pct'], best_ap[1])} & "
            f"{_fmt(r['AP_2spk_pct'], best_ap[2])} & {_fmt(r['AP_3spk_pct'], best_ap[3])} & "
            f"{_fmt(r['AP_4spk_pct'], best_ap[4])} & {_fmt(r['mAP_pct'], best_map)} & "
            f"{_fmt(r['AP_VAD_pct'], best_vad)} & {_fmt(r['AP_OSD_pct'], best_osd)} & "
            f"{_fmt(r['Accuracy_pct'], best_acc)} & {_fmt(r['Balanced_Acc_pct'], best_bacc)} & "
            f"{_fmt(r['MAE'], best_mae, 3)} & {prf} & "
            f"{_fmt(r['Dir_Abs_Delay_ms'], best_del, 0)}$\\pm${r['Dir_Abs_Delay_std_ms']:.0f} \\\\"
        )
    if include_cornell_refs:
        t1.append(r"\midrule")
        for ref in CORNELL_2022_REFERENCES:
            def _rc(v: float, dec: int = 1) -> str:
                return "--" if np.isnan(v) else f"{v:.{dec}f}"
            t1.append(
                f"{ref['label']} & {ref['pairs']} & -- & -- & "
                f"{_rc(ref['AP_0spk'])} & {_rc(ref['AP_1spk'])} & {_rc(ref['AP_2spk'])} & "
                f"{_rc(ref['AP_3spk'])} & {_rc(ref['AP_4spk'], 2)} & {_rc(ref['mAP'])} & "
                f"{_rc(ref['AP_VAD'])} & {_rc(ref['AP_OSD'])} & -- & -- & -- & -- & -- \\\\"
            )
    t1.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / f"{prefix}_table1_benchmark.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table 2 (Diagnostics & Exact-Step Transition F1)
    best_ex_p = df["Exact_Event_P_pct"].max()
    best_ex_r = df["Exact_Event_R_pct"].max()
    best_ex_f1 = df["Exact_Event_F1_pct"].max()
    best_ex_del = df["Exact_Abs_Delay_ms"].min()
    best_fp_dir = df["fp_to_gt_ratio"].min()
    best_fp_ex = df["exact_fp_to_gt_ratio"].min()

    t2 = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccr}",
        r"\toprule",
        r"\textbf{System} & \textbf{Best / Stop} & \textbf{VRAM} & \textbf{Best Val.} & \textbf{Test} & "
        r"\textbf{FP / GT} & \textbf{Exact Event} & \textbf{Ex.\,$\overline{|\Delta t_e|}$} & "
        r"\textbf{$0\!\leftrightarrow\!1$ Ex.\,F1} & \textbf{$1\!\leftrightarrow\!2$ Ex.\,F1} & "
        r"\textbf{$2\!\leftrightarrow\!3$ Ex.\,F1} & \textbf{$3\!\leftrightarrow\!4$ Ex.\,F1} \\",
        r" & \textbf{Epoch} & \textbf{[GiB]} & \textbf{Loss} & \textbf{Loss} & \textbf{(Dir. / Ex.)} & "
        r"\textbf{P / R / F1 [\%]} & \textbf{[ms]} & \textbf{($0\!\to\!1$ / $1\!\to\!0$)} & "
        r"\textbf{($1\!\to\!2$ / $2\!\to\!1$)} & \textbf{($2\!\to\!3$ / $3\!\to\!2$)} & "
        r"\textbf{($3\!\to\!4$ / $4\!\to\!3$)} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        rk = r["run_key"]
        spec = RUN_SPECS[rk]
        sub_t = trans_df[trans_df["run_key"] == rk].set_index("step")
        pair_cells = [
            f"{sub_t.loc[a, 'exact_f1_pct']:.1f} / {sub_t.loc[d, 'exact_f1_pct']:.1f}"
            for a, d, _ in TRANSITION_PAIRS
        ]
        ex_prf = (
            f"{_fmt(r['Exact_Event_P_pct'], best_ex_p)} / "
            f"{_fmt(r['Exact_Event_R_pct'], best_ex_r)} / "
            f"{_fmt(r['Exact_Event_F1_pct'], best_ex_f1)}"
        )
        t2.append(
            f"{spec.table_label} & {int(r['best_epoch'])} / {int(r['stopped_epoch'])} & "
            f"{r['train_vram_gb']:.2f} & {r['best_val_loss']:.4f} & {r['test_loss']:.4f} & "
            f"{_fmt(r['fp_to_gt_ratio'], best_fp_dir, 2)} / {_fmt(r['exact_fp_to_gt_ratio'], best_fp_ex, 2)}$\\times$ & "
            f"{ex_prf} & {_fmt(r['Exact_Abs_Delay_ms'], best_ex_del, 0)}$\\pm${r['Exact_Abs_Delay_std_ms']:.0f} & "
            + " & ".join(pair_cells)
            + r" \\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / f"{prefix}_table2_diagnostics.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")
    return df, trans_df


def export_postprocessing_comparison_tables(
    master_df: pd.DataFrame,
    tuning_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Exports master CSV, best-per-model leaderboard, val-vs-test table, and tuning optima."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    test_df = master_df[master_df["split"] == "test"].copy()
    val_df = master_df[master_df["split"] == "val"].copy()

    master_df.to_csv(TABLES_DIR / "master_all_runs_x_postprocessors.csv", index=False)

    # 1. Best-per-model Raw vs. Best Causal PP vs. Best Overall PP
    summary_rows: list[dict[str, Any]] = []
    for rk in ALL_RUNS:
        sub = test_df[test_df["run_key"] == rk]
        raw_r = sub[sub["pp_tag"] == "raw"].iloc[0]
        c_sub = sub[(sub["pp_tag"] != "raw") & (sub["pp_is_causal"])]
        best_c = c_sub.sort_values("Exact_Event_F1_pct", ascending=False).iloc[0]
        all_sub = sub[sub["pp_tag"] != "raw"]
        best_o = all_sub.sort_values("Exact_Event_F1_pct", ascending=False).iloc[0]

        summary_rows.append(
            {
                "run_key": rk,
                "regime": raw_r["regime"],
                "model": raw_r["model_short"],
                "raw_ExF1": raw_r["Exact_Event_F1_pct"],
                "raw_DirF1": raw_r["Dir_Event_F1_pct"],
                "raw_FPGT": raw_r["exact_fp_to_gt_ratio"],
                "raw_Delay_ms": raw_r["Exact_Abs_Delay_ms"],
                "raw_Acc": raw_r["Accuracy_pct"],
                "raw_BalAcc": raw_r["Balanced_Acc_pct"],
                "best_causal_pp": best_c["pp_tag"],
                "best_causal_hparams": best_c["pp_hparams"],
                "causal_ExF1": best_c["Exact_Event_F1_pct"],
                "d_causal_ExF1": best_c["delta_Exact_Event_F1_pct"],
                "causal_DirF1": best_c["Dir_Event_F1_pct"],
                "causal_FPGT": best_c["exact_fp_to_gt_ratio"],
                "causal_Delay_ms": best_c["Exact_Abs_Delay_ms"],
                "d_causal_Acc": best_c["delta_Accuracy_pct"],
                "d_causal_BalAcc": best_c["delta_Balanced_Acc_pct"],
                "best_overall_pp": best_o["pp_tag"],
                "best_overall_hparams": best_o["pp_hparams"],
                "overall_ExF1": best_o["Exact_Event_F1_pct"],
                "d_overall_ExF1": best_o["delta_Exact_Event_F1_pct"],
                "overall_DirF1": best_o["Dir_Event_F1_pct"],
                "overall_FPGT": best_o["exact_fp_to_gt_ratio"],
                "overall_Delay_ms": best_o["Exact_Abs_Delay_ms"],
                "d_overall_Acc": best_o["delta_Accuracy_pct"],
                "d_overall_BalAcc": best_o["delta_Balanced_Acc_pct"],
            }
        )
    best_df = pd.DataFrame(summary_rows)
    best_df.to_csv(TABLES_DIR / "best_postprocessor_per_model.csv", index=False)

    # Export clean LaTeX comparison table (Raw vs Best Causal vs Best Overall)
    tex_lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc|lcccc|lcccc}",
        r"\toprule",
        r"& & \multicolumn{4}{c|}{\textbf{Raw (No Post-Proc.)}} & "
        r"\multicolumn{5}{c|}{\textbf{Best Causal Post-Processor}} & "
        r"\multicolumn{5}{c}{\textbf{Best Overall Post-Processor}} \\",
        r"\textbf{Regime} & \textbf{Model} & \textbf{Ex.F1} & \textbf{FP/GT} & \textbf{Del.} & \textbf{Bal.} & "
        r"\textbf{Strategy} & \textbf{Ex.F1 ($\Delta$)} & \textbf{FP/GT} & \textbf{Del.} & \textbf{Bal.} & "
        r"\textbf{Strategy} & \textbf{Ex.F1 ($\Delta$)} & \textbf{FP/GT} & \textbf{Del.} & \textbf{Bal.} \\",
        r"\midrule",
    ]
    for idx, r in best_df.iterrows():
        if idx == 5:
            tex_lines.append(r"\midrule")
        reg_lbl = "NC" if r["regime"] == "noncausal" else "Causal"
        c_lbl = get_pp_spec(r["best_causal_pp"]).short_label
        o_lbl = get_pp_spec(r["best_overall_pp"]).short_label
        tex_lines.append(
            f"{reg_lbl} & {r['model']} & {r['raw_ExF1']:.1f} & {r['raw_FPGT']:.2f} & "
            f"{r['raw_Delay_ms']:.0f} & {r['raw_BalAcc']:.1f} & "
            f"{c_lbl} & {r['causal_ExF1']:.1f} ({r['d_causal_ExF1']:+.1f}) & {r['causal_FPGT']:.2f} & "
            f"{r['causal_Delay_ms']:.0f} & {r['raw_BalAcc'] + r['d_causal_BalAcc']:.1f} & "
            f"{o_lbl} & {r['overall_ExF1']:.1f} ({r['d_overall_ExF1']:+.1f}) & {r['overall_FPGT']:.2f} & "
            f"{r['overall_Delay_ms']:.0f} & {r['raw_BalAcc'] + r['d_overall_BalAcc']:.1f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table_postproc_raw_vs_best.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # 2. Mean performance per post-processor aggregated across each regime (5 runs each)
    agg_cols = [
        "Exact_Event_P_pct",
        "Exact_Event_R_pct",
        "Exact_Event_F1_pct",
        "delta_Exact_Event_F1_pct",
        "Dir_Event_F1_pct",
        "exact_fp_to_gt_ratio",
        "Exact_Abs_Delay_ms",
        "delta_Exact_Abs_Delay_ms",
        "Accuracy_pct",
        "delta_Accuracy_pct",
        "Balanced_Acc_pct",
        "delta_Balanced_Acc_pct",
        "mAP_pct",
        "delta_mAP_pct",
    ]
    regime_pp_df = (
        test_df.groupby(["regime", "pp_tag", "pp_short", "pp_group", "pp_is_causal", "pp_is_tuned"], as_index=False)[agg_cols]
        .mean()
        .sort_values(["regime", "Exact_Event_F1_pct"], ascending=[False, False])
    )
    regime_pp_df.to_csv(TABLES_DIR / "postprocessor_ranking_by_regime.csv", index=False)

    # 3. Validation-to-Test generalization table
    val_test_df = pd.merge(
        val_df[["run_key", "regime", "model_short", "pp_tag", "pp_short", "pp_group", "pp_is_tuned",
                "Exact_Event_F1_pct", "delta_Exact_Event_F1_pct", "exact_fp_to_gt_ratio", "Exact_Abs_Delay_ms"]],
        test_df[["run_key", "pp_tag", "Exact_Event_F1_pct", "delta_Exact_Event_F1_pct",
                 "exact_fp_to_gt_ratio", "Exact_Abs_Delay_ms", "pp_hparams"]],
        on=["run_key", "pp_tag"],
        suffixes=("_val", "_test"),
    )
    val_test_df["val_minus_test_ExF1"] = (
        val_test_df["Exact_Event_F1_pct_val"] - val_test_df["Exact_Event_F1_pct_test"]
    )
    val_test_df.to_csv(TABLES_DIR / "val_vs_test_generalization.csv", index=False)

    # 4. Validation tuning optima & grid sensitivity summary across all 70 (run, strategy) pairs
    optima_rows: list[dict[str, Any]] = []
    if tuning_df is not None and not tuning_df.empty:
        meta_cols = {
            "run_key", "regime", "arch_key", "model_short", "pp_tag", "pp_label", "pp_short",
            "candidate_idx", "feasible", "objective", "objective_score", "Accuracy",
            "Balanced_Accuracy", "MAE", "F1score_overall", "F1score_exact_overall",
            "delay_abs_mean_overall", "delay_abs_mean_exact_overall", "fp_to_gt_ratio",
            "exact_fp_to_gt_ratio", "selected", "val_Exact_Event_F1_pct",
            "val_Dir_Event_F1_pct", "val_Accuracy_pct", "val_Balanced_Acc_pct",
            "val_Exact_Delay_ms",
        }
        for (rk, tag), grp in tuning_df.groupby(["run_key", "pp_tag"], sort=False):
            sel_rows = grp[grp["selected"] == True]  # noqa: E712
            sel = sel_rows.iloc[0] if not sel_rows.empty else grp.sort_values("val_Exact_Event_F1_pct", ascending=False).iloc[0]
            pcols = [c for c in grp.columns if c not in meta_cols and grp[c].notna().any()]
            param_str = ", ".join(f"{c}={sel[c]}" for c in pcols)
            t_hit = test_df[(test_df["run_key"] == rk) & (test_df["pp_tag"] == tag)]
            test_f1 = float(t_hit["Exact_Event_F1_pct"].iloc[0]) if not t_hit.empty else float("nan")
            vmin_f1 = float(grp["val_Exact_Event_F1_pct"].min())
            vmax_f1 = float(sel["val_Exact_Event_F1_pct"])
            optima_rows.append(
                {
                    "run_key": rk,
                    "regime": sel["regime"],
                    "model_short": sel["model_short"],
                    "pp_tag": tag,
                    "pp_label": sel["pp_label"],
                    "num_candidates": int(len(grp)),
                    "selected_params": param_str,
                    "val_min_ExF1_pct": vmin_f1,
                    "val_max_ExF1_pct": vmax_f1,
                    "val_span_pp": vmax_f1 - vmin_f1,
                    "test_ExF1_pct": test_f1,
                    "val_minus_test_pp": vmax_f1 - test_f1,
                }
            )
    optima_df = pd.DataFrame(optima_rows)
    if not optima_df.empty:
        optima_df.to_csv(TABLES_DIR / "validation_tuning_selected_optima.csv", index=False)

    return {
        "best_per_model": best_df,
        "regime_pp_ranking": regime_pp_df,
        "val_vs_test": val_test_df,
        "val_tuning_optima": optima_df,
    }


if IN_INTERACTIVE:
    COMP_TABLES = export_postprocessing_comparison_tables(BUNDLE["master_df"], BUNDLE["tuning_df"])
    try:
        from IPython.display import display

        display(COMP_TABLES["best_per_model"])
        display(COMP_TABLES["regime_pp_ranking"].head(12))
    except Exception:
        pass


#%% Cell 4: Journal 3 Replica Figures (Raw & Post-Processed, Non-Causal & Causal)
def plot_journal3_fig1_ap_pareto(
    master_df: pd.DataFrame,
    run_keys: list[str],
    pp_map: dict[str, str],
    title_suffix: str = "",
    split: str = "test",
    show_causal_overlay: bool = False,
) -> plt.Figure:
    """Journal 3 Fig. 1 replica: (a) Class-wise + Aggregate AP and (b) Params vs mAP Pareto."""
    apply_publication_style()
    df = build_regime_slice_df(master_df, run_keys, pp_map, split=split)
    fig, (ax_ap, ax_par) = plt.subplots(
        1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.58, 1.0], "wspace": 0.25}
    )

    ap_cols = ["AP_0spk_pct", "AP_1spk_pct", "AP_2spk_pct", "AP_3spk_pct", "AP_4spk_pct", "mAP_pct", "AP_OSD_pct"]
    ap_labels = [r"$\mathrm{AP}_0$", r"$\mathrm{AP}_1$", r"$\mathrm{AP}_2$", r"$\mathrm{AP}_3$",
                 r"$\mathrm{AP}_4$", r"$\mathrm{mAP}$", r"$\mathrm{AP}_{\mathrm{OSD}}$"]
    n_models = len(df)
    x_pos = np.arange(len(ap_cols), dtype=np.float64)
    x_pos[-2:] += 0.32
    bar_w = 0.78 / n_models

    for i, row in df.iterrows():
        spec = RUN_SPECS[row["run_key"]]
        offsets = x_pos + (i - (n_models - 1) / 2.0) * bar_w
        ax_ap.bar(
            offsets,
            [float(row[c]) for c in ap_cols],
            width=bar_w * 0.92,
            color=spec.color,
            edgecolor="white",
            linewidth=0.35,
            label=spec.short_label,
            zorder=3,
        )

    ax_ap.axvline(0.5 * (x_pos[4] + x_pos[5]), color="#666666", linestyle="--", linewidth=0.8, zorder=2)
    ax_ap.set_xticks(x_pos)
    ax_ap.set_xticklabels(ap_labels)
    ymin = max(0.0, float(df[ap_cols].min().min()) - 6.0)
    ax_ap.set_ylim(ymin, 103.5)
    ax_ap.set_ylabel("Average Precision [%]")
    ax_ap.set_title(f"(a) Speaker-Count & Aggregate AP{title_suffix}")
    ax_ap.grid(axis="y", zorder=0)
    ax_ap.spines["top"].set_visible(False)
    ax_ap.spines["right"].set_visible(False)

    # Panel (b): Params vs mAP Pareto
    df_idx = df.set_index("arch_key")
    for fam_keys, ls in [(["early_fur4", "early_all28"], "-"), (["film_fur4", "film_all28"], "--")]:
        if all(k in df_idx.index for k in fam_keys):
            ax_par.plot(
                [float(df_idx.loc[k, "params_m"]) for k in fam_keys],
                [float(df_idx.loc[k, "mAP_pct"]) for k in fam_keys],
                linestyle=ls, color="#888888", linewidth=1.0, alpha=0.85, zorder=2,
            )

    offsets_map = {
        "logmel": (7, -1, "left", "center"),
        "early_fur4": (0, -9, "center", "top"),
        "early_all28": (7, -1, "left", "center"),
        "film_fur4": (0, -9, "center", "top"),
        "film_all28": (0, 7, "center", "bottom"),
    }
    for _, row in df.iterrows():
        spec = RUN_SPECS[row["run_key"]]
        xv, yv = float(row["params_m"]), float(row["mAP_pct"])
        ax_par.scatter(xv, yv, s=48, color=spec.color, marker=spec.marker, edgecolor="black", linewidth=0.55, zorder=4)
        dx, dy, ha, va = offsets_map.get(spec.arch_key, (6, 4, "left", "bottom"))
        ax_par.annotate(
            f"{spec.short_label}\n({row['gflops_per_sec']:.2f} GF/s, ExF1 {row['Exact_Event_F1_pct']:.1f}%)",
            xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=STYLE_CONFIG["annot_fontsize"] - 0.4, color="#222222", linespacing=1.08,
        )

    if show_causal_overlay and run_keys == NONCAUSAL_RUNS:
        c_df = build_regime_slice_df(master_df, CAUSAL_RUNS, {k: "raw" for k in CAUSAL_RUNS}, split=split)
        for _, crow in c_df.iterrows():
            cspec = RUN_SPECS[crow["run_key"]]
            ax_par.scatter(
                float(crow["params_m"]), float(crow["mAP_pct"]),
                s=34, facecolor="white", edgecolor=cspec.color, marker=cspec.marker, linewidth=1.0, zorder=3,
            )

    ax_par.set_xscale("log")
    ax_par.set_xlim(2.2, 2600.0)
    ax_par.set_xticks([5, 15, 70, 500])
    ax_par.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ym_lo = float(df["mAP_pct"].min()) - 2.2
    ym_hi = float(df["mAP_pct"].max()) + 2.2
    ax_par.set_ylim(ym_lo, ym_hi)
    ax_par.set_xlabel("Trainable Parameters [M] (log scale)")
    ax_par.set_ylabel("Macro-AP (mAP) [%]")
    ax_par.set_title("(b) Complexity–Accuracy Pareto")
    ax_par.grid(True, which="major", zorder=0)
    ax_par.spines["top"].set_visible(False)
    ax_par.spines["right"].set_visible(False)

    handles, labels = ax_ap.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=len(handles), frameon=False, handlelength=1.4, columnspacing=1.2)
    return fig


def plot_journal3_fig2_confmats(
    cms: dict[str, dict[str, dict[str, np.ndarray]]],
    run_keys: list[str],
    pp_map: dict[str, str],
    norm_mode: str = "row",  # "row" | "col" | "f1_dice" | "diff_vs_raw"
    split: str = "test",
    suptitle: str | None = None,
) -> plt.Figure:
    """Journal 3 Fig. 2 replica: 1×N normalized 5×5 confusion matrices (plus `diff_vs_raw`)."""
    apply_publication_style()
    n_models = len(run_keys)
    fig, axes = plt.subplots(
        1, n_models, figsize=(max(6.8, 1.45 * n_models), 2.35),
        sharey=True, gridspec_kw={"wspace": 0.07},
    )
    if n_models == 1:
        axes = [axes]

    last_im = None
    for idx, (ax, rk) in enumerate(zip(axes, run_keys)):
        tag = pp_map[rk]
        cm = cms[split][rk][tag]
        d = compute_cm_derived_metrics(cm)
        cm_f = cm.astype(np.float64)
        row_s = cm_f.sum(axis=1, keepdims=True)
        col_s = cm_f.sum(axis=0, keepdims=True)

        if norm_mode == "row":
            mat, vmin, vmax, cmap = 100.0 * _safe_div(cm_f, row_s), 0.0, 100.0, "Blues"
        elif norm_mode == "col":
            mat, vmin, vmax, cmap = 100.0 * _safe_div(cm_f, col_s), 0.0, 100.0, "Blues"
        elif norm_mode == "f1_dice":
            mat, vmin, vmax, cmap = 100.0 * _safe_div(2.0 * cm_f, row_s + col_s), 0.0, 100.0, "Blues"
        elif norm_mode == "diff_vs_raw":
            raw_f = cms[split][rk]["raw"].astype(np.float64)
            mat_pp = 100.0 * _safe_div(cm_f, row_s)
            mat_raw = 100.0 * _safe_div(raw_f, raw_f.sum(axis=1, keepdims=True))
            mat, vmin, vmax, cmap = mat_pp - mat_raw, -12.0, 12.0, "RdBu_r"
        else:
            raise ValueError(f"Unsupported norm_mode={norm_mode!r}")

        last_im = ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
        spec = RUN_SPECS[rk]
        pp_short = get_pp_spec(tag).short_label
        ax.set_title(
            f"{spec.short_label} [{pp_short}]\nAcc {d['accuracy_pct']:.1f}% | Bal {d['balanced_acc_pct']:.1f}%",
            fontsize=5.9, linespacing=1.15, pad=4,
        )
        ax.set_xticks(range(5))
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_xlabel("Predicted $K$")
        ax.set_yticks(range(5))
        if idx == 0:
            ax.set_yticklabels([f"{k} ({p:.1f}%)" for k, p in zip(CLASS_LABELS, d["true_dist_pct"])])
            ax.set_ylabel("True $K$ (Share)")
        else:
            ax.tick_params(axis="y", length=2)

        for r_i in range(5):
            for c_i in range(5):
                val = mat[r_i, c_i]
                if norm_mode == "diff_vs_raw":
                    txt = f"{val:+.1f}"
                    t_color = "white" if abs(val) > 0.55 * vmax else "black"
                else:
                    txt = f"{val:.1f}"
                    t_color = "white" if val > 55.0 else "black"
                ax.text(
                    c_i, r_i, txt, ha="center", va="center", color=t_color,
                    fontsize=5.4, fontweight="bold" if r_i == c_i else "normal",
                )

    cbar = fig.colorbar(last_im, ax=axes, fraction=0.013, pad=0.015)
    cbar.set_label(
        "Δ Row Recall vs. Raw [pp]" if norm_mode == "diff_vs_raw" else "Row-Norm. Recall [%]",
        fontsize=7.3,
    )
    if suptitle:
        fig.suptitle(suptitle, y=1.06, fontsize=8.8)
    return fig


def plot_journal3_fig3_events_timeline(
    master_df: pd.DataFrame,
    pp_configs: dict[str, dict[str, Any]],
    run_keys: list[str],
    pp_map: dict[str, str],
    timeline_run_keys: list[str],
    use_exact_bars: bool = True,
    delay_mode: str = "exact",
    recording_id: str = TIMELINE_CONFIG["recording_id"],
    window_s: tuple[float, float] = TIMELINE_CONFIG["window_s"],
    single_ch_mic: int = TIMELINE_CONFIG["single_ch_mic"],
    split: str = "test",
    suptitle: str | None = None,
) -> plt.Figure:
    """Journal 3 Fig. 3 replica: (a) Event P/R/F1 & FP/GT, (b) Delay violins, (c) Timeline."""
    apply_publication_style()
    df = build_regime_slice_df(master_df, run_keys, pp_map, split=split)
    is_causal_regime = all(RUN_SPECS[k].regime == "causal" for k in run_keys)

    fig = plt.figure(figsize=(7.4, 5.15))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.42], hspace=0.45)
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)
    ax_prf = fig.add_subplot(top_gs[0])
    ax_del = fig.add_subplot(top_gs[1])

    x = np.arange(len(df), dtype=np.float64)
    bw = 0.25
    p_col = "Exact_Event_P_pct" if use_exact_bars else "Dir_Event_P_pct"
    r_col = "Exact_Event_R_pct" if use_exact_bars else "Dir_Event_R_pct"
    f_col = "Exact_Event_F1_pct" if use_exact_bars else "Dir_Event_F1_pct"
    ratio_col = "exact_fp_to_gt_ratio" if use_exact_bars else "fp_to_gt_ratio"

    for idx, (col, lbl, col_hex) in enumerate([
        (p_col, "Precision", "#4E79A7"),
        (r_col, "Recall", "#59A14F"),
        (f_col, "F1 Score", "#E15759"),
    ]):
        ax_prf.bar(
            x + (idx - 1.0) * bw, df[col].to_numpy(), width=bw * 0.9,
            color=col_hex, edgecolor="white", linewidth=0.35, label=lbl, zorder=3,
        )
    for i, row in df.iterrows():
        top_y = max(row[p_col], row[r_col], row[f_col])
        ax_prf.text(
            x[i], top_y + 1.8, f"FP/GT\n{row[ratio_col]:.2f}x",
            ha="center", va="bottom", fontsize=5.9, color="#333333", linespacing=0.95,
        )

    ax_prf.set_xticks(x)
    ax_prf.set_xticklabels([RUN_SPECS[k].short_label for k in df["run_key"]], rotation=15, ha="right")
    ax_prf.set_ylim(0.0, 121.0)
    ax_prf.set_ylabel("Exact Event Metric [%]" if use_exact_bars else "Dir. Event Metric [%]")
    ax_prf.set_title("(a) Event Tracking & Boundary Chattering")
    ax_prf.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=3,
                  handlelength=1.1, columnspacing=0.9, fontsize=6.6)
    ax_prf.grid(axis="y", zorder=0)
    ax_prf.spines["top"].set_visible(False)
    ax_prf.spines["right"].set_visible(False)

    # Panel (b): Split violins for Act vs Deact signed delays
    act_k = "exact_act_ms" if delay_mode == "exact" else "dir_act_ms"
    deact_k = "exact_deact_ms" if delay_mode == "exact" else "dir_deact_ms"
    act_data, deact_data = [], []
    for rk in df["run_key"]:
        ev = load_event_details(rk, pp_map[rk], split=split)
        act_data.append(ev["delays"][act_k])
        deact_data.append(ev["delays"][deact_k])

    _draw_split_delay_violins(
        ax_del, x, act_data, deact_data,
        xlabels=[RUN_SPECS[k].short_label for k in df["run_key"]],
        ylim_ms=(-60.0, 1180.0) if is_causal_regime else (-1060.0, 1380.0),
        title="(b) Exact-Step Delay (Violin + IQR / Med.)" if delay_mode == "exact" else "(b) Dir. Delay",
        ylabel="Exact Signed Delay $\\Delta t_e$ [ms]" if delay_mode == "exact" else "Signed Delay $\\Delta t_e$ [ms]",
    )

    # Panel (c): Stacked stitched timelines replayed from saved test_frame_outputs.npz
    t0_s, t1_s = window_s
    bot_gs = outer[1].subgridspec(len(timeline_run_keys), 1, hspace=0.14)
    tl_axes = [fig.add_subplot(bot_gs[i]) for i in range(len(timeline_run_keys))]
    for idx, (ax, rk) in enumerate(zip(tl_axes, timeline_run_keys)):
        if idx > 0:
            ax.sharex(tl_axes[0])
        spec = RUN_SPECS[rk]
        tag = pp_map[rk]
        rec = replay_postprocessor_on_recording(
            rk, tag, pp_configs, recording_id=recording_id, split=split, single_ch_mic=single_ch_mic
        )
        t_axis = np.arange(len(rec["targets"]), dtype=np.float64) * rec["frame_shift_s"]
        mask = (t_axis >= t0_s) & (t_axis <= t1_s)
        t_w = t_axis[mask] - t0_s
        gt_w, pr_w = rec["targets"][mask], rec["preds"][mask]
        _draw_timeline_strip(
            ax, t_w, gt_w, pr_w, color=spec.color,
            badge_prefix=f"{spec.short_label} [{get_pp_spec(tag).short_label}]",
        )
        if idx < len(timeline_run_keys) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(f"Elapsed Time from $t = {t0_s:.0f}\\,\\mathrm{{s}}$ [s] (AMI {recording_id})")

    tl_axes[0].set_title("(c) Continuous Stitched Predictions $\\widehat{K}_t$ (Shaded: Ground Truth $K_t$)")
    tl_axes[len(timeline_run_keys) // 2].set_ylabel("Speakers")
    if suptitle:
        fig.suptitle(suptitle, y=0.995, fontsize=9.0)
    return fig


def _draw_split_delay_violins(
    ax: plt.Axes,
    x: np.ndarray,
    act_data: list[np.ndarray],
    deact_data: list[np.ndarray],
    xlabels: list[str],
    ylim_ms: tuple[float, float],
    title: str,
    ylabel: str,
    rotation: float = 15.0,
) -> None:
    """Draws publication-grade split violins (Activation left, Deactivation right) + IQR/median."""
    safe_act = [a if len(a) > 1 else np.array([0.0, 0.0], dtype=np.float32) for a in act_data]
    safe_deact = [d if len(d) > 1 else np.array([0.0, 0.0], dtype=np.float32) for d in deact_data]

    vp_act = ax.violinplot(
        safe_act, positions=x, widths=0.80, side="low",
        showmeans=False, showmedians=False, showextrema=False, bw_method=0.20,
    )
    vp_deact = ax.violinplot(
        safe_deact, positions=x, widths=0.80, side="high",
        showmeans=False, showmedians=False, showextrema=False, bw_method=0.20,
    )
    for body in vp_act["bodies"]:
        body.set_facecolor("#6BAED6")
        body.set_edgecolor("#1F4E78")
        body.set_linewidth(0.7)
        body.set_alpha(0.85)
        body.set_zorder(2)
    for body in vp_deact["bodies"]:
        body.set_facecolor("#FDAE6B")
        body.set_edgecolor("#A63603")
        body.set_linewidth(0.7)
        body.set_alpha(0.85)
        body.set_zorder(2)

    iqr_dx = 0.07
    for idx_m, (a_arr, d_arr) in enumerate(zip(act_data, deact_data)):
        if len(a_arr) > 0:
            q25, med, q75 = np.percentile(a_arr, [25.0, 50.0, 75.0])
            ax.plot([x[idx_m] - iqr_dx, x[idx_m] - iqr_dx], [q25, q75], color="#1F4E78", lw=1.55, solid_capstyle="round", zorder=4)
            ax.scatter([x[idx_m] - iqr_dx], [med], s=11.0, facecolor="white", edgecolor="#1F4E78", lw=0.85, zorder=5)
        if len(d_arr) > 0:
            q25, med, q75 = np.percentile(d_arr, [25.0, 50.0, 75.0])
            ax.plot([x[idx_m] + iqr_dx, x[idx_m] + iqr_dx], [q25, q75], color="#A63603", lw=1.55, solid_capstyle="round", zorder=4)
            ax.scatter([x[idx_m] + iqr_dx], [med], s=11.0, facecolor="white", edgecolor="#A63603", lw=0.85, zorder=5)

    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.75, zorder=1)
    ax.axhline(1000.0, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
    if ylim_ms[0] < -200.0:
        ax.axhline(-1000.0, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
        ax.set_yticks([-1000, -500, 0, 500, 1000])
    else:
        ax.set_yticks([0, 250, 500, 750, 1000])

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=rotation, ha="right")
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_ylim(*ylim_ms)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(
        handles=[
            Patch(facecolor="#6BAED6", edgecolor="#1F4E78", label="Activation (left)"),
            Patch(facecolor="#FDAE6B", edgecolor="#A63603", label="Deactivation (right)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2,
        handlelength=1.1, columnspacing=0.9, fontsize=6.6,
    )
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_timeline_strip(
    ax: plt.Axes,
    t_w: np.ndarray,
    gt_w: np.ndarray,
    pr_w: np.ndarray,
    color: str,
    badge_prefix: str,
) -> None:
    """Draws one clean shaded-GT vs step-prediction timeline strip with inline stats badge."""
    ax.fill_between(t_w, 0, gt_w, step="post", color="#D0D0D0", alpha=0.85, zorder=1)
    ax.step(t_w, gt_w, where="post", color="#666666", linewidth=0.75, zorder=2)
    ax.step(t_w, pr_w, where="post", color=color, linewidth=1.15, zorder=3)
    ax.set_ylim(-0.15, 4.78)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlim(float(t_w[0]), float(t_w[-1]))
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    win_acc = 100.0 * float(np.mean(pr_w == gt_w))
    win_trans = int(np.sum(np.abs(np.diff(pr_w, prepend=pr_w[:1]))))
    gt_trans = int(np.sum(np.abs(np.diff(gt_w, prepend=gt_w[:1]))))
    ax.text(
        0.992, 0.94,
        f"{badge_prefix} | Acc {win_acc:.1f}% | Trans {win_trans} vs. GT {gt_trans}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CCCCCC", alpha=0.93),
    )


#%% Cell 5: Fig D — Global Overview Heatmaps (All 10 Models × Raw + 9 Val.-Tuned Strategies)
def plot_global_heatmaps(
    master_df: pd.DataFrame,
    metrics_spec: list[tuple[str, str, str, str, tuple[float, float] | None]] | None = None,
    split: str = "test",
) -> plt.Figure:
    """Plots a 2×2 heatmap overview across all 10 runs × Raw + 9 validation-tuned strategies."""
    apply_publication_style()
    if metrics_spec is None:
        metrics_spec = [
            ("Exact_Event_F1_pct", "(a) Exact-Step Event F1 [%]", "YlGnBu", ".1f", (20.0, 68.0)),
            ("delta_Exact_Event_F1_pct", "(b) Δ Exact Event F1 vs. Raw [pp]", "RdBu", "+.1f", (-25.0, 25.0)),
            ("exact_fp_to_gt_ratio", "(c) Exact Chattering Ratio (FP / GT) [×]", "YlOrRd", ".2f", (0.0, 2.5)),
            ("Exact_Abs_Delay_ms", "(d) Exact Mean Abs. Delay |Δt_e| [ms]", "viridis_r", ".0f", (180.0, 420.0)),
        ]

    sub = master_df[master_df["split"] == split]
    pp_cols = [p for p in ORDERED_PP_TAGS if p in set(sub["pp_tag"])]
    row_order = ALL_RUNS

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), sharey=True, gridspec_kw={"hspace": 0.40, "wspace": 0.14})
    axes_flat = axes.ravel()

    for ax_idx, (ax, (col, title, cmap_name, fmt, vlim)) in enumerate(zip(axes_flat, metrics_spec)):
        piv = sub.pivot(index="run_key", columns="pp_tag", values=col).reindex(index=row_order, columns=pp_cols)
        mat = piv.to_numpy(dtype=np.float64)

        cmap = matplotlib.colormaps[cmap_name].copy()
        cmap.set_bad(color="#F0F0F0")
        vmin = float(np.nanmin(mat)) if vlim is None else vlim[0]
        vmax = float(np.nanmax(mat)) if vlim is None else vlim[1]

        im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9.0, pad=6)
        ax.set_yticks(range(len(row_order)))
        if ax_idx % 2 == 0:
            ax.set_yticklabels([RUN_SPECS[r].label for r in row_order], fontsize=7.0)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xticks(range(len(pp_cols)))
        ax.set_xticklabels([get_pp_spec(p).short_label for p in pp_cols], rotation=36, ha="right", fontsize=6.8)

        # Structural dividers: Non-Causal vs Causal models; Raw | 5 Causal Strategies | 4 Non-Causal Strategies
        ax.axhline(4.5, color="black", linewidth=1.5)
        for v_sep in [0.5, 5.5]:
            if v_sep < len(pp_cols) - 0.5:
                ax.axvline(v_sep, color="black", linestyle="--", linewidth=0.85, alpha=0.7)

        # Annotate cell values and star the best cell per row
        is_lower_better = col in {"exact_fp_to_gt_ratio", "fp_to_gt_ratio", "Exact_Abs_Delay_ms", "Dir_Abs_Delay_ms", "MAE"}
        for r_i in range(mat.shape[0]):
            valid_row = mat[r_i, ~np.isnan(mat[r_i])]
            best_v = float(np.min(valid_row) if is_lower_better else np.max(valid_row)) if len(valid_row) else np.nan
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                if np.isnan(val):
                    continue
                norm_v = np.clip((val - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
                if cmap_name in {"RdBu", "RdBu_r"}:
                    t_col = "white" if abs(norm_v - 0.5) > 0.30 else "black"
                else:
                    t_col = "white" if norm_v > 0.60 else "black"
                is_best = np.isclose(val, best_v, atol=1e-4)
                ax.text(
                    c_i, r_i, f"{val:{fmt}}", ha="center", va="center",
                    color=t_col, fontsize=5.3, fontweight="bold" if is_best else "normal",
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
        cbar.ax.tick_params(labelsize=6.5)

    fig.suptitle(
        "Global Post-Processing Matrix: 10 Cornell AMI Runs (5 Non-Causal Top / 5 Causal Bottom) × All Strategies",
        y=0.985, fontsize=10.2, fontweight="bold",
    )
    return fig


if IN_INTERACTIVE:
    save_figure(plot_global_heatmaps(BUNDLE["master_df"]), "figD_global_heatmaps", subdir="comparisons")


#%% Cell 6: Fig E — Event Precision–Recall & Chattering-Reduction Trajectories
def plot_pr_and_chattering_trajectories(
    master_df: pd.DataFrame,
    regime: str = "noncausal",
    highlight_models: list[str] | None = None,
    pp_tags: list[str] | None = None,
    split: str = "test",
) -> plt.Figure:
    """Plots (a) Exact Event Precision vs Recall with iso-F1 curves and (b) FP/GT vs Exact F1."""
    apply_publication_style()
    if highlight_models is None:
        highlight_models = ["nc_logmel", "nc_early_fur4", "nc_early_all28", "nc_film_all28"] if regime == "noncausal" else ["c_logmel", "c_early_fur4", "c_early_all28", "c_film_all28"]
    if pp_tags is None:
        pp_tags = FOCAL_NONCAUSAL_PPS if regime == "noncausal" else FOCAL_CAUSAL_PPS

    sub = master_df[(master_df["split"] == split) & (master_df["run_key"].isin(highlight_models)) & (master_df["pp_tag"].isin(pp_tags))]

    fig, (ax_pr, ax_ch) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"wspace": 0.25})

    # Iso-F1 background contours on Panel (a)
    r_grid = np.linspace(15.0, 86.5, 200)
    for f1_lvl in [20, 30, 40, 50, 60, 70]:
        denom = 2.0 * r_grid - f1_lvl
        valid = denom > 0
        p_curve = (f1_lvl * r_grid[valid]) / denom[valid]
        mask = (p_curve >= 5.0) & (p_curve <= 91.0)
        if np.any(mask):
            ax_pr.plot(r_grid[valid][mask], p_curve[mask], color="#CCCCCC", linestyle="--", linewidth=0.7, zorder=0)
            ax_pr.text(
                r_grid[valid][mask][-1], p_curve[mask][-1] + 0.6, f"F1={f1_lvl}",
                fontsize=6.0, color="#777777", ha="right", va="bottom", clip_on=True,
            )

    for rk in highlight_models:
        mspec = RUN_SPECS[rk]
        msub = sub[sub["run_key"] == rk]
        raw_row = msub[msub["pp_tag"] == "raw"].iloc[0]

        # Plot Raw anchor
        ax_pr.scatter(raw_row["Exact_Event_R_pct"], raw_row["Exact_Event_P_pct"], s=80, color=mspec.color,
                      marker="X", edgecolor="black", linewidth=0.9, zorder=6)
        ax_ch.scatter(raw_row["exact_fp_to_gt_ratio"], raw_row["Exact_Event_F1_pct"], s=80, color=mspec.color,
                      marker="X", edgecolor="black", linewidth=0.9, zorder=6)

        for _, row in msub[msub["pp_tag"] != "raw"].iterrows():
            pspec = get_pp_spec(row["pp_tag"])
            # Subtle trajectory vector from Raw -> PP
            ax_pr.plot(
                [raw_row["Exact_Event_R_pct"], row["Exact_Event_R_pct"]],
                [raw_row["Exact_Event_P_pct"], row["Exact_Event_P_pct"]],
                color=mspec.color, alpha=0.25, linewidth=0.85, zorder=2,
            )
            ax_pr.scatter(
                row["Exact_Event_R_pct"], row["Exact_Event_P_pct"],
                s=44, facecolor=mspec.color, edgecolor="black", marker=pspec.marker, linewidth=0.5, alpha=0.92, zorder=4,
            )

            ax_ch.plot(
                [raw_row["exact_fp_to_gt_ratio"], row["exact_fp_to_gt_ratio"]],
                [raw_row["Exact_Event_F1_pct"], row["Exact_Event_F1_pct"]],
                color=mspec.color, alpha=0.25, linewidth=0.85, zorder=2,
            )
            ax_ch.scatter(
                row["exact_fp_to_gt_ratio"], row["Exact_Event_F1_pct"],
                s=44, facecolor=mspec.color, edgecolor="black", marker=pspec.marker, linewidth=0.5, alpha=0.92, zorder=4,
            )

    ax_pr.set_xlabel("Exact-Step Event Recall [%]")
    ax_pr.set_ylabel("Exact-Step Event Precision [%]")
    ax_pr.set_xlim(25.0, 88.0)
    ax_pr.set_ylim(5.0, 92.0)
    ax_pr.set_title(f"(a) Exact Event Precision–Recall Shift ({regime.upper()})")
    ax_pr.grid(True, zorder=0)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)

    ax_ch.set_xscale("log")
    ax_ch.axvline(1.0, color="#666666", linestyle=":", linewidth=0.85)
    ax_ch.set_xlabel("Exact-Step Chattering Ratio (FP / GT) [×, log scale]")
    ax_ch.set_ylabel("Exact-Step Event F1 [%]")
    ax_ch.set_title(f"(b) Chattering Suppression vs. Event F1 ({regime.upper()})")
    ax_ch.grid(True, which="both", zorder=0)
    ax_ch.spines["top"].set_visible(False)
    ax_ch.spines["right"].set_visible(False)

    # Separate clean legends: Color = Model, Marker = Post-Processor
    model_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=RUN_SPECS[rk].color,
                   markeredgecolor="black", markersize=7, label=RUN_SPECS[rk].short_label)
        for rk in highlight_models
    ]
    pp_handles = [
        plt.Line2D([0], [0], marker=get_pp_spec(tag).marker, color="w", markerfacecolor="#666666",
                   markeredgecolor="black", markersize=6.5, label=get_pp_spec(tag).short_label)
        for tag in pp_tags
    ]
    ax_pr.legend(handles=model_handles, title="Color = Model", loc="lower left", fontsize=6.6, title_fontsize=7.0, framealpha=0.9)
    ax_ch.legend(handles=pp_handles, title="Marker = Post-Proc.", loc="lower left", fontsize=6.4, title_fontsize=7.0, ncol=2, framealpha=0.9)
    return fig


if IN_INTERACTIVE:
    for _reg in ["noncausal", "causal"]:
        save_figure(plot_pr_and_chattering_trajectories(BUNDLE["master_df"], regime=_reg), f"figE_pr_chattering_{_reg}", subdir="comparisons")


#%% Cell 7: Fig F — Multi-Objective Trade-Off Frontiers (F1 vs. Delay, Latency, Acc, BalAcc, mAP)
def plot_multi_objective_tradeoffs(
    master_df: pd.DataFrame,
    run_key: str,
    pp_tags: list[str] | None = None,
    split: str = "test",
) -> plt.Figure:
    """Plots 2×2 trade-off panels for ONE model across all (or focal) post-processors."""
    apply_publication_style()
    spec = RUN_SPECS[run_key]
    sub = master_df[(master_df["split"] == split) & (master_df["run_key"] == run_key)].copy()
    if pp_tags is not None:
        sub = sub[sub["pp_tag"].isin(pp_tags)]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), gridspec_kw={"hspace": 0.34, "wspace": 0.25})
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Helper to compute finite plotting lookahead (map inf full-recording Viterbi to 500 ms marker slot)
    def _plot_la(val: float) -> float:
        return 500.0 if (np.isinf(val) or np.isnan(val)) else float(val)

    def _annotate_staggered(
        ax: plt.Axes,
        pts_list: list[tuple[float, float, str]],
    ) -> None:
        """Annotates points with simple greedy vertical staggering to reduce label overlap."""
        if not pts_list:
            return
        xs = np.array([p[0] for p in pts_list], dtype=np.float64)
        ys = np.array([p[1] for p in pts_list], dtype=np.float64)
        x_span = max(float(np.ptp(xs)), 1e-6)
        y_span = max(float(np.ptp(ys)), 1e-6)
        placed: list[tuple[float, float]] = []
        offsets = [(5, 4), (5, -9), (-5, 5), (-5, -9), (6, 12), (6, -16), (-6, 12)]
        for xv, yv, txt in sorted(pts_list, key=lambda p: (p[0], -p[1])):
            nx, ny = (xv - xs.min()) / x_span, (yv - ys.min()) / y_span
            chosen = offsets[0]
            for dx, dy in offsets:
                cx = nx + dx * 0.012
                cy = ny + dy * 0.012
                if all(abs(cx - px) > 0.14 or abs(cy - py) > 0.075 for px, py in placed):
                    chosen = (dx, dy)
                    placed.append((cx, cy))
                    break
            else:
                placed.append((nx + chosen[0] * 0.012, ny + chosen[1] * 0.012))
            ha = "left" if chosen[0] >= 0 else "right"
            va = "bottom" if chosen[1] >= 0 else "top"
            ax.annotate(
                txt, (xv, yv), xytext=chosen, textcoords="offset points",
                ha=ha, va=va, fontsize=5.8, color="#222222",
            )

    ann1, ann3, ann4 = [], [], []
    for _, r in sub.iterrows():
        ps = get_pp_spec(r["pp_tag"])
        sz = 82 if r["pp_tag"] == "raw" else (60 if ps.is_tuned else 38)
        ec = "black" if (r["pp_tag"] == "raw" or ps.is_tuned) else "#444444"
        lw = 1.0 if (r["pp_tag"] == "raw" or ps.is_tuned) else 0.5

        ax1.scatter(r["Exact_Abs_Delay_ms"], r["Exact_Event_F1_pct"], s=sz, color=ps.color, marker=ps.marker, edgecolor=ec, lw=lw, zorder=4)
        ax2.scatter(_plot_la(r["pp_lookahead_ms"]), r["Exact_Event_F1_pct"], s=sz, color=ps.color, marker=ps.marker, edgecolor=ec, lw=lw, zorder=4)
        ax3.scatter(r["delta_Accuracy_pct"], r["delta_Exact_Event_F1_pct"], s=sz, color=ps.color, marker=ps.marker, edgecolor=ec, lw=lw, zorder=4)
        ax4.scatter(r["delta_mAP_pct"], r["delta_Balanced_Acc_pct"], s=sz, color=ps.color, marker=ps.marker, edgecolor=ec, lw=lw, zorder=4)

        if r["pp_tag"] == "raw" or ps.is_tuned:
            ann1.append((float(r["Exact_Abs_Delay_ms"]), float(r["Exact_Event_F1_pct"]), ps.short_label))
            ann3.append((float(r["delta_Accuracy_pct"]), float(r["delta_Exact_Event_F1_pct"]), ps.short_label))
            ann4.append((float(r["delta_mAP_pct"]), float(r["delta_Balanced_Acc_pct"]), ps.short_label))

    _annotate_staggered(ax1, ann1)
    _annotate_staggered(ax3, ann3)
    _annotate_staggered(ax4, ann4)

    # Highlight Pareto frontier on Panel 1 (maximize Exact F1, minimize Exact Abs Delay)
    pts = sub[["Exact_Abs_Delay_ms", "Exact_Event_F1_pct"]].to_numpy()
    order = np.argsort(pts[:, 0])
    pareto_x, pareto_y, best_y = [], [], -1e9
    for idx in order:
        if pts[idx, 1] > best_y:
            best_y = pts[idx, 1]
            pareto_x.append(pts[idx, 0])
            pareto_y.append(pts[idx, 1])
    ax1.plot(pareto_x, pareto_y, linestyle="--", color="#222222", linewidth=1.0, alpha=0.75, label="Pareto Frontier", zorder=2)

    ax1.set_xlabel("Exact Mean Abs. Detection Delay $\\overline{|\\Delta t_e|}$ [ms] (lower is better)")
    ax1.set_ylabel("Exact-Step Event F1 [%] (higher is better)")
    ax1.set_title("(a) Event F1 vs. Detection Delay Trade-Off")
    ax1.legend(loc="lower right", frameon=True, fontsize=6.8)

    ax2.set_xticks([0, 100, 150, 200, 250, 300, 400, 500])
    ax2.set_xticklabels(["0\n(Causal)", "100", "150", "200", "250", "300", "400", "Full\nRec."])
    ax2.axvline(0.0, color="#238B45", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("Post-Processor Lookahead Latency [ms]")
    ax2.set_ylabel("Exact-Step Event F1 [%]")
    ax2.set_title("(b) Event F1 vs. Additional Lookahead Budget")

    ax3.axhline(0.0, color="#666666", linestyle="--", lw=0.75)
    ax3.axvline(0.0, color="#666666", linestyle="--", lw=0.75)
    ax3.set_xlabel("Δ Frame Accuracy vs. Raw [pp]")
    ax3.set_ylabel("Δ Exact-Step Event F1 vs. Raw [pp]")
    ax3.set_title("(c) Event F1 Gain vs. Frame Accuracy Cost")

    ax4.axhline(0.0, color="#666666", linestyle="--", lw=0.75)
    ax4.axvline(0.0, color="#666666", linestyle="--", lw=0.75)
    ax4.set_xlabel("Δ Threshold-Free mAP vs. Raw [pp]")
    ax4.set_ylabel("Δ Balanced Accuracy vs. Raw [pp]")
    ax4.set_title("(d) Class-Balance & Soft-Score Impact (Δ Bal. Acc vs. Δ mAP)")

    for ax in axes.ravel():
        ax.grid(True, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Legend below figure
    handles = [
        plt.Line2D([0], [0], marker=get_pp_spec(t).marker, color="w", markerfacecolor=get_pp_spec(t).color,
                   markeredgecolor="black" if (t == "raw" or get_pp_spec(t).is_tuned) else "#555555",
                   markersize=6.8 if (t == "raw" or get_pp_spec(t).is_tuned) else 5.5,
                   label=get_pp_spec(t).short_label)
        for t in ORDERED_PP_TAGS if t in set(sub["pp_tag"])
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=7, frameon=False, fontsize=6.6)
    fig.suptitle(f"Multi-Objective Post-Processing Trade-Offs — {spec.label}", y=0.975, fontsize=10.0, fontweight="bold")
    return fig


if IN_INTERACTIVE:
    for _rk in [DEEP_DIVE_MODEL_NONCAUSAL, DEEP_DIVE_MODEL_CAUSAL]:
        save_figure(plot_multi_objective_tradeoffs(BUNDLE["master_df"], _rk), f"figF_tradeoffs_{_rk}", subdir="comparisons")


#%% Cell 8: Fig G — Per-Transition Step Breakdown (0<->1 .. 3<->4) Raw vs. Post-Processors
def plot_transition_step_comparison(
    run_key: str,
    pp_tags: list[str],
    split: str = "test",
) -> plt.Figure:
    """Grouped bar chart of Exact-Step Event F1 across all 8 elementary transitions."""
    apply_publication_style()
    spec = RUN_SPECS[run_key]
    frames = [load_event_details(run_key, tag, split=split)["trans_df"] for tag in pp_tags]
    tdf = pd.concat(frames, ignore_index=True)

    fig, (ax_f1, ax_del) = plt.subplots(
        2, 1, figsize=(10.4, 5.6), sharex=True, gridspec_kw={"hspace": 0.20, "height_ratios": [1.25, 1.0]}
    )
    x = np.arange(len(TRANSITION_STEPS), dtype=np.float64)
    n_pp = len(pp_tags)
    bw = 0.80 / n_pp

    for i, tag in enumerate(pp_tags):
        ps = get_pp_spec(tag)
        sub = tdf[tdf["pp_tag"] == tag].set_index("step").reindex(TRANSITION_STEPS)
        off = x + (i - (n_pp - 1) / 2.0) * bw
        ax_f1.bar(
            off, sub["exact_f1_pct"].to_numpy(), width=bw * 0.90,
            color=ps.color, edgecolor="white", lw=0.35, label=ps.short_label, zorder=3,
        )
        ax_del.bar(
            off, sub["abs_delay_ms"].to_numpy(), width=bw * 0.90,
            color=ps.color, edgecolor="white", lw=0.35, zorder=3,
        )

    for sep in [1.5, 3.5, 5.5]:
        ax_f1.axvline(sep, color="#BBBBBB", linestyle="--", lw=0.75)
        ax_del.axvline(sep, color="#BBBBBB", linestyle="--", lw=0.75)

    ax_f1.set_ylabel("Exact-Step Event F1 [%]")
    ax_f1.set_ylim(0.0, 90.0)
    ax_f1.set_title(f"Per-Transition Exact-Step F1 & Delay — {spec.label}")
    ax_f1.legend(loc="upper right", ncol=min(5, n_pp), frameon=True, fontsize=6.8)

    ax_del.set_ylabel("Mean Abs. Delay [ms]")
    ax_del.set_xticks(x)
    ax_del.set_xticklabels([f"${s.replace('->', r'\to ')}$" for s in TRANSITION_STEPS], fontsize=8.2)
    ax_del.set_xlabel("Elementary Speaker-Count Transition Step")

    for ax in (ax_f1, ax_del):
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return fig


if IN_INTERACTIVE:
    save_figure(plot_transition_step_comparison(DEEP_DIVE_MODEL_CAUSAL, FOCAL_CAUSAL_PPS), f"figG_transitions_{DEEP_DIVE_MODEL_CAUSAL}", subdir="comparisons")


#%% Cell 9: Fig H — Delay Distribution Split Violins (Raw vs. Post-Processors)
def plot_delay_violins_across_postprocessors(
    run_key: str,
    pp_tags: list[str],
    delay_mode: str = "exact",
    split: str = "test",
) -> plt.Figure:
    """Split violins (Activation left vs Deactivation right) comparing Raw vs Post-Processors."""
    apply_publication_style()
    spec = RUN_SPECS[run_key]
    act_k = "exact_act_ms" if delay_mode == "exact" else "dir_act_ms"
    deact_k = "exact_deact_ms" if delay_mode == "exact" else "dir_deact_ms"

    act_data, deact_data = [], []
    for tag in pp_tags:
        ev = load_event_details(run_key, tag, split=split)
        act_data.append(ev["delays"][act_k])
        deact_data.append(ev["delays"][deact_k])

    fig, ax = plt.subplots(figsize=(max(7.2, 1.05 * len(pp_tags)), 3.6))
    x = np.arange(len(pp_tags), dtype=np.float64)
    ylim = (-60.0, 1180.0) if spec.regime == "causal" else (-1060.0, 1280.0)
    _draw_split_delay_violins(
        ax, x, act_data, deact_data,
        xlabels=[get_pp_spec(t).short_label for t in pp_tags],
        ylim_ms=ylim,
        title=f"Signed {delay_mode.capitalize()}-Step Detection Delay Across Post-Processors — {spec.label}",
        ylabel="Signed Detection Delay $\\Delta t_e$ [ms]",
        rotation=22.0,
    )
    return fig


if IN_INTERACTIVE:
    save_figure(plot_delay_violins_across_postprocessors(DEEP_DIVE_MODEL_CAUSAL, FOCAL_CAUSAL_PPS), f"figH_delay_violins_{DEEP_DIVE_MODEL_CAUSAL}", subdir="comparisons")


#%% Cell 10: Fig I — Confusion Matrix Delta Grid (Post-Processed - Raw) Across Strategies
def plot_cm_delta_across_postprocessors(
    cms: dict[str, dict[str, dict[str, np.ndarray]]],
    run_key: str,
    pp_tags: list[str],
    split: str = "test",
) -> plt.Figure:
    """Shows Raw confusion matrix (col 0) followed by Δ Row-Recall [pp] for each post-processor."""
    apply_publication_style()
    spec = RUN_SPECS[run_key]
    tags_ordered = ["raw"] + [t for t in pp_tags if t != "raw"]
    n = len(tags_ordered)

    fig, axes = plt.subplots(1, n, figsize=(max(7.6, 1.55 * n), 2.55), sharey=True, gridspec_kw={"wspace": 0.08})
    if n == 1:
        axes = [axes]

    raw_cm = cms[split][run_key]["raw"].astype(np.float64)
    raw_row_pct = 100.0 * _safe_div(raw_cm, raw_cm.sum(axis=1, keepdims=True))
    raw_d = compute_cm_derived_metrics(cms[split][run_key]["raw"])

    last_diff_im = None
    for idx, (ax, tag) in enumerate(zip(axes, tags_ordered)):
        cm = cms[split][run_key][tag]
        d = compute_cm_derived_metrics(cm)
        row_pct = 100.0 * _safe_div(cm.astype(np.float64), cm.astype(np.float64).sum(axis=1, keepdims=True))

        if idx == 0:
            mat = row_pct
            ax.imshow(mat, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
            ax.set_title(f"Raw\nAcc {d['accuracy_pct']:.1f}% | Bal {d['balanced_acc_pct']:.1f}%", fontsize=6.1, pad=4)
        else:
            mat = row_pct - raw_row_pct
            last_diff_im = ax.imshow(mat, interpolation="nearest", cmap="RdBu_r", vmin=-12.0, vmax=12.0)
            d_acc = d["accuracy_pct"] - raw_d["accuracy_pct"]
            d_bal = d["balanced_acc_pct"] - raw_d["balanced_acc_pct"]
            ax.set_title(
                f"{get_pp_spec(tag).short_label}\nΔAcc {d_acc:+.1f} | ΔBal {d_bal:+.1f}",
                fontsize=6.0, pad=4,
            )

        ax.set_xticks(range(5))
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_xlabel("Pred $K$")
        ax.set_yticks(range(5))
        if idx == 0:
            ax.set_yticklabels([f"{k} ({p:.1f}%)" for k, p in zip(CLASS_LABELS, raw_d["true_dist_pct"])])
            ax.set_ylabel("True $K$")
        else:
            ax.tick_params(axis="y", length=2)

        for r_i in range(5):
            for c_i in range(5):
                val = mat[r_i, c_i]
                if idx == 0:
                    txt, tc = f"{val:.1f}", ("white" if val > 55.0 else "black")
                else:
                    txt, tc = f"{val:+.1f}", ("white" if abs(val) > 6.5 else "black")
                ax.text(c_i, r_i, txt, ha="center", va="center", color=tc,
                        fontsize=5.3, fontweight="bold" if r_i == c_i else "normal")

    if last_diff_im is not None:
        cbar = fig.colorbar(last_diff_im, ax=axes[1:], fraction=0.015, pad=0.02)
        cbar.set_label("Δ Row Recall vs. Raw [pp]", fontsize=7.0)
    fig.suptitle(f"Confusion Matrix Impact of Post-Processing — {spec.label}", y=1.08, fontsize=9.2, fontweight="bold")
    return fig


if IN_INTERACTIVE:
    save_figure(plot_cm_delta_across_postprocessors(BUNDLE["cms"], DEEP_DIVE_MODEL_CAUSAL, FOCAL_CAUSAL_PPS[:6]), f"figI_cm_delta_{DEEP_DIVE_MODEL_CAUSAL}", subdir="comparisons")


#%% Cell 11: Fig J & Fig K — Timeline Microscope (Raw vs. PPs) & Val-to-Test Generalization
def plot_timeline_microscope(
    run_key: str,
    pp_tags: list[str],
    pp_configs: dict[str, dict[str, Any]],
    recording_id: str = TIMELINE_CONFIG["recording_id"],
    window_s: tuple[float, float] = TIMELINE_CONFIG["window_s"],
    single_ch_mic: int = TIMELINE_CONFIG["single_ch_mic"],
    split: str = "test",
) -> plt.Figure:
    """Stacks Ground Truth vs Raw & multiple post-processors on the exact same recording slice."""
    apply_publication_style()
    spec = RUN_SPECS[run_key]
    t0_s, t1_s = window_s
    n = len(pp_tags)

    fig, axes = plt.subplots(n, 1, figsize=(10.2, max(4.2, 1.15 * n)), sharex=True, gridspec_kw={"hspace": 0.16})
    if n == 1:
        axes = [axes]

    for idx, (ax, tag) in enumerate(zip(axes, pp_tags)):
        ps = get_pp_spec(tag)
        rec = replay_postprocessor_on_recording(
            run_key, tag, pp_configs, recording_id=recording_id, split=split, single_ch_mic=single_ch_mic
        )
        t_axis = np.arange(len(rec["targets"]), dtype=np.float64) * rec["frame_shift_s"]
        mask = (t_axis >= t0_s) & (t_axis <= t1_s)
        t_w = t_axis[mask] - t0_s
        gt_w, pr_w = rec["targets"][mask], rec["preds"][mask]
        _draw_timeline_strip(ax, t_w, gt_w, pr_w, color=ps.color, badge_prefix=ps.label)
        if idx < n - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(f"Elapsed Time from $t = {t0_s:.0f}\\,\\mathrm{{s}}$ [s] (AMI {recording_id})")

    axes[n // 2].set_ylabel("Speakers")
    fig.suptitle(
        f"Before vs. After Post-Processing Timeline Microscope — {spec.label} ({recording_id}, [{t0_s:.0f}, {t1_s:.0f}] s)",
        y=0.985, fontsize=9.6, fontweight="bold",
    )
    return fig


def plot_validation_tuning_curves(
    tuning_df: pd.DataFrame,
) -> plt.Figure:
    """IEEE 7.16-in 2x3 figure showing validation Exact Event F1 tuning curves & maxima (★)."""
    apply_publication_style()
    fig, axes = plt.subplots(
        2, 3, figsize=(7.16, 4.05), gridspec_kw={"hspace": 0.48, "wspace": 0.27}
    )
    ax_ema, ax_cbox, ax_hyst, ax_hmm, ax_ncbox, ax_vit = axes.ravel()

    panel_specs = [
        (
            ax_ema,
            "tuned_causal_ema",
            "tau_ms",
            ALL_RUNS,
            "(a) Causal EMA ($\\tau_{\\alpha,\\mathrm{pp}}$)",
            "$\\tau_{\\alpha,\\mathrm{pp}}$ [ms]",
            (33.5, 67.5),
            "log",
            [50, 100, 150, 250, 400],
            ["50", "100", "150", "250", "400"],
        ),
        (
            ax_cbox,
            "tuned_causal_rect",
            "window_ms",
            ALL_RUNS,
            "(b) Causal Boxcar ($T_W$)",
            "Trailing Window $T_W$ [ms]",
            (35.0, 67.5),
            "linear",
            [100, 200, 300, 400, 500],
            ["100", "200", "300", "400", "500"],
        ),
        (
            ax_hyst,
            "tuned_causal_hysteresis",
            "min_dwell_ms",
            ALL_RUNS,
            "(c) Causal Hysteresis ($\\tau_{\\mathrm{dwell}}$)",
            "Min. Dwell $\\tau_{\\mathrm{dwell}}$ [ms]",
            (37.5, 67.5),
            "linear",
            [50, 100, 150, 200],
            ["50", "100", "150", "200"],
        ),
        (
            ax_hmm,
            "tuned_causal_hmm",
            "stay_prob",
            ALL_RUNS,
            "(d) Causal HMM ($p_{\\mathrm{stay}}$)",
            "Self-Transition $p_{\\mathrm{stay}}$",
            (41.0, 67.5),
            "persistence_log",
            [0.98, 0.99, 0.995, 0.998],
            ["0.98", "0.99", "0.995", "0.998"],
        ),
        (
            ax_ncbox,
            "tuned_boxcar_centered",
            "window_ms",
            NONCAUSAL_RUNS,
            "(e) Centered Boxcar ($T_W$, NC)",
            "Centered Window $T_W$ [ms]",
            (53.2, 66.6),
            "linear",
            [110, 210, 310, 510, 710],
            ["110", "210", "310", "510", "710"],
        ),
        (
            ax_vit,
            "tuned_sticky_viterbi",
            "transition_penalty",
            NONCAUSAL_RUNS,
            "(f) Sticky Viterbi ($\\lambda_{\\mathrm{tr}}$, NC)",
            "Transition Penalty $\\lambda_{\\mathrm{tr}}$",
            (54.4, 66.6),
            "linear",
            [3, 5, 6, 8, 10, 12],
            ["3", "5", "6", "8", "10", "12"],
        ),
    ]

    def _map_x(vals: np.ndarray, mode: str) -> np.ndarray:
        if mode == "persistence_log":
            return np.log10(1.0 / np.maximum(1.0 - vals, 1e-6))
        return vals

    for p_idx, (
        ax,
        fam_tag,
        x_col,
        rkeys,
        title,
        xlabel,
        ylim,
        x_mode,
        xticks,
        xtick_lbls,
    ) in enumerate(panel_specs):
        fsub = tuning_df[tuning_df["pp_tag"] == fam_tag]
        for rk in rkeys:
            rsub = fsub[fsub["run_key"] == rk]
            if rsub.empty:
                continue
            ms = RUN_SPECS[rk]
            is_c = ms.regime == "causal"
            # Profile curve: max over secondary grid dimensions at each primary x value
            prof = (
                rsub.groupby(x_col, as_index=False)["val_Exact_Event_F1_pct"]
                .max()
                .sort_values(x_col)
            )
            xv_raw = prof[x_col].to_numpy(dtype=np.float64)
            xv = _map_x(xv_raw, x_mode)
            yv = prof["val_Exact_Event_F1_pct"].to_numpy(dtype=np.float64)

            ax.plot(
                xv,
                yv,
                linestyle="--" if is_c else "-",
                color=ms.color,
                linewidth=1.0,
                alpha=0.88,
                zorder=3,
            )
            ax.scatter(
                xv,
                yv,
                s=13,
                facecolor="white" if is_c else ms.color,
                edgecolor=ms.color,
                marker=ms.marker,
                linewidth=0.65,
                zorder=4,
            )

            # Highlight selected validation maximum with a black-edged star
            sel_rows = rsub[rsub["selected"] == True]  # noqa: E712
            sel = (
                sel_rows.iloc[0]
                if not sel_rows.empty
                else rsub.sort_values("val_Exact_Event_F1_pct", ascending=False).iloc[0]
            )
            sx = float(_map_x(np.array([float(sel[x_col])]), x_mode)[0])
            sy = float(sel["val_Exact_Event_F1_pct"])
            ax.scatter(
                [sx],
                [sy],
                s=52,
                facecolor=ms.color,
                edgecolor="black",
                marker="*",
                linewidth=0.55,
                zorder=6,
            )

        if x_mode == "log":
            ax.set_xscale("log")
        mapped_ticks = _map_x(np.asarray(xticks, dtype=np.float64), x_mode)
        ax.set_xticks(mapped_ticks)
        ax.set_xticklabels(xtick_lbls, fontsize=5.9 if fam_tag == "tuned_boxcar_centered" else 6.3)
        ax.minorticks_off()
        x_pad = 0.06 * (float(mapped_ticks[-1]) - float(mapped_ticks[0]))
        if x_mode != "log":
            ax.set_xlim(float(mapped_ticks[0]) - x_pad, float(mapped_ticks[-1]) + x_pad)
        else:
            ax.set_xlim(float(xticks[0]) * 0.88, float(xticks[-1]) * 1.12)

        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=7.8, pad=4)
        ax.set_xlabel(xlabel, fontsize=7.2)
        if p_idx % 3 == 0:
            ax.set_ylabel("Val. Exact Event F1 [%]", fontsize=7.3)
        ax.grid(True, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    arch_handles = [
        plt.Line2D(
            [0],
            [0],
            color=RUN_SPECS[rk].color,
            marker=RUN_SPECS[rk].marker,
            markerfacecolor=RUN_SPECS[rk].color,
            markeredgecolor=RUN_SPECS[rk].color,
            markersize=4.5,
            linewidth=1.1,
            label=RUN_SPECS[rk].short_label,
        )
        for rk in NONCAUSAL_RUNS
    ]
    style_handles = [
        plt.Line2D([0], [0], color="#333333", linestyle="-", linewidth=1.1, label="Non-Causal"),
        plt.Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#333333",
            markersize=4.2,
            linewidth=1.0,
            label="Strictly Causal",
        ),
        plt.Line2D(
            [0],
            [0],
            color="w",
            marker="*",
            markerfacecolor="#FFD700",
            markeredgecolor="black",
            markersize=8.0,
            label="Selected Val. Max ($\\hat{\\theta}$)",
        ),
    ]
    fig.legend(
        handles=arch_handles + style_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=8,
        frameon=False,
        fontsize=6.3,
        handlelength=1.4,
        columnspacing=0.95,
    )
    return fig


def plot_val_to_test_generalization(
    val_vs_test_df: pd.DataFrame,
    optima_df: pd.DataFrame,
) -> plt.Figure:
    """Plots (a) Val vs Test Exact Event F1 across all 70 tuned pairs and (b) Val grid span."""
    apply_publication_style()
    fig, (ax_vt, ax_sp) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"wspace": 0.28})

    # Panel (a): Val vs Test Exact Event F1 across Raw + 70 val-tuned (run, strategy) pairs
    for reg, is_c_pp, col, mk, lbl in [
        ("noncausal", True, "#08519C", "o", "NC Model + Causal PP"),
        ("noncausal", False, "#005A32", "^", "NC Model + Non-Causal PP"),
        ("causal", True, "#D94801", "s", "Causal Model + Causal PP"),
    ]:
        tsub = val_vs_test_df[
            (val_vs_test_df["regime"] == reg)
            & (val_vs_test_df["pp_tag"] != "raw")
            & (val_vs_test_df["pp_group"].eq("Causal") == is_c_pp)
        ]
        ax_vt.scatter(
            tsub["Exact_Event_F1_pct_val"],
            tsub["Exact_Event_F1_pct_test"],
            s=36,
            color=col,
            marker=mk,
            edgecolor="black",
            lw=0.45,
            alpha=0.85,
            label=lbl,
            zorder=3,
        )

    raw_vt = val_vs_test_df[val_vs_test_df["pp_tag"] == "raw"]
    ax_vt.scatter(
        raw_vt["Exact_Event_F1_pct_val"],
        raw_vt["Exact_Event_F1_pct_test"],
        s=58,
        color="#222222",
        marker="X",
        edgecolor="white",
        lw=0.5,
        label="Raw (all 10 runs)",
        zorder=5,
    )
    lo = min(val_vs_test_df["Exact_Event_F1_pct_val"].min(), val_vs_test_df["Exact_Event_F1_pct_test"].min()) - 2.0
    hi = max(val_vs_test_df["Exact_Event_F1_pct_val"].max(), val_vs_test_df["Exact_Event_F1_pct_test"].max()) + 2.0
    ax_vt.plot([lo, hi], [lo, hi], color="#444444", linestyle="--", lw=0.9, label="y = x", zorder=1)
    ax_vt.set_xlim(lo, hi)
    ax_vt.set_ylim(lo, hi)
    ax_vt.set_xlabel("Validation Exact-Step Event F1 [%]")
    ax_vt.set_ylabel("Test Exact-Step Event F1 [%]")
    ax_vt.set_title("(a) Val.-to-Test Generalization ($r = 0.996$, Tuned $r = 0.991$)")
    ax_vt.legend(loc="upper left", fontsize=6.5, frameon=True)
    ax_vt.grid(True, zorder=0)
    ax_vt.spines["top"].set_visible(False)
    ax_vt.spines["right"].set_visible(False)

    # Panel (b): Mean Validation Grid Sensitivity Span (max - min across grid) by strategy
    pp_order = [t for t in ORDERED_PP_TAGS if t != "raw"]
    x = np.arange(len(pp_order), dtype=np.float64)
    bw = 0.36
    if not optima_df.empty:
        for r_idx, (reg, col, lbl) in enumerate([
            ("noncausal", "#2B83BA", "Non-Causal Runs (mean)"),
            ("causal", "#E66100", "Strictly Causal Runs (mean)"),
        ]):
            rsub = optima_df[optima_df["regime"] == reg]
            vals = [
                float(rsub[rsub["pp_tag"] == t]["val_span_pp"].mean())
                if not rsub[rsub["pp_tag"] == t].empty
                else np.nan
                for t in pp_order
            ]
            ax_sp.bar(
                x + (r_idx - 0.5) * bw,
                vals,
                width=bw * 0.90,
                color=col,
                edgecolor="white",
                label=lbl,
                zorder=3,
            )
    ax_sp.set_xticks(x)
    ax_sp.set_xticklabels([get_pp_spec(t).short_label for t in pp_order], rotation=32, ha="right", fontsize=7.0)
    ax_sp.set_ylabel("Validation Grid Span (Max − Min Ex. F1) [pp]")
    ax_sp.set_title("(b) Hyperparameter Sensitivity Across Search Grids")
    ax_sp.legend(loc="upper right", fontsize=6.6, frameon=True)
    ax_sp.grid(axis="y", zorder=0)
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)
    return fig


if IN_INTERACTIVE:
    save_figure(plot_timeline_microscope(DEEP_DIVE_MODEL_CAUSAL, TIMELINE_CONFIG["microscope_pps_c"], BUNDLE["pp_configs"]), f"figJ_timeline_microscope_{DEEP_DIVE_MODEL_CAUSAL}", subdir="comparisons")
    save_figure(plot_validation_tuning_curves(BUNDLE["tuning_df"]), "figK_val_tuning_curves", subdir="comparisons")
    save_figure(plot_val_to_test_generalization(COMP_TABLES["val_vs_test"], COMP_TABLES["val_tuning_optima"]), "figL_val_to_test_generalization", subdir="comparisons")


#%% Cell 12: Journal 3 Section 7.C Publication Tables & IEEE Figures (7.16 in Textwidth)
PAPER_PP_TABLE_TAGS: list[tuple[str, str, str]] = [
    ("raw", "Raw ($\\argmax_k \\widehat{p}_{k,t}$, No Post-Processing)", "0"),
    ("tuned_causal_ema", "Causal \\gls{EMA} ($\\tau_{\\alpha,\\mathrm{pp}} \\in [100,250]\\,\\mathrm{ms}$)", "0"),
    ("tuned_causal_rect", "Causal Boxcar ($T_W \\in [200,500]\\,\\mathrm{ms}$)", "0"),
    ("tuned_causal_hysteresis", "Causal Hysteresis ($\\tau_{\\mathrm{dwell}} \\in [100,150]\\,\\mathrm{ms}$)", "0"),
    ("tuned_causal_hmm", "Causal \\gls{HMM} ($p_{\\mathrm{stay}} \\in [0.98,0.998], T_{\\mathrm{pp}}=1.3$)", "0"),
    ("tuned_cascade_ema_hmm", "Causal Cascade (\\gls{EMA}\\,$\\to$\\,\\gls{HMM})", "0"),
    ("tuned_boxcar_centered", "Centered Boxcar ($T_W \\in [210,510]\\,\\mathrm{ms}$)", "100--250"),
    ("tuned_fixed_lag_viterbi", "Fixed-Lag Viterbi ($\\tau_{\\mathrm{lag}} \\in [200,300]\\,\\mathrm{ms}$)", "200--300"),
    ("tuned_sticky_viterbi", "Sticky Viterbi ($\\lambda_{\\mathrm{tr}} \\in [3,6], q=1$)", "Full Rec."),
    ("tuned_cascade_boxcar_viterbi", "Centered Boxcar\\,$\\to$\\,Sticky Viterbi ($210\\,\\mathrm{ms}, \\lambda_{\\mathrm{tr}}=4$)", "Full Rec."),
]


def _compact_tex_pp_cell(tag: str, cfg: dict[str, Any] | None) -> str:
    """Formats a compact LaTeX label with exact validation-selected hyperparameters."""
    if tag == "raw" or not cfg:
        return "Raw"
    if tag == "tuned_causal_hmm":
        stay = cfg.get("stay_prob", 0.998)
        pri = cfg.get("prior_exponent", 0.0)
        return f"\\texttt{{C-HMM}} (${stay:g}, \\gamma_{{\\pi}}\\!={pri:g}$)"
    if tag == "tuned_sticky_viterbi":
        pen = int(round(float(cfg.get("transition_penalty", 6.0))))
        q_val = 1 if cfg.get("proportional_step_cost", True) else 0
        return f"\\texttt{{Stick-Vit}} ($\\lambda_{{\\mathrm{{tr}}}}\\!={pen}, q\\!={q_val}$)"
    if tag == "tuned_causal_hysteresis":
        dw = int(round(float(cfg.get("min_dwell_ms", 150.0))))
        mg = float(cfg.get("min_prob_margin", 0.0))
        return f"\\texttt{{C-Hyst}} (${dw}\\,\\mathrm{{ms}}, \\delta_p\\!={mg:g}$)"
    return f"\\texttt{{{get_pp_spec(tag).short_label}}}"


def export_section7c_paper_tables(
    master_df: pd.DataFrame,
    pp_configs: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Exports the two IEEE LaTeX tables specifically structured for `journal3.tex` Section 7.C."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tdf = master_df[master_df["split"] == "test"].copy()

    nc_mean = tdf[tdf["regime"] == "noncausal"].groupby("pp_tag").mean(numeric_only=True)
    c_mean = tdf[tdf["regime"] == "causal"].groupby("pp_tag").mean(numeric_only=True)

    # Table A: Mean Strategy Comparison Across Non-Causal (5 systems) & Strictly Causal (5 systems)
    lines_a = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccccc}",
        r"\toprule",
        r"& \textbf{Added} & \multicolumn{6}{c}{\textbf{Non-Causal Baselines (Mean over 5 Systems)}} & "
        r"\multicolumn{6}{c}{\textbf{Strictly Causal Baselines (Mean over 5 Systems)}} \\",
        r"\cmidrule(lr){3-8} \cmidrule(l){9-14}",
        r"\textbf{Post-Processing Strategy (Val.\ Range)} & \textbf{Look-Ahead} & "
        r"\textbf{Ex.\,F1} & \textbf{Dir.\,F1} & \textbf{FP/GT} & \textbf{$\overline{|\Delta t_e|}$} & "
        r"\textbf{$\Delta$Acc} & \textbf{$\Delta$Bal.} & "
        r"\textbf{Ex.\,F1} & \textbf{Dir.\,F1} & \textbf{FP/GT} & \textbf{$\overline{|\Delta t_e|}$} & "
        r"\textbf{$\Delta$Acc} & \textbf{$\Delta$Bal.} \\",
        r" & \textbf{[ms]} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[$\times$]} & \textbf{[ms]} & "
        r"\textbf{[pp]} & \textbf{[pp]} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[$\times$]} & "
        r"\textbf{[ms]} & \textbf{[pp]} & \textbf{[pp]} \\",
        r"\midrule",
    ]
    for idx, (tag, tex_lbl, la_txt) in enumerate(PAPER_PP_TABLE_TAGS):
        if idx in {1, 6}:
            lines_a.append(r"\midrule")
        r_nc = nc_mean.loc[tag]
        nc_part = (
            f"{r_nc['Exact_Event_F1_pct']:.1f} & {r_nc['Dir_Event_F1_pct']:.1f} & "
            f"{r_nc['exact_fp_to_gt_ratio']:.2f} & {r_nc['Exact_Abs_Delay_ms']:.0f} & "
            f"{r_nc['delta_Accuracy_pct']:+.2f} & {r_nc['delta_Balanced_Acc_pct']:+.2f}"
        )
        if tag in c_mean.index:
            r_c = c_mean.loc[tag]
            c_part = (
                f"{r_c['Exact_Event_F1_pct']:.1f} & {r_c['Dir_Event_F1_pct']:.1f} & "
                f"{r_c['exact_fp_to_gt_ratio']:.2f} & {r_c['Exact_Abs_Delay_ms']:.0f} & "
                f"{r_c['delta_Accuracy_pct']:+.2f} & {r_c['delta_Balanced_Acc_pct']:+.2f}"
            )
        else:
            c_part = "-- & -- & -- & -- & -- & --"
        lines_a.append(f"{tex_lbl} & {la_txt} & {nc_part} & {c_part} \\\\")
    lines_a.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table_j3_sec7c_strategy_comparison.tex").write_text(
        "\n".join(lines_a) + "\n", encoding="utf-8"
    )

    # Table B: All 10 Systems Before vs After Selected Post-Processors + Exact Transition F1s
    lines_b = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccccccc}",
        r"\toprule",
        r"\textbf{System} & \textbf{Strategy (Val.\ Optimum)} & \textbf{mAP} & \textbf{Acc} & \textbf{Bal.\,Acc} & "
        r"\textbf{Dir.\,F1} & \textbf{Exact Event} & \textbf{Ex.\,FP/GT} & \textbf{Ex.\,$\overline{|\Delta t_e|}$} & "
        r"\textbf{$0\!\leftrightarrow\!1$ / $1\!\leftrightarrow\!2$} & "
        r"\textbf{$2\!\leftrightarrow\!3$ / $3\!\leftrightarrow\!4$} \\",
        r" & & \textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & \textbf{[\%]} & "
        r"\textbf{P / R / F1 ($\Delta$) [\%]} & \textbf{[$\times$]} & \textbf{[ms]} & "
        r"\textbf{Ex.\,F1 [\%]} & \textbf{Ex.\,F1 [\%]} \\",
        r"\midrule",
    ]
    for block_idx, (rkeys, pp_pair) in enumerate([
        (NONCAUSAL_RUNS, ["raw", "tuned_causal_hmm", "tuned_sticky_viterbi"]),
        (CAUSAL_RUNS, ["raw", "tuned_causal_hysteresis", "tuned_causal_hmm"]),
    ]):
        if block_idx == 1:
            lines_b.append(r"\midrule")
        for rk in rkeys:
            spec = RUN_SPECS[rk]
            reg_pfx = "NC: " if spec.regime == "noncausal" else "C: "
            for p_i, tag in enumerate(pp_pair):
                row = tdf[(tdf["run_key"] == rk) & (tdf["pp_tag"] == tag)].iloc[0]
                ev = load_event_details(rk, tag, split="test")
                sub_t = ev["trans_df"].set_index("step")
                f01 = 0.5 * (sub_t.loc["0->1", "exact_f1_pct"] + sub_t.loc["1->0", "exact_f1_pct"])
                f12 = 0.5 * (sub_t.loc["1->2", "exact_f1_pct"] + sub_t.loc["2->1", "exact_f1_pct"])
                f23 = 0.5 * (sub_t.loc["2->3", "exact_f1_pct"] + sub_t.loc["3->2", "exact_f1_pct"])
                f34 = 0.5 * (sub_t.loc["3->4", "exact_f1_pct"] + sub_t.loc["4->3", "exact_f1_pct"])
                sys_cell = (reg_pfx + spec.table_label.replace("Early Fusion", "Early")) if p_i == 0 else ""
                cfg = pp_configs.get(rk, {}).get(tag) if pp_configs else None
                pp_cell = _compact_tex_pp_cell(tag, cfg)
                d_str = "" if tag == "raw" else f" ({row['delta_Exact_Event_F1_pct']:+.1f})"
                lines_b.append(
                    f"{sys_cell} & {pp_cell} & {row['mAP_pct']:.1f} & {row['Accuracy_pct']:.1f} & "
                    f"{row['Balanced_Acc_pct']:.1f} & {row['Dir_Event_F1_pct']:.1f} & "
                    f"{row['Exact_Event_P_pct']:.1f} / {row['Exact_Event_R_pct']:.1f} / {row['Exact_Event_F1_pct']:.1f}{d_str} & "
                    f"{row['exact_fp_to_gt_ratio']:.2f} & {row['Exact_Abs_Delay_ms']:.0f} & "
                    f"{f01:.1f} / {f12:.1f} & {f23:.1f} / {f34:.1f} \\\\"
                )
    lines_b.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table_j3_sec7c_system_benchmarks.tex").write_text(
        "\n".join(lines_b) + "\n", encoding="utf-8"
    )


def plot_paper_fig1_heatmap_and_pr(master_df: pd.DataFrame) -> plt.Figure:
    """IEEE 7.16-in Figure 1 for Sec 7.C: (a) 10x10 Tuned Matrix (Ex.F1 & FP/GT) + (b,c) PR Shifts."""
    apply_publication_style()
    fig = plt.figure(figsize=(7.16, 4.85))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.16, 1.0], hspace=0.46)
    top_gs = outer[0].subgridspec(1, 2, wspace=0.12)
    bot_gs = outer[1].subgridspec(1, 2, wspace=0.26)

    ax_hm1 = fig.add_subplot(top_gs[0])
    ax_hm2 = fig.add_subplot(top_gs[1], sharey=ax_hm1)
    ax_pr_nc = fig.add_subplot(bot_gs[0])
    ax_pr_c = fig.add_subplot(bot_gs[1])

    tdf = master_df[master_df["split"] == "test"]
    cols_hm = [
        "raw",
        "tuned_causal_ema",
        "tuned_causal_rect",
        "tuned_causal_hysteresis",
        "tuned_causal_hmm",
        "tuned_cascade_ema_hmm",
        "tuned_boxcar_centered",
        "tuned_fixed_lag_viterbi",
        "tuned_sticky_viterbi",
        "tuned_cascade_boxcar_viterbi",
    ]
    rows_hm = ALL_RUNS

    for idx_h, (ax, col, title, cmap_name, vmin, vmax, fmt, lower_better) in enumerate([
        (ax_hm1, "Exact_Event_F1_pct", "(a) Exact-Step Event F1 [%]", "YlGnBu", 15.0, 64.0, ".1f", False),
        (ax_hm2, "exact_fp_to_gt_ratio", "(b) Exact Chattering Ratio FP/GT [$\\times$]", "YlOrRd", 0.0, 2.8, ".2f", True),
    ]):
        piv = tdf.pivot(index="run_key", columns="pp_tag", values=col).reindex(index=rows_hm, columns=cols_hm)
        mat = piv.to_numpy(dtype=np.float64)
        cmap = matplotlib.colormaps[cmap_name].copy()
        cmap.set_bad(color="#EEEEEE")
        im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=8.1, pad=4)
        ax.set_yticks(range(len(rows_hm)))
        if idx_h == 0:
            ax.set_yticklabels(
                [f"{'NC' if RUN_SPECS[r].regime == 'noncausal' else 'C'}: {RUN_SPECS[r].short_label}" for r in rows_hm],
                fontsize=6.2,
            )
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xticks(range(len(cols_hm)))
        ax.set_xticklabels([get_pp_spec(c).short_label for c in cols_hm], rotation=35, ha="right", fontsize=5.8)
        ax.axhline(4.5, color="black", lw=1.2)
        ax.axvline(0.5, color="black", ls="--", lw=0.75)
        ax.axvline(5.5, color="black", ls="--", lw=0.75)

        for r_i in range(mat.shape[0]):
            v_row = mat[r_i, ~np.isnan(mat[r_i])]
            best_v = float(np.min(v_row) if lower_better else np.max(v_row))
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                if np.isnan(val):
                    continue
                nv = np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0)
                tc = "white" if nv > 0.58 else "black"
                ax.text(
                    c_i, r_i, f"{val:{fmt}}", ha="center", va="center",
                    color=tc, fontsize=5.1, fontweight="bold" if np.isclose(val, best_v, atol=1e-4) else "normal",
                )
        cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
        cb.ax.tick_params(labelsize=5.8)

    # Bottom Panels: PR Shift for Non-Causal (left) & Strictly Causal (right)
    for ax_pr, reg, r_models, p_tags, p_title in [
        (
            ax_pr_nc,
            "noncausal",
            ["nc_logmel", "nc_early_fur4", "nc_early_all28", "nc_film_all28"],
            ["raw", "tuned_causal_ema", "tuned_causal_hysteresis", "tuned_causal_hmm", "tuned_fixed_lag_viterbi", "tuned_sticky_viterbi"],
            "(c) Non-Causal Precision–Recall Shift",
        ),
        (
            ax_pr_c,
            "causal",
            ["c_logmel", "c_early_fur4", "c_early_all28", "c_film_all28"],
            ["raw", "tuned_causal_ema", "tuned_causal_rect", "tuned_causal_hysteresis", "tuned_causal_hmm", "tuned_cascade_ema_hmm"],
            "(d) Strictly Causal Precision–Recall Shift",
        ),
    ]:
        r_grid = np.linspace(20.0, 86.0, 180)
        for f1_lvl in [20, 30, 40, 50, 60, 70]:
            denom = 2.0 * r_grid - f1_lvl
            valid = denom > 0
            p_curve = (f1_lvl * r_grid[valid]) / denom[valid]
            msk = (p_curve >= 4.0) & (p_curve <= 82.0)
            if np.any(msk):
                ax_pr.plot(r_grid[valid][msk], p_curve[mask := msk], color="#CCCCCC", ls="--", lw=0.6, zorder=0)
                ax_pr.text(
                    r_grid[valid][mask][-1], p_curve[mask][-1] + 0.4, f"F1={f1_lvl}",
                    fontsize=5.2, color="#777777", ha="right", va="bottom", clip_on=True,
                )

        sub_p = tdf[(tdf["run_key"].isin(r_models)) & (tdf["pp_tag"].isin(p_tags))]
        for rk in r_models:
            ms = RUN_SPECS[rk]
            msub = sub_p[sub_p["run_key"] == rk]
            raw_r = msub[msub["pp_tag"] == "raw"].iloc[0]
            ax_pr.scatter(
                raw_r["Exact_Event_R_pct"], raw_r["Exact_Event_P_pct"],
                s=46, color=ms.color, marker="X", edgecolor="black", lw=0.7, zorder=6,
            )
            for _, row in msub[msub["pp_tag"] != "raw"].iterrows():
                ps = get_pp_spec(row["pp_tag"])
                ax_pr.plot(
                    [raw_r["Exact_Event_R_pct"], row["Exact_Event_R_pct"]],
                    [raw_r["Exact_Event_P_pct"], row["Exact_Event_P_pct"]],
                    color=ms.color, alpha=0.28, lw=0.75, zorder=2,
                )
                ax_pr.scatter(
                    row["Exact_Event_R_pct"], row["Exact_Event_P_pct"],
                    s=28, facecolor=ms.color, edgecolor="black", marker=ps.marker, lw=0.45, zorder=4,
                )

        ax_pr.set_xlim(28.0, 88.0)
        ax_pr.set_ylim(4.0, 84.0)
        ax_pr.set_xlabel("Exact-Step Event Recall [%]")
        if reg == "noncausal":
            ax_pr.set_ylabel("Exact-Step Event Precision [%]")
        ax_pr.set_title(p_title, fontsize=8.1)
        ax_pr.grid(True, zorder=0)
        ax_pr.spines["top"].set_visible(False)
        ax_pr.spines["right"].set_visible(False)

    m_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=RUN_SPECS[rk].color,
                   markeredgecolor="black", markersize=5.5, label=RUN_SPECS[rk].short_label)
        for rk in ["nc_logmel", "nc_early_fur4", "nc_early_all28", "nc_film_all28"]
    ]
    p_handles = [
        plt.Line2D([0], [0], marker=get_pp_spec(t).marker, color="w", markerfacecolor="#666666",
                   markeredgecolor="black", markersize=5.2, label=get_pp_spec(t).short_label)
        for t in ["raw", "tuned_causal_ema", "tuned_causal_rect", "tuned_causal_hysteresis",
                  "tuned_causal_hmm", "tuned_cascade_ema_hmm", "tuned_fixed_lag_viterbi", "tuned_sticky_viterbi"]
    ]
    ax_pr_nc.legend(handles=m_handles, loc="lower left", fontsize=5.6, frameon=True, title="Color: System", title_fontsize=5.8)
    ax_pr_c.legend(handles=p_handles, loc="upper right", ncol=2, fontsize=5.1, frameon=True, title="Marker: Strategy", title_fontsize=5.5)
    return fig


def plot_paper_fig2_tradeoffs_and_transitions(
    master_df: pd.DataFrame,
    val_vs_test_df: pd.DataFrame,
) -> plt.Figure:
    """IEEE 7.16-in Figure 2 for Sec 7.C: (a) F1 vs Delay, (b) ΔAcc vs ΔBalAcc, (c) Step F1, (d) Val-Test."""
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.55), gridspec_kw={"hspace": 0.42, "wspace": 0.27})
    ax_fd, ax_ab, ax_tr, ax_vt = axes.ravel()

    tdf = master_df[master_df["split"] == "test"]

    # Panel (a) & (b): Early (P=4) Non-Causal & Strictly Causal across focal strategies
    nc_tags = ["raw", "tuned_causal_ema", "tuned_causal_rect", "tuned_causal_hysteresis",
               "tuned_causal_hmm", "tuned_cascade_ema_hmm", "tuned_boxcar_centered",
               "tuned_fixed_lag_viterbi", "tuned_sticky_viterbi"]
    c_tags = ["raw", "tuned_causal_ema", "tuned_causal_rect", "tuned_causal_hysteresis",
              "tuned_causal_hmm", "tuned_cascade_ema_hmm"]

    for rk, tags, edge_ls in [("nc_early_fur4", nc_tags, "black"), ("c_early_fur4", c_tags, "#333333")]:
        sub = tdf[(tdf["run_key"] == rk) & (tdf["pp_tag"].isin(tags))]
        is_c = rk.startswith("c_")
        for _, r in sub.iterrows():
            ps = get_pp_spec(r["pp_tag"])
            fc = "white" if is_c else ps.color
            ec = ps.color if is_c else edge_ls
            lw = 1.15 if is_c else 0.55
            sz = 44 if r["pp_tag"] == "raw" else 34
            ax_fd.scatter(r["Exact_Abs_Delay_ms"], r["Exact_Event_F1_pct"], s=sz, facecolor=fc, edgecolor=ec, marker=ps.marker, lw=lw, zorder=4)
            ax_ab.scatter(r["delta_Accuracy_pct"], r["delta_Balanced_Acc_pct"], s=sz, facecolor=fc, edgecolor=ec, marker=ps.marker, lw=lw, zorder=4)

        # Pareto curve on Panel (a)
        pts = sub[["Exact_Abs_Delay_ms", "Exact_Event_F1_pct"]].to_numpy()
        ord_i = np.argsort(pts[:, 0])
        px, py, by = [], [], -1e9
        for i in ord_i:
            if pts[i, 1] > by:
                by = pts[i, 1]
                px.append(pts[i, 0])
                py.append(pts[i, 1])
        ax_fd.plot(px, py, ls="--" if is_c else "-", color="#666666", lw=0.8, alpha=0.8, zorder=2)

    # Selective crisp annotations on Panels (a) & (b)
    for rk, tag, dx, dy, ha_s in [
        ("nc_early_fur4", "raw", 5, -2, "left"),
        ("nc_early_fur4", "tuned_sticky_viterbi", -4, -9, "right"),
        ("nc_early_fur4", "tuned_causal_hmm", 3, 4, "left"),
        ("nc_early_fur4", "tuned_causal_hysteresis", 0, -10, "center"),
        ("c_early_fur4", "raw", 5, -2, "left"),
        ("c_early_fur4", "tuned_causal_hmm", 0, 6, "center"),
        ("c_early_fur4", "tuned_causal_hysteresis", 0, -11, "center"),
    ]:
        r = tdf[(tdf["run_key"] == rk) & (tdf["pp_tag"] == tag)].iloc[0]
        ax_fd.annotate(
            get_pp_spec(tag).short_label,
            (r["Exact_Abs_Delay_ms"], r["Exact_Event_F1_pct"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=5.2,
            ha=ha_s,
        )
    for rk, tag, dx, dy, ha_s in [
        ("nc_early_fur4", "tuned_causal_hmm", 5, -2, "left"),
        ("c_early_fur4", "tuned_causal_hmm", 5, -2, "left"),
        ("nc_early_fur4", "tuned_boxcar_centered", -3, 6, "center"),
        ("nc_early_fur4", "tuned_sticky_viterbi", 3, -10, "left"),
        ("c_early_fur4", "tuned_causal_rect", 5, -4, "left"),
    ]:
        r = tdf[(tdf["run_key"] == rk) & (tdf["pp_tag"] == tag)].iloc[0]
        sfx = " (C)" if rk.startswith("c_") else " (NC)"
        ax_ab.annotate(
            get_pp_spec(tag).short_label + sfx,
            (r["delta_Accuracy_pct"], r["delta_Balanced_Acc_pct"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=5.1,
            ha=ha_s,
        )

    ax_fd.set_xlabel("Exact Mean Abs. Delay $\\overline{|\\Delta t_e|}$ [ms]")
    ax_fd.set_ylabel("Exact-Step Event F1 [%]")
    ax_fd.set_ylim(18.0, 65.5)
    ax_fd.set_title("(a) Event F1 vs. Delay (Early $P=4$: Filled NC / Open C)", fontsize=7.8)

    ax_ab.axhline(0.0, color="#666666", ls="--", lw=0.65)
    ax_ab.axvline(0.0, color="#666666", ls="--", lw=0.65)
    ax_ab.set_xlabel("$\\Delta$ Frame Accuracy vs. Raw [pp]")
    ax_ab.set_ylabel("$\\Delta$ Balanced Accuracy [pp]")
    ax_ab.set_xlim(-2.6, 1.35)
    ax_ab.set_ylim(-4.3, 5.8)
    ax_ab.set_title("(b) Accuracy vs. Class-Balance Shift (Early $P=4$)", fontsize=7.8)

    # Panel (c): Per-Transition Exact F1 on Strictly Causal Early (P=4)
    step_tags = ["raw", "tuned_causal_ema", "tuned_causal_hysteresis", "tuned_causal_hmm"]
    x_s = np.arange(len(TRANSITION_STEPS), dtype=np.float64)
    bw_s = 0.78 / len(step_tags)
    for i, tag in enumerate(step_tags):
        ps = get_pp_spec(tag)
        sub_s = load_event_details("c_early_fur4", tag, split="test")["trans_df"].set_index("step").reindex(TRANSITION_STEPS)
        ax_tr.bar(
            x_s + (i - (len(step_tags) - 1) / 2.0) * bw_s,
            sub_s["exact_f1_pct"].to_numpy(),
            width=bw_s * 0.90,
            color=ps.color,
            label=ps.short_label,
            zorder=3,
        )
    ax_tr.set_xticks(x_s)
    ax_tr.set_xticklabels([f"${s.replace('->', r'\to ')}$" for s in TRANSITION_STEPS], rotation=22, ha="right", fontsize=6.5)
    ax_tr.set_ylim(0.0, 72.0)
    ax_tr.set_ylabel("Exact-Step Event F1 [%]")
    ax_tr.set_title("(c) Causal Early ($P=4$) Step F1 by Strategy", fontsize=7.8)
    ax_tr.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.6)

    # Panel (d): Validation-to-Test Generalization across Raw + 70 val-tuned (system, strategy) pairs
    for reg, is_c_pp, col, mk, lbl in [
        ("noncausal", True, "#08519C", "o", "NC + Causal PP"),
        ("noncausal", False, "#005A32", "^", "NC + Non-Causal PP"),
        ("causal", True, "#D94801", "s", "Causal + Causal PP"),
    ]:
        ts = val_vs_test_df[
            (val_vs_test_df["regime"] == reg)
            & (val_vs_test_df["pp_tag"] != "raw")
            & (val_vs_test_df["pp_group"].eq("Causal") == is_c_pp)
        ]
        ax_vt.scatter(
            ts["Exact_Event_F1_pct_val"], ts["Exact_Event_F1_pct_test"],
            s=20, color=col, marker=mk, edgecolor="black", lw=0.35, alpha=0.85,
            label=lbl, zorder=3,
        )
    raw_vt = val_vs_test_df[val_vs_test_df["pp_tag"] == "raw"]
    ax_vt.scatter(
        raw_vt["Exact_Event_F1_pct_val"], raw_vt["Exact_Event_F1_pct_test"],
        s=32, color="#222222", marker="X", edgecolor="white", lw=0.4, label="Raw", zorder=5,
    )
    ax_vt.plot([10, 68], [10, 68], color="#444444", ls="--", lw=0.75, zorder=1)
    ax_vt.set_xlim(11.0, 67.0)
    ax_vt.set_ylim(11.0, 67.0)
    ax_vt.set_xlabel("Validation Exact Event F1 [%]")
    ax_vt.set_ylabel("Test Exact Event F1 [%]")
    ax_vt.set_title("(d) Val.-to-Test Generalization ($r = 0.996$)", fontsize=7.8)
    ax_vt.legend(loc="upper left", fontsize=5.3, frameon=True)

    for ax in axes.ravel():
        ax.grid(True, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return fig


def plot_paper_fig3_delays_and_timeline(
    pp_configs: dict[str, dict[str, Any]],
) -> plt.Figure:
    """IEEE 7.16-in Figure 3 for Sec 7.C: (a,b) Delay Split Violins + (c) Before/After Timelines."""
    apply_publication_style()
    fig = plt.figure(figsize=(7.16, 5.20))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.55], hspace=0.44)
    top_gs = outer[0].subgridspec(1, 2, wspace=0.27)
    ax_d_nc = fig.add_subplot(top_gs[0])
    ax_d_c = fig.add_subplot(top_gs[1])

    nc_v_tags = ["raw", "tuned_causal_hmm", "tuned_boxcar_centered", "tuned_fixed_lag_viterbi", "tuned_sticky_viterbi"]
    c_v_tags = ["raw", "tuned_causal_ema", "tuned_causal_hysteresis", "tuned_causal_hmm", "tuned_cascade_ema_hmm"]

    for ax_v, rk, tags, ylim, v_title in [
        (ax_d_nc, "nc_early_fur4", nc_v_tags, (-1050.0, 1320.0), "(a) Non-Causal Early ($P=4$) Delay"),
        (ax_d_c, "c_early_fur4", c_v_tags, (-70.0, 1180.0), "(b) Strictly Causal Early ($P=4$) Delay"),
    ]:
        act_l, deact_l = [], []
        for t in tags:
            ev = load_event_details(rk, t, split="test")
            act_l.append(ev["delays"]["exact_act_ms"])
            deact_l.append(ev["delays"]["exact_deact_ms"])
        _draw_split_delay_violins(
            ax_v,
            np.arange(len(tags), dtype=np.float64),
            act_l,
            deact_l,
            xlabels=[get_pp_spec(t).short_label for t in tags],
            ylim_ms=ylim,
            title=v_title,
            ylabel="Exact Signed Delay $\\Delta t_e$ [ms]" if rk.startswith("nc_") else "",
            rotation=20.0,
        )

    # Bottom Panel (c): 4-strip Timeline Microscope on EN2002a_Array1 [511, 531] s
    rec_id = TIMELINE_CONFIG["recording_id"]
    t0_s, t1_s = TIMELINE_CONFIG["window_s"]
    strips = [
        ("nc_early_fur4", "tuned_sticky_viterbi", True, "NC Early ($P=4$): Sticky Viterbi (Dashed: Raw)"),
        ("c_early_fur4", "raw", False, "Causal Early ($P=4$): Raw (No Post-Proc.)"),
        ("c_early_fur4", "tuned_causal_hysteresis", False, "Causal Early ($P=4$): Causal Hysteresis"),
        ("c_early_fur4", "tuned_causal_hmm", False, "Causal Early ($P=4$): Causal HMM"),
    ]
    bot_gs = outer[1].subgridspec(len(strips), 1, hspace=0.14)
    tl_axes = [fig.add_subplot(bot_gs[i]) for i in range(len(strips))]

    for idx, (ax, (rk, tag, overlay_raw, lbl_prefix)) in enumerate(zip(tl_axes, strips)):
        if idx > 0:
            ax.sharex(tl_axes[0])
        rec = replay_postprocessor_on_recording(rk, tag, pp_configs, recording_id=rec_id)
        t_axis = np.arange(len(rec["targets"]), dtype=np.float64) * float(rec["frame_shift_s"])
        mask = (t_axis >= t0_s) & (t_axis <= t1_s)
        t_w = t_axis[mask] - t0_s
        gt_w = rec["targets"][mask]
        pr_w = rec["preds"][mask]
        raw_w = rec["raw_preds"][mask]

        ax.fill_between(t_w, 0, gt_w, step="post", color="#DCDCDC", alpha=0.88, zorder=1)
        ax.step(t_w, gt_w, where="post", color="#777777", lw=0.70, zorder=2)
        if overlay_raw:
            ax.step(t_w, raw_w, where="post", color="#333333", ls="--", lw=0.75, alpha=0.65, zorder=3)
        col = get_pp_spec(tag).color if tag != "raw" else "#333333"
        ax.step(t_w, pr_w, where="post", color=col, lw=1.10, zorder=4)

        ax.set_ylim(-0.15, 4.82)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlim(0.0, t1_s - t0_s)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx < len(strips) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(f"Elapsed Time from $t = {t0_s:.0f}\\,\\mathrm{{s}}$ [s] (AMI {rec_id})")

        acc_w = 100.0 * float(np.mean(pr_w == gt_w))
        tr_w = int(np.sum(np.abs(np.diff(pr_w, prepend=pr_w[:1]))))
        gt_tr = int(np.sum(np.abs(np.diff(gt_w, prepend=gt_w[:1]))))
        if overlay_raw:
            raw_tr = int(np.sum(np.abs(np.diff(raw_w, prepend=raw_w[:1]))))
            badge = f"{lbl_prefix} | Acc {acc_w:.1f}% | Trans {raw_tr}$\\to${tr_w} (GT {gt_tr})"
        else:
            badge = f"{lbl_prefix} | Acc {acc_w:.1f}% | Trans {tr_w} vs. GT {gt_tr}"
        ax.text(
            0.992, 0.94, badge, transform=ax.transAxes, ha="right", va="top",
            fontsize=5.9, bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CCCCCC", alpha=0.93),
        )

    tl_axes[0].set_title("(c) Before-vs.-After Stitched Predictions $\\widetilde{K}_t$ (Shaded: Ground Truth $K_t$)", fontsize=8.1)
    tl_axes[len(strips) // 2].set_ylabel("Speakers")
    return fig


if IN_INTERACTIVE:
    export_section7c_paper_tables(BUNDLE["master_df"], BUNDLE["pp_configs"])
    save_figure(plot_validation_tuning_curves(BUNDLE["tuning_df"]), "fig_postproc_val_tuning", subdir="paper", save_to_paper=True)
    save_figure(plot_paper_fig1_heatmap_and_pr(BUNDLE["master_df"]), "fig_postproc_heatmap_and_pr", subdir="paper", save_to_paper=True)
    save_figure(plot_paper_fig2_tradeoffs_and_transitions(BUNDLE["master_df"], COMP_TABLES["val_vs_test"]), "fig_postproc_tradeoffs_and_transitions", subdir="paper", save_to_paper=True)
    save_figure(plot_paper_fig3_delays_and_timeline(BUNDLE["pp_configs"]), "fig_postproc_delays_and_timeline", subdir="paper", save_to_paper=True)


#%% Cell 13: Journal 3 Section 7.C.5 — 2x2x2 Factorial Synthesis of Selected Systems (8 Configurations)
# Adjustable selection knobs: single spatial category + single unified post-processor
SYNTHESIS_SPATIAL_ARCH: str = "early_fur4"  # Compare against 1-ch "logmel"
SYNTHESIS_POSTPROC_TAG: str = "tuned_causal_hmm"  # Compare against "raw"


def build_factorial_8systems_df(
    master_df: pd.DataFrame,
    spatial_arch: str = SYNTHESIS_SPATIAL_ARCH,
    pp_tag: str = SYNTHESIS_POSTPROC_TAG,
    split: str = "test",
) -> pd.DataFrame:
    """Builds the 8-row (2x2x2) factorial synthesis DataFrame with pairwise transition F1s."""
    sub = master_df[master_df["split"] == split]
    nc_spat = next(k for k in NONCAUSAL_RUNS if RUN_SPECS[k].arch_key == spatial_arch)
    c_spat = next(k for k in CAUSAL_RUNS if RUN_SPECS[k].arch_key == spatial_arch)
    ordered_runs = ["nc_logmel", nc_spat, "c_logmel", c_spat]
    ordered_pps = ["raw", pp_tag]

    rows: list[dict[str, Any]] = []
    for rk in ordered_runs:
        for tag in ordered_pps:
            r = sub[(sub["run_key"] == rk) & (sub["pp_tag"] == tag)].iloc[0].to_dict()
            ev = load_event_details(rk, tag, split=split)
            tr = ev["trans_df"].set_index("step")
            r["ExF1_01_pct"] = 0.5 * float(tr.loc["0->1", "exact_f1_pct"] + tr.loc["1->0", "exact_f1_pct"])
            r["ExF1_12_pct"] = 0.5 * float(tr.loc["1->2", "exact_f1_pct"] + tr.loc["2->1", "exact_f1_pct"])
            r["ExF1_23_pct"] = 0.5 * float(tr.loc["2->3", "exact_f1_pct"] + tr.loc["3->2", "exact_f1_pct"])
            r["ExF1_34_pct"] = 0.5 * float(tr.loc["3->4", "exact_f1_pct"] + tr.loc["4->3", "exact_f1_pct"])
            r["total_alg_latency_ms"] = float(r["model_alg_latency_ms"]) + (
                0.0 if np.isinf(r["pp_lookahead_ms"]) else float(r["pp_lookahead_ms"])
            )
            rows.append(r)
    return pd.DataFrame(rows)


def export_factorial_synthesis_table(
    master_df: pd.DataFrame,
    spatial_arch: str = SYNTHESIS_SPATIAL_ARCH,
    pp_tag: str = SYNTHESIS_POSTPROC_TAG,
) -> pd.DataFrame:
    """Exports the 8-system (2x2x2) factorial synthesis CSV and IEEE booktabs LaTeX table."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    fdf = build_factorial_8systems_df(master_df, spatial_arch=spatial_arch, pp_tag=pp_tag, split="test")
    fdf.to_csv(TABLES_DIR / "factorial_8systems_synthesis.csv", index=False)

    fdf_idx = fdf.set_index(["regime", "arch_key", "pp_tag"])

    def _mean_diff(
        pos_keys: list[tuple[str, str, str]],
        neg_keys: list[tuple[str, str, str]],
        col: str,
    ) -> float:
        return float(
            np.mean([fdf_idx.loc[k, col] for k in pos_keys])
            - np.mean([fdf_idx.loc[k, col] for k in neg_keys])
        )

    pp_short = get_pp_spec(pp_tag).short_label
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllccccccccc}",
        r"\toprule",
        r"\textbf{Causality} & \textbf{Features} & \textbf{Post-} & \textbf{Params /} & "
        r"\textbf{mAP /} & \textbf{Acc /} & \textbf{$K\!=\!2/3/4$} & \textbf{Dir.} & "
        r"\textbf{Exact Event} & \textbf{FP/GT} & \textbf{$\overline{|\Delta t_e|}$} & "
        r"\textbf{$1\!\leftrightarrow\!2$/$2\!\leftrightarrow\!3$/$3\!\leftrightarrow\!4$} \\",
        r"\textbf{(Alg.\ Lat.)} & \textbf{($M$, $P$)} & \textbf{Proc.} & \textbf{GFLOP/s} & "
        r"\textbf{$\mathrm{AP}_{\mathrm{OSD}}$ [\%]} & \textbf{Bal.\ [\%]} & \textbf{Rec.\ [\%]} & "
        r"\textbf{F1 [\%]} & \textbf{P / R / F1 [\%]} & \textbf{[$\times$]} & \textbf{[ms]} & "
        r"\textbf{Ex.\,F1 [\%]} \\",
        r"\midrule",
    ]
    for idx, r in fdf.iterrows():
        if idx == 4:
            lines.append(r"\midrule")
        is_c = r["regime"] == "causal"
        reg_txt = (
            (r"Strictly Causal (\SI{10}{\milli\second})" if is_c else r"Non-Causal (\SI{2980}{\milli\second})")
            if idx in {0, 4}
            else ""
        )
        feat_txt = (
            (r"1-ch \texttt{LogMel}" if r["arch_key"] == "logmel" else r"8-ch \texttt{Early} ($\mathcal{P}_{\max}(4)$)")
            if idx % 2 == 0
            else ""
        )
        pp_txt = "Raw" if r["pp_tag"] == "raw" else f"\\texttt{{{pp_short}}}"
        pg_txt = f"{r['params_m']:.1f}\\,M / {r['gflops_per_sec']:.2f}" if idx % 2 == 0 else ""
        lines.append(
            f"{reg_txt} & {feat_txt} & {pp_txt} & {pg_txt} & "
            f"{r['mAP_pct']:.1f} / {r['AP_OSD_pct']:.1f} & "
            f"{r['Accuracy_pct']:.1f} / {r['Balanced_Acc_pct']:.1f} & "
            f"{r['recall_2_pct']:.0f}/{r['recall_3_pct']:.0f}/{r['recall_4_pct']:.0f} & "
            f"{r['Dir_Event_F1_pct']:.1f} & "
            f"{r['Exact_Event_P_pct']:.1f}/{r['Exact_Event_R_pct']:.1f}/{r['Exact_Event_F1_pct']:.1f} & "
            f"{r['exact_fp_to_gt_ratio']:.2f} & {r['Exact_Abs_Delay_ms']:.0f} & "
            f"{r['ExF1_12_pct']:.1f}/{r['ExF1_23_pct']:.1f}/{r['ExF1_34_pct']:.1f} \\\\"
        )

    # Append isolated conditional factor-effect summary rows across the 3 dimensions
    lines.append(r"\midrule")
    effect_specs = [
        (
            r"\multicolumn{3}{l}{\emph{Spatial Effect (Raw):} \texttt{Early} $\mathcal{P}_{\max}(4) - \texttt{LogMel}$}",
            [("noncausal", spatial_arch, "raw"), ("causal", spatial_arch, "raw")],
            [("noncausal", "logmel", "raw"), ("causal", "logmel", "raw")],
            "--",
        ),
        (
            rf"\multicolumn{{3}}{{l}}{{\emph{{Spatial Effect ({pp_short}):}} \texttt{{Early}} $\mathcal{{P}}_{{\max}}(4) - \texttt{{LogMel}}$}}",
            [("noncausal", spatial_arch, pp_tag), ("causal", spatial_arch, pp_tag)],
            [("noncausal", "logmel", pp_tag), ("causal", "logmel", pp_tag)],
            "--",
        ),
        (
            rf"\multicolumn{{3}}{{l}}{{\emph{{Causalization Effect ({pp_short}):}} Strictly Causal $-$ Non-Causal}}",
            [("causal", "logmel", pp_tag), ("causal", spatial_arch, pp_tag)],
            [("noncausal", "logmel", pp_tag), ("noncausal", spatial_arch, pp_tag)],
            r"$-2970\,\mathrm{ms}$",
        ),
        (
            rf"\multicolumn{{3}}{{l}}{{\emph{{Post-Proc.\ Effect (Mean):}} \texttt{{{pp_short}}} $-$ Raw}}",
            [
                ("noncausal", "logmel", pp_tag),
                ("noncausal", spatial_arch, pp_tag),
                ("causal", "logmel", pp_tag),
                ("causal", spatial_arch, pp_tag),
            ],
            [
                ("noncausal", "logmel", "raw"),
                ("noncausal", spatial_arch, "raw"),
                ("causal", "logmel", "raw"),
                ("causal", "early_fur4" if spatial_arch == "early_fur4" else spatial_arch, "raw"),
            ],
            r"$+0\,\mathrm{ms}$",
        ),
    ]
    for lbl_span, pos_k, neg_k, col4 in effect_specs:
        lines.append(
            f"{lbl_span} & {col4} & "
            f"{_mean_diff(pos_k, neg_k, 'mAP_pct'):+.1f} / {_mean_diff(pos_k, neg_k, 'AP_OSD_pct'):+.1f} & "
            f"{_mean_diff(pos_k, neg_k, 'Accuracy_pct'):+.1f} / {_mean_diff(pos_k, neg_k, 'Balanced_Acc_pct'):+.1f} & "
            f"{_mean_diff(pos_k, neg_k, 'recall_2_pct'):+.0f}/{_mean_diff(pos_k, neg_k, 'recall_3_pct'):+.0f}/{_mean_diff(pos_k, neg_k, 'recall_4_pct'):+.0f} & "
            f"{_mean_diff(pos_k, neg_k, 'Dir_Event_F1_pct'):+.1f} & "
            f"{_mean_diff(pos_k, neg_k, 'Exact_Event_P_pct'):+.1f}/{_mean_diff(pos_k, neg_k, 'Exact_Event_R_pct'):+.1f}/{_mean_diff(pos_k, neg_k, 'Exact_Event_F1_pct'):+.1f} & "
            f"{_mean_diff(pos_k, neg_k, 'exact_fp_to_gt_ratio'):+.2f} & "
            f"{_mean_diff(pos_k, neg_k, 'Exact_Abs_Delay_ms'):+.0f} & "
            f"{_mean_diff(pos_k, neg_k, 'ExF1_12_pct'):+.1f}/{_mean_diff(pos_k, neg_k, 'ExF1_23_pct'):+.1f}/{_mean_diff(pos_k, neg_k, 'ExF1_34_pct'):+.1f} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table_j3_sec7c_factorial_synthesis.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return fdf


def plot_paper_fig4_factorial_synthesis(
    master_df: pd.DataFrame,
    spatial_arch: str = SYNTHESIS_SPATIAL_ARCH,
    pp_tag: str = SYNTHESIS_POSTPROC_TAG,
) -> plt.Figure:
    """IEEE 7.16-in 2x2 factorial synthesis figure across the 8 selected (2x2x2) systems."""
    apply_publication_style()
    fdf = build_factorial_8systems_df(master_df, spatial_arch=spatial_arch, pp_tag=pp_tag, split="test")
    f_idx = fdf.set_index(["regime", "arch_key", "pp_tag"])
    pp_short = get_pp_spec(pp_tag).short_label

    fig, axes = plt.subplots(
        2, 2, figsize=(7.16, 4.45), gridspec_kw={"hspace": 0.46, "wspace": 0.25}
    )
    ax_f1, ax_bal, ax_rec, ax_tr = axes.ravel()

    # --- Top Row: 2x2x2 Factorial Interaction Plots (Panels a & b) ---
    x_feat = np.array([0.0, 1.0])
    traj_specs = [
        ("noncausal", "raw", "#555555", "-", "X", "#555555", "NC + Raw"),
        ("noncausal", pp_tag, "#54278F", "-", "D", "#54278F", f"NC + {pp_short}"),
        ("causal", "raw", "#8C510A", "--", "X", "white", "Causal + Raw"),
        ("causal", pp_tag, "#D94801", "--", "D", "white", f"Causal + {pp_short}"),
    ]

    for reg, ptag, col, ls, mk, mfc, lbl in traj_specs:
        r_lm = f_idx.loc[(reg, "logmel", ptag)]
        r_sp = f_idx.loc[(reg, spatial_arch, ptag)]

        y_f1 = [float(r_lm["Exact_Event_F1_pct"]), float(r_sp["Exact_Event_F1_pct"])]
        y_ba = [float(r_lm["Balanced_Acc_pct"]), float(r_sp["Balanced_Acc_pct"])]

        ax_f1.plot(x_feat, y_f1, color=col, linestyle=ls, linewidth=1.35, zorder=3)
        ax_f1.scatter(
            x_feat, y_f1, s=44, facecolor=mfc, edgecolor=col, marker=mk, linewidth=1.2, label=lbl, zorder=5
        )

        ax_bal.plot(x_feat, y_ba, color=col, linestyle=ls, linewidth=1.35, zorder=3)
        ax_bal.scatter(
            x_feat, y_ba, s=44, facecolor=mfc, edgecolor=col, marker=mk, linewidth=1.2, label=lbl, zorder=5
        )

    # Clean non-overlapping vertex annotations on Panel (a) [Exact Event F1 + FP/GT]
    f1_ann_offsets = {
        ("noncausal", "logmel", "raw"): (-8, -1, "right", "center"),
        ("noncausal", spatial_arch, "raw"): (8, -9, "left", "top"),
        ("noncausal", "logmel", pp_tag): (-8, 5, "right", "center"),
        ("noncausal", spatial_arch, pp_tag): (8, 7, "left", "center"),
        ("causal", "logmel", "raw"): (-8, 0, "right", "center"),
        ("causal", spatial_arch, "raw"): (8, -1, "left", "center"),
        ("causal", "logmel", pp_tag): (-8, -4, "right", "center"),
        ("causal", spatial_arch, pp_tag): (8, 3, "left", "bottom"),
    }
    for (reg, arch, ptag), (dx, dy, ha_s, va_s) in f1_ann_offsets.items():
        row = f_idx.loc[(reg, arch, ptag)]
        xv = 0.0 if arch == "logmel" else 1.0
        yv = float(row["Exact_Event_F1_pct"])
        ax_f1.annotate(
            f"{yv:.1f}%\n({row['exact_fp_to_gt_ratio']:.2f}$\\times$)",
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_s,
            va=va_s,
            fontsize=5.2,
            linespacing=0.95,
            color="#222222",
        )

    # Clean non-overlapping vertex annotations on Panel (b) [Balanced Acc]
    bal_ann_offsets = {
        ("noncausal", "logmel", "raw"): (-7, 2, "right"),
        ("noncausal", spatial_arch, "raw"): (7, -2, "left"),
        ("noncausal", "logmel", pp_tag): (-7, 3, "right"),
        ("noncausal", spatial_arch, pp_tag): (7, 1, "left"),
        ("causal", "logmel", "raw"): (-7, -2, "right"),
        ("causal", spatial_arch, "raw"): (7, -4, "left"),
        ("causal", "logmel", pp_tag): (-7, -3, "right"),
        ("causal", spatial_arch, pp_tag): (7, 2, "left"),
    }
    for (reg, arch, ptag), (dx, dy, ha_s) in bal_ann_offsets.items():
        row = f_idx.loc[(reg, arch, ptag)]
        xv = 0.0 if arch == "logmel" else 1.0
        yv = float(row["Balanced_Acc_pct"])
        ax_bal.annotate(
            f"{yv:.1f}%",
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_s,
            va="center",
            fontsize=5.4,
            color="#222222",
        )

    for ax_top in (ax_f1, ax_bal):
        ax_top.set_xticks([0.0, 1.0])
        ax_top.set_xticklabels(["1-ch Spectral\n(LogMel)", "8-ch Spatial + Spectral\n(Early $P=4$)"], fontsize=6.7)
        ax_top.set_xlim(-0.48, 1.50)
        ax_top.grid(True, zorder=0)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

    ax_f1.set_ylim(15.0, 68.0)
    ax_f1.set_ylabel("Exact-Step Event F1 [%]")
    ax_f1.set_title("(a) Factorial Interaction: Exact Event F1 (FP/GT)", fontsize=7.8)

    ax_bal.set_ylim(44.5, 67.5)
    ax_bal.set_ylabel("Balanced Frame Accuracy [%]")
    ax_bal.set_title("(b) Factorial Interaction: Multi-Speaker Balance", fontsize=7.8)

    top_handles, top_labels = ax_f1.get_legend_handles_labels()
    fig.legend(
        top_handles,
        top_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handlelength=1.8,
        columnspacing=1.3,
    )

    # --- Bottom Row: Per-Class Frame Recall (c) & Pairwise Transition Exact F1 (d) ---
    bar_configs = [
        ("noncausal", "logmel", "raw", "#BDBDBD", "#555555", "///", "NC LogMel (Raw)"),
        ("noncausal", "logmel", pp_tag, "#555555", "#222222", "", f"NC LogMel (+{pp_short})"),
        ("noncausal", spatial_arch, "raw", "#9ECAE1", "#1F78B4", "///", "NC Early P=4 (Raw)"),
        ("noncausal", spatial_arch, pp_tag, "#1F78B4", "#08306B", "", f"NC Early P=4 (+{pp_short})"),
        ("causal", "logmel", "raw", "#DFC27D", "#8C510A", "///", "C LogMel (Raw)"),
        ("causal", "logmel", pp_tag, "#8C510A", "#543005", "", f"C LogMel (+{pp_short})"),
        ("causal", spatial_arch, "raw", "#FDAE6B", "#D94801", "///", "C Early P=4 (Raw)"),
        ("causal", spatial_arch, pp_tag, "#D94801", "#7F2704", "", f"C Early P=4 (+{pp_short})"),
    ]

    n_b = len(bar_configs)
    # Panel (c): Class-wise Frame Recall K = 0..4
    x_k = np.arange(5, dtype=np.float64)
    bw_k = 0.84 / n_b
    rec_cols = [f"recall_{k}_pct" for k in range(5)]
    for b_i, (reg, arch, ptag, fc, ec, ht, blbl) in enumerate(bar_configs):
        row = f_idx.loc[(reg, arch, ptag)]
        off = x_k + (b_i - (n_b - 1) / 2.0) * bw_k + (0.015 if b_i >= 4 else -0.015)
        ax_rec.bar(
            off,
            [float(row[c]) for c in rec_cols],
            width=bw_k * 0.90,
            facecolor=fc,
            edgecolor=ec,
            hatch=ht,
            linewidth=0.45,
            label=blbl,
            zorder=3,
        )
    ax_rec.set_xticks(x_k)
    ax_rec.set_xticklabels([f"$K={k}$" for k in range(5)], fontsize=6.8)
    ax_rec.set_ylim(0.0, 102.0)
    ax_rec.set_ylabel("Frame Recall [%]")
    ax_rec.set_title("(c) Frame Recall by Active Speaker Count $K$", fontsize=7.8)
    ax_rec.grid(axis="y", zorder=0)
    ax_rec.spines["top"].set_visible(False)
    ax_rec.spines["right"].set_visible(False)

    # Panel (d): Pairwise Transition Exact F1 (0<->1 .. 3<->4)
    x_t = np.arange(4, dtype=np.float64)
    bw_t = 0.84 / n_b
    tr_cols = ["ExF1_01_pct", "ExF1_12_pct", "ExF1_23_pct", "ExF1_34_pct"]
    for b_i, (reg, arch, ptag, fc, ec, ht, blbl) in enumerate(bar_configs):
        row = f_idx.loc[(reg, arch, ptag)]
        off = x_t + (b_i - (n_b - 1) / 2.0) * bw_t + (0.015 if b_i >= 4 else -0.015)
        ax_tr.bar(
            off,
            [float(row[c]) for c in tr_cols],
            width=bw_t * 0.90,
            facecolor=fc,
            edgecolor=ec,
            hatch=ht,
            linewidth=0.45,
            zorder=3,
        )
    ax_tr.set_xticks(x_t)
    ax_tr.set_xticklabels(
        ["$0 \\leftrightarrow 1$", "$1 \\leftrightarrow 2$", "$2 \\leftrightarrow 3$", "$3 \\leftrightarrow 4$"],
        fontsize=6.8,
    )
    ax_tr.set_ylim(0.0, 74.0)
    ax_tr.set_ylabel("Exact-Step Event F1 [%]")
    ax_tr.set_title("(d) Exact Event F1 by Transition Multiplicity", fontsize=7.8)
    ax_tr.grid(axis="y", zorder=0)
    ax_tr.spines["top"].set_visible(False)
    ax_tr.spines["right"].set_visible(False)

    handles_b, labels_b = ax_rec.get_legend_handles_labels()
    fig.legend(
        handles_b,
        labels_b,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=4,
        frameon=False,
        fontsize=5.8,
        handlelength=1.4,
        columnspacing=1.0,
    )
    return fig


if IN_INTERACTIVE:
    FACTORIAL_DF = export_factorial_synthesis_table(BUNDLE["master_df"])
    save_figure(
        plot_paper_fig4_factorial_synthesis(BUNDLE["master_df"]),
        "fig_postproc_factorial_synthesis",
        subdir="paper",
        save_to_paper=True,
    )


#%% Cell 14: Main Batch Execution Driver (Generates All Tables & Figures)
def run_all(
    show: bool = True,
    recompute_cache: bool = False,
) -> dict[str, Any]:
    """Runs the full post-processing investigation, exporting all CSVs, LaTeX tables & figures."""
    bundle = load_all_results(run_keys=ALL_RUNS, splits=("test", "val"), recompute_cache=recompute_cache)
    master_df = bundle["master_df"]
    tuning_df = bundle["tuning_df"]
    cms = bundle["cms"]
    pp_configs = bundle["pp_configs"]

    # 1. Export post-processing master & comparison tables
    comp_tables = export_postprocessing_comparison_tables(master_df, tuning_df)

    # 2. Export Journal 3 Tables (1 & 2) for:
    #    - Non-Causal Raw, Non-Causal + Selected PP, Non-Causal + Best per Model
    #    - Causal Raw, Causal + Selected PP, Causal + Best per Model
    nc_raw_map = {k: "raw" for k in NONCAUSAL_RUNS}
    c_raw_map = {k: "raw" for k in CAUSAL_RUNS}
    nc_pp_map = resolve_pp_selection(master_df, NONCAUSAL_RUNS, JOURNAL3_COMPARE_PP_NONCAUSAL, split="test")
    c_pp_map = resolve_pp_selection(master_df, CAUSAL_RUNS, JOURNAL3_COMPARE_PP_CAUSAL, split="test", causal_only=True)
    nc_best_map = resolve_pp_selection(master_df, NONCAUSAL_RUNS, "best_exact_f1", split="test")
    c_best_map = resolve_pp_selection(master_df, CAUSAL_RUNS, "best_exact_f1", split="test", causal_only=True)

    export_journal3_tables(master_df, NONCAUSAL_RUNS, nc_raw_map, prefix="j3_noncausal_raw", include_cornell_refs=True)
    export_journal3_tables(master_df, NONCAUSAL_RUNS, nc_pp_map, prefix=f"j3_noncausal_{JOURNAL3_COMPARE_PP_NONCAUSAL}", include_cornell_refs=True)
    export_journal3_tables(master_df, NONCAUSAL_RUNS, nc_best_map, prefix="j3_noncausal_best_pp", include_cornell_refs=True)
    export_journal3_tables(master_df, CAUSAL_RUNS, c_raw_map, prefix="j3_causal_raw", include_cornell_refs=False)
    export_journal3_tables(master_df, CAUSAL_RUNS, c_pp_map, prefix=f"j3_causal_{JOURNAL3_COMPARE_PP_CAUSAL}", include_cornell_refs=False)
    export_journal3_tables(master_df, CAUSAL_RUNS, c_best_map, prefix="j3_causal_best_pp", include_cornell_refs=False)

    # Console digest
    print("\n================ RAW vs. BEST CAUSAL vs. BEST OVERALL POST-PROCESSOR (TEST) ================")
    print(
        comp_tables["best_per_model"][
            ["regime", "model", "raw_ExF1", "raw_FPGT", "best_causal_pp", "causal_ExF1",
             "d_causal_ExF1", "causal_FPGT", "best_overall_pp", "overall_ExF1", "d_overall_ExF1", "overall_FPGT"]
        ].to_string(index=False, float_format=lambda v: f"{v:.2f}")
    )

    print("\n================ MEAN TEST RANKING BY POST-PROCESSOR (TOP 8 PER REGIME) ================")
    for reg in ["noncausal", "causal"]:
        print(f"\n--- Regime: {reg.upper()} ---")
        r_rank = comp_tables["regime_pp_ranking"][comp_tables["regime_pp_ranking"]["regime"] == reg].head(8)
        print(
            r_rank[
                ["pp_tag", "Exact_Event_F1_pct", "delta_Exact_Event_F1_pct",
                 "exact_fp_to_gt_ratio", "Exact_Abs_Delay_ms", "delta_Accuracy_pct", "delta_Balanced_Acc_pct"]
            ].to_string(index=False, float_format=lambda v: f"{v:.2f}")
        )

    saved_figs: list[Path] = []
    auto_close = not show

    # 3. Journal 3 Replicas (Raw & Post-Processed, Non-Causal & Causal)
    for label_prefix, rkeys, pp_m, tl_keys, subdir in [
        ("j3_noncausal_raw", NONCAUSAL_RUNS, nc_raw_map, TIMELINE_CONFIG["journal3_models_nc"], "journal3_replicas"),
        (f"j3_noncausal_{JOURNAL3_COMPARE_PP_NONCAUSAL}", NONCAUSAL_RUNS, nc_pp_map, TIMELINE_CONFIG["journal3_models_nc"], "journal3_replicas"),
        ("j3_causal_raw", CAUSAL_RUNS, c_raw_map, TIMELINE_CONFIG["journal3_models_c"], "journal3_replicas"),
        (f"j3_causal_{JOURNAL3_COMPARE_PP_CAUSAL}", CAUSAL_RUNS, c_pp_map, TIMELINE_CONFIG["journal3_models_c"], "journal3_replicas"),
    ]:
        tag_desc = "Raw" if all(v == "raw" for v in pp_m.values()) else get_pp_spec(next(iter(pp_m.values()))).label
        reg_desc = "Non-Causal" if rkeys == NONCAUSAL_RUNS else "Strictly Causal"

        f1 = plot_journal3_fig1_ap_pareto(
            master_df, rkeys, pp_m, title_suffix=f" ({reg_desc}, {tag_desc})",
            show_causal_overlay=(label_prefix == "j3_noncausal_raw"),
        )
        saved_figs.extend(save_figure(f1, f"{label_prefix}_fig1_ap_pareto", subdir=subdir, close=auto_close, show_inline=show))

        f2 = plot_journal3_fig2_confmats(
            cms, rkeys, pp_m, norm_mode="row",
            suptitle=f"{reg_desc} Confusion Matrices — {tag_desc}",
        )
        saved_figs.extend(save_figure(f2, f"{label_prefix}_fig2_confmats", subdir=subdir, close=auto_close, show_inline=show))

        if tag_desc != "Raw":
            f2d = plot_journal3_fig2_confmats(
                cms, rkeys, pp_m, norm_mode="diff_vs_raw",
                suptitle=f"{reg_desc} Δ Confusion Matrices ({tag_desc} − Raw)",
            )
            saved_figs.extend(save_figure(f2d, f"{label_prefix}_fig2_confmats_delta_vs_raw", subdir=subdir, close=auto_close, show_inline=show))

        f3 = plot_journal3_fig3_events_timeline(
            master_df, pp_configs, rkeys, pp_m, timeline_run_keys=tl_keys,
            suptitle=f"{reg_desc} Event Tracking, Delays & Timeline — {tag_desc}",
        )
        saved_figs.extend(save_figure(f3, f"{label_prefix}_fig3_events_timeline", subdir=subdir, close=auto_close, show_inline=show))

    # 4. Deep Post-Processing Comparison Figures
    saved_figs.extend(save_figure(plot_global_heatmaps(master_df), "figD_global_heatmaps", subdir="comparisons", close=auto_close, show_inline=show))

    for reg in ["noncausal", "causal"]:
        saved_figs.extend(
            save_figure(plot_pr_and_chattering_trajectories(master_df, regime=reg), f"figE_pr_chattering_{reg}", subdir="comparisons", close=auto_close, show_inline=show)
        )

    for rk, focal_pps, mic_pps, tag_sfx in [
        (DEEP_DIVE_MODEL_NONCAUSAL, FOCAL_NONCAUSAL_PPS, TIMELINE_CONFIG["microscope_pps_nc"], "noncausal"),
        (DEEP_DIVE_MODEL_CAUSAL, FOCAL_CAUSAL_PPS, TIMELINE_CONFIG["microscope_pps_c"], "causal"),
    ]:
        saved_figs.extend(save_figure(plot_multi_objective_tradeoffs(master_df, rk), f"figF_tradeoffs_{rk}", subdir="comparisons", close=auto_close, show_inline=show))
        saved_figs.extend(save_figure(plot_transition_step_comparison(rk, focal_pps), f"figG_transitions_{rk}", subdir="comparisons", close=auto_close, show_inline=show))
        saved_figs.extend(save_figure(plot_delay_violins_across_postprocessors(rk, focal_pps), f"figH_delay_violins_{rk}", subdir="comparisons", close=auto_close, show_inline=show))
        saved_figs.extend(save_figure(plot_cm_delta_across_postprocessors(cms, rk, focal_pps[:6]), f"figI_cm_delta_{rk}", subdir="comparisons", close=auto_close, show_inline=show))
        saved_figs.extend(save_figure(plot_timeline_microscope(rk, mic_pps, pp_configs), f"figJ_timeline_microscope_{rk}", subdir="comparisons", close=auto_close, show_inline=show))

    saved_figs.extend(
        save_figure(
            plot_validation_tuning_curves(tuning_df),
            "figK_val_tuning_curves",
            subdir="comparisons",
            close=auto_close,
            show_inline=show,
        )
    )
    saved_figs.extend(
        save_figure(
            plot_val_to_test_generalization(comp_tables["val_vs_test"], comp_tables["val_tuning_optima"]),
            "figL_val_to_test_generalization",
            subdir="comparisons",
            close=auto_close,
            show_inline=show,
        )
    )

    # 5. Journal 3 Section 7.C Publication Tables & IEEE Figures
    export_section7c_paper_tables(master_df, pp_configs)
    saved_figs.extend(
        save_figure(
            plot_validation_tuning_curves(tuning_df),
            "fig_postproc_val_tuning",
            subdir="paper",
            close=auto_close,
            save_to_paper=True,
            show_inline=show,
        )
    )
    saved_figs.extend(
        save_figure(
            plot_paper_fig1_heatmap_and_pr(master_df),
            "fig_postproc_heatmap_and_pr",
            subdir="paper",
            close=auto_close,
            save_to_paper=True,
            show_inline=show,
        )
    )
    saved_figs.extend(
        save_figure(
            plot_paper_fig2_tradeoffs_and_transitions(master_df, comp_tables["val_vs_test"]),
            "fig_postproc_tradeoffs_and_transitions",
            subdir="paper",
            close=auto_close,
            save_to_paper=True,
            show_inline=show,
        )
    )
    saved_figs.extend(
        save_figure(
            plot_paper_fig3_delays_and_timeline(pp_configs),
            "fig_postproc_delays_and_timeline",
            subdir="paper",
            close=auto_close,
            save_to_paper=True,
            show_inline=show,
        )
    )
    factorial_df = export_factorial_synthesis_table(master_df)
    saved_figs.extend(
        save_figure(
            plot_paper_fig4_factorial_synthesis(master_df),
            "fig_postproc_factorial_synthesis",
            subdir="paper",
            close=auto_close,
            save_to_paper=True,
            show_inline=show,
        )
    )

    log.info("Exported %d table files to %s", len(list(TABLES_DIR.glob("*"))), TABLES_DIR)
    log.info("Saved %d figure files under %s", len(saved_figs), FIGURES_DIR)

    if not show:
        plt.close("all")

    return {
        **bundle,
        "comp_tables": comp_tables,
        "factorial_df": factorial_df,
        "saved_figs": saved_figs,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="In-depth post-processing analysis and Journal 3 figure/table generator."
    )
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening GUI windows.")
    parser.add_argument("--recompute-cache", action="store_true", help="Rebuild local metric/event cache from raw CSVs.")
    return parser.parse_args()


if __name__ == "__main__" and not IN_INTERACTIVE:
    args = _parse_args()
    RESULTS = run_all(show=not args.no_show, recompute_cache=args.recompute_cache)


#%% Cell 14: Interactive Quick-Explorer Scratchpad (Run Individually in VS Code / Jupyter)
# Uncomment & tweak any snippet below after running Cells 1–12 once!
#
# # 1) Inspect full ranked post-processor leaderboard + tuned hyperparams for ANY model:
# _rk = "c_early_fur4"  # Try: nc_logmel, nc_early_fur4, nc_early_all28, c_early_fur4, c_film_all28, ...
# _sub = RESULTS["master_df"]
# _sub[(_sub["split"] == "test") & (_sub["run_key"] == _rk)][[
#     "pp_tag", "Exact_Event_F1_pct", "delta_Exact_Event_F1_pct", "exact_fp_to_gt_ratio",
#     "Exact_Abs_Delay_ms", "Accuracy_pct", "Balanced_Acc_pct", "mAP_pct", "pp_hparams"
# ]].sort_values("Exact_Event_F1_pct", ascending=False)
#
# # 2) Inspect another recording or time window in the before/after timeline microscope:
# fig_custom = plot_timeline_microscope(
#     run_key="c_early_all28",
#     pp_tags=["raw", "tuned_causal_ema", "tuned_causal_hmm", "tuned_cascade_ema_hmm"],
#     pp_configs=RESULTS["pp_configs"],
#     recording_id="ES2004c_Array1",
#     window_s=(300.0, 325.0),
# )
# plt.show()
#
# # 3) Re-render Journal 3 Fig. 2 & 3 for ANY other post-processor across all 5 causal models:
# _custom_map = {k: "tuned_cascade_ema_hmm" for k in CAUSAL_RUNS}
# plot_journal3_fig2_confmats(RESULTS["cms"], CAUSAL_RUNS, _custom_map, norm_mode="diff_vs_raw")
# plot_journal3_fig3_events_timeline(
#     RESULTS["master_df"], RESULTS["pp_configs"], CAUSAL_RUNS, _custom_map,
#     timeline_run_keys=TIMELINE_CONFIG["journal3_models_c"],
# )
# plt.show()
#
# # 4) Check exact tuned hyperparameters across all 10 runs for a specific tuned tag:
# _sub = RESULTS["master_df"]
# _sub[(_sub["split"] == "test") & (_sub["pp_tag"] == "tuned_causal_hmm")][
#     ["run_key", "Exact_Event_F1_pct", "delta_Exact_Event_F1_pct", "exact_fp_to_gt_ratio", "pp_hparams"]
# ]
