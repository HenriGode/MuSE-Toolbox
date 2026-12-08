#%% [markdown]
# # Cornell et al. (2022) Non-Causal Baselines — Extraction, Caching & Publication Figures
#
# Modular, notebook-style (`#%%` cells) AND CLI-runnable script to:
#   1. Load metrics, convergence metadata, complexity profiles, and event logs
#      from the 5 completed non-causal AMI runs on `ysera` (read-only).
#   2. Cache verified 5x5 confusion matrices and stitched continuous recording
#      timelines (computing on GPU only on first run or with `--recompute-*`).
#   3. Export clean summary CSVs and LaTeX reference tables.
#   4. Render publication-ready vector `.pdf` figures (plus `.png` previews)
#      for `journal3.tex` Section 7.A.
#
# Quick adjustments:
#   - Edit `MODEL_SPECS`, `ACTIVE_MODELS`, `FIG1_CONFIG`, `FIG2_CONFIG`,
#     or `FIG3_CONFIG` in Cell 1, then re-run in `<1 s` from cache.

#%% Cell 1: Imports & Centralized User Configuration
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
if not ("ipykernel" in sys.modules or "VSCODE_PID" in os.environ):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

from muse_toolbox.metrics.source_counting.eventF1 import (
    recompute_exact_events_from_relative_df,
)

# ==============================================================================
# USER CONFIGURATION BLOCK (Adjust paths, colors, labels, windows, layout here)
from muse_toolbox.metrics.source_counting.eventF1 import (
    recompute_exact_events_from_relative_df,
)

# ==============================================================================

PROJECT_ROOT = Path("/data4/Henri/MuSE-Toolbox")
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

RUNS_BASE_DIR = PROJECT_ROOT / "outputs/source_counting/J3_cornell_ami_baselines"
CACHE_DIR = PROJECT_ROOT / "outputs/analysis/cornell_noncausal"
TABLES_DIR = CACHE_DIR / "tables"
PREVIEW_FIG_DIR = CACHE_DIR / "figures"
PAPER_FIGURES_DIR = (
    PROJECT_ROOT
    / "documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/figures"
)

CLASS_LABELS = ["0", "1", "2", "3", "4"]
TRANSITION_STEPS = ["0->1", "1->0", "1->2", "2->1", "2->3", "3->2", "3->4", "4->3"]
TRANSITION_PAIRS = [
    ("0->1", "1->0", "0 <-> 1"),
    ("1->2", "2->1", "1 <-> 2"),
    ("2->3", "3->2", "2 <-> 3"),
    ("3->4", "4->3", "3 <-> 4"),
]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and visual styling for one evaluated model run."""

    key: str
    rel_dir: str
    label: str
    short_label: str
    table_label: str
    features_tex: str
    pairs_label: str
    num_pairs: int
    d_spec: int
    d_spat: int
    fusion_family: str  # "spectral" | "early" | "film"
    color: str
    marker: str
    linestyle: str = "-"


MODEL_SPECS: dict[str, ModelSpec] = {
    "logmel": ModelSpec(
        key="logmel",
        rel_dir="ami_8ch_logmel_transformer_noncausal/2026-12-02_11-10-33",
        label="LogMel (1-ch)",
        short_label="LogMel",
        table_label=r"Spectral (\texttt{LogMel})",
        features_tex=r"$\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})}$",
        pairs_label="--",
        num_pairs=0,
        d_spec=80,
        d_spat=0,
        fusion_family="spectral",
        color="#4D4D4D",
        marker="o",
        linestyle="-",
    ),
    "early_fur4": ModelSpec(
        key="early_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_noncausal/2026-12-03_15-19-56",
        label="Early (P=4)",
        short_label="Early (P=4)",
        table_label=r"Early Fusion ($\mathcal{P}_{\max}(4)$)",
        features_tex=r"$\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})} + \mathbf{Z}_{\mathrm{CSIPD}}$",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="early",
        color="#2B83BA",
        marker="s",
        linestyle="-",
    ),
    "early_all28": ModelSpec(
        key="early_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_early_noncausal/2026-12-02_11-10-35",
        label="Early (P=28)",
        short_label="Early (P=28)",
        table_label=r"Early Fusion ($\mathcal{P}_{\mathrm{all}}$)",
        features_tex=r"$\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})} + \mathbf{Z}_{\mathrm{CSIPD}}$",
        pairs_label=r"$28$",
        num_pairs=28,
        d_spec=80,
        d_spat=11144,
        fusion_family="early",
        color="#0B3C68",
        marker="D",
        linestyle="-",
    ),
    "film_fur4": ModelSpec(
        key="film_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_noncausal/2026-12-03_16-38-55",
        label="FiLM (P=4)",
        short_label="FiLM (P=4)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\max}(4)$)",
        features_tex=r"$\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})} + \mathbf{Z}_{\mathrm{CSIPD}}$",
        pairs_label=r"$4$",
        num_pairs=4,
        d_spec=80,
        d_spat=1592,
        fusion_family="film",
        color="#E66100",
        marker="^",
        linestyle="--",
    ),
    "film_all28": ModelSpec(
        key="film_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_film_noncausal/2026-12-02_11-10-37",
        label="FiLM (P=28)",
        short_label="FiLM (P=28)",
        table_label=r"Late \gls{FiLM} ($\mathcal{P}_{\mathrm{all}}$)",
        features_tex=r"$\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})} + \mathbf{Z}_{\mathrm{CSIPD}}$",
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

# Reorder or subset models here; all tables and figures respect this order.
ACTIVE_MODELS: list[str] = [
    "logmel",
    "early_fur4",
    "early_all28",
    "film_fur4",
    "film_all28",
]

# Reference rows directly reported in Cornell et al. (2022) (Tables 6, 10, 11, 12)
# Protocol differs (FA training vs. manual eval, full AMI array set, 50 ms STFT, SpecAugment,
# 2-array posterior averaging); displayed separately in Table 1 for context only.
CORNELL_2022_REFERENCES: list[dict[str, Any]] = [
    {
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (1-ch, Table 6/10/11)",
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
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (Early CSIPD, $P=4$, Tab.~10--11)",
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
        "label": r"Cornell et al.~\cite{cornell2022overlapped} (Late FiLM CSIPD, $P=4/2$, Tab.~10--12)",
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

# Publication styling tuned for IEEEtran (7.16 in textwidth, serif font)
STYLE_CONFIG: dict[str, Any] = {
    "font_family": "serif",
    "base_fontsize": 8.0,
    "title_fontsize": 8.5,
    "label_fontsize": 8.0,
    "tick_fontsize": 7.2,
    "legend_fontsize": 7.0,
    "annot_fontsize": 6.6,
    "preview_dpi": 300,
    "save_pdf": True,
    "save_png": True,
}

# Figure 1 configuration: Class-wise AP + Pareto Complexity Trade-off
FIG1_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_noncausal_ap_pareto",
    "figsize": (7.16, 2.75),
    "ap_metrics": [
        "AP_0spk",
        "AP_1spk",
        "AP_2spk",
        "AP_3spk",
        "AP_4spk",
        "mAP",
        "AP_OSD",
    ],
    "ap_labels": [
        r"$\mathrm{AP}_0$",
        r"$\mathrm{AP}_1$",
        r"$\mathrm{AP}_2$",
        r"$\mathrm{AP}_3$",
        r"$\mathrm{AP}_4$",
        r"$\mathrm{mAP}$",
        r"$\mathrm{AP}_{\mathrm{OSD}}$",
    ],
    "ap_ylim": (32.0, 103.5),
    "pareto_x": "params_m",  # Options: "params_m" or "gflops_per_sec"
    "pareto_y": "mAP_pct",   # Options: "mAP_pct", "AP_OSD_pct", "F1_pct"
    "pareto_ylim": (62.2, 70.2),
    # Custom annotation offsets (dx_pts, dy_pts, ha, va) keyed by model key for overlap-free labels
    "pareto_label_offsets": {
        "logmel": (7, -1, "left", "center"),
        "early_fur4": (0, -9, "center", "top"),
        "early_all28": (7, -1, "left", "center"),
        "film_fur4": (0, -9, "center", "top"),
        "film_all28": (0, 7, "center", "bottom"),
    },
}

# Figure 2 configuration: 1x5 Normalized Confusion Matrices
FIG2_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_noncausal_confmats",
    "models": list(ACTIVE_MODELS),
    "norm_mode": "row",       # Options: "row", "col", "f1_dice", "diff_vs_ref"
    "ref_model": "logmel",    # Used when norm_mode == "diff_vs_ref"
    "cmap": "Blues",
    "diff_cmap": "RdBu_r",
    "figsize": (7.16, 2.22),
    "cell_fontsize": 5.5,
    "show_counts_below_pct": False,
}

# Figure 3 configuration: Event Chattering + Detection Delays + Representative Timeline
FIG3_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_noncausal_events_timeline",
    "figsize": (7.16, 4.95),
    "event_subset": "overall",   # Options: "overall", "act", "deact"
    "delay_mode": "exact",       # Options: "exact", "dir"
    "delay_ylim_ms": (-1060.0, 1380.0),
    "timeline_recording_id": "EN2002a_Array1",
    "timeline_window_s": (511.0, 531.0),
    "timeline_models": ["logmel", "early_fur4", "film_all28"],
    "timeline_single_ch_mic": 0,
    "precache_recordings": ["EN2002a_Array1", "ES2004c_Array1"],
}

# Verified exact 5x5 integer confusion matrices extracted from completed test runs.
# Row = true speaker count (0..4), Col = predicted speaker count (0..4).
# Automatically verified against test_metrics_summary.csv (Accuracy, MAE, MSE).
VERIFIED_CONFUSION_MATRICES: dict[str, np.ndarray] = {
    "logmel": np.array(
        [
            [5244904, 842598, 22490, 816, 0],
            [1326778, 24091576, 937979, 27945, 258],
            [114382, 2670540, 2486880, 206573, 7985],
            [22735, 203630, 755494, 367950, 51623],
            [10229, 10406, 88516, 181730, 75903],
        ],
        dtype=np.int64,
    ),
    "early_fur4": np.array(
        [
            [672119, 87956, 3723, 53, 0],
            [251633, 2908319, 133475, 4448, 192],
            [25023, 283547, 341686, 33458, 2081],
            [3676, 23375, 75933, 62882, 9313],
            [700, 1242, 7820, 20145, 15941],
        ],
        dtype=np.int64,
    ),
    "early_all28": np.array(
        [
            [653924, 106498, 3218, 211, 0],
            [227576, 2934368, 130668, 5362, 93],
            [19382, 293260, 332890, 38073, 2190],
            [2715, 24330, 70808, 64260, 13066],
            [393, 1300, 6307, 16481, 21367],
        ],
        dtype=np.int64,
    ),
    "film_fur4": np.array(
        [
            [624810, 133498, 5329, 202, 12],
            [175623, 2940651, 174433, 6962, 398],
            [14431, 284536, 344186, 40413, 2229],
            [2793, 19681, 81541, 62096, 9068],
            [603, 939, 7019, 21303, 15984],
        ],
        dtype=np.int64,
    ),
    "film_all28": np.array(
        [
            [637379, 119756, 6512, 200, 4],
            [193743, 2889358, 207024, 7683, 259],
            [13835, 266859, 362061, 41162, 1878],
            [1484, 14962, 78653, 70186, 9894],
            [213, 609, 5201, 21512, 18313],
        ],
        dtype=np.int64,
    ),
}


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
            "savefig.pad_inches": 0.03,
        }
    )


def save_figure_outputs(
    fig: plt.Figure,
    stem: str,
    style_cfg: dict[str, Any] = STYLE_CONFIG,
) -> list[Path]:
    """Saves a figure as vector PDF (for LaTeX) and/or high-DPI PNG preview."""
    saved: list[Path] = []
    if style_cfg.get("save_pdf", True):
        PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = PAPER_FIGURES_DIR / f"{stem}.pdf"
        fig.savefig(pdf_path, format="pdf")
        saved.append(pdf_path)
    if style_cfg.get("save_png", True):
        PREVIEW_FIG_DIR.mkdir(parents=True, exist_ok=True)
        png_path = PREVIEW_FIG_DIR / f"{stem}.png"
        fig.savefig(png_path, format="png", dpi=int(style_cfg.get("preview_dpi", 300)))
        saved.append(png_path)
    return saved


#%% Cell 2: Read-Only Run Artifact Extraction, Verification & GPU Timeline Cache
def _safe_div(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray | float:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den != 0)


def _find_best_ckpt_in_run(run_dir: Path, last_ckpt_meta: dict[str, Any]) -> Path:
    """Resolves best checkpoint path locally even if run trained on another machine."""
    raw_best = str(last_ckpt_meta.get("best_model_path", ""))
    ckpt_dir = run_dir / "checkpoints"
    if raw_best:
        candidate = ckpt_dir / Path(raw_best).name
        if candidate.exists():
            return candidate
    candidates = sorted(
        p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt"
    )
    if not candidates:
        raise FileNotFoundError(f"No best checkpoint found in {ckpt_dir}")
    return candidates[0]


def load_run_metadata(spec: ModelSpec, recompute: bool = False) -> dict[str, Any]:
    """Loads summary CSV, system profile, checkpoint epochs, and event stats (with fast cache)."""
    run_dir = RUNS_BASE_DIR / spec.rel_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache_path = CACHE_DIR / f"meta_{spec.key}.json"
    delays_cache_path = CACHE_DIR / f"delays_{spec.key}.npz"
    trans_cache_path = CACHE_DIR / f"transitions_{spec.key}.csv"

    if (
        not recompute
        and meta_cache_path.exists()
        and delays_cache_path.exists()
        and trans_cache_path.exists()
    ):
        with open(meta_cache_path, encoding="utf-8") as fp:
            meta = json.load(fp)
        trans_cached = pd.read_csv(trans_cache_path)
        if (
            "exact_metrics" in meta
            and "abs_delay_std_ms" in meta
            and "delay_abs_std_exact_overall" in meta["exact_metrics"]
            and "dir_f1_pct" in trans_cached.columns
        ):
            with np.load(delays_cache_path) as dnp:
                if "exact_act_ms" in dnp.files and "exact_deact_ms" in dnp.files:
                    meta["delays_act_ms"] = dnp["act_ms"]
                    meta["delays_deact_ms"] = dnp["deact_ms"]
                    meta["exact_delays_act_ms"] = dnp["exact_act_ms"]
                    meta["exact_delays_deact_ms"] = dnp["exact_deact_ms"]
                    meta["trans_df"] = trans_cached
                    meta["spec"] = spec
                    meta["run_dir"] = Path(meta["run_dir"])
                    meta["best_ckpt_path"] = Path(meta["best_ckpt_path"])
                    return meta

    summary_df = pd.read_csv(run_dir / "test/results/test_metrics_summary.csv")
    row = summary_df.iloc[0].to_dict()

    with open(run_dir / "train/results/system_profile.json", encoding="utf-8") as fp:
        sys_prof = json.load(fp)
    comp = sys_prof["complexity"]
    caus = sys_prof["causality_and_latency"]

    wb_files = glob.glob(str(run_dir / "logging/wandb/run-*/files/wandb-summary.json"))
    if not wb_files:
        raise FileNotFoundError(f"No wandb-summary.json in {run_dir / 'logging/wandb'}")
    with open(wb_files[0], encoding="utf-8") as fp:
        wb_sum = json.load(fp)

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

    events_df = pd.read_csv(run_dir / "test/results/test_events.csv", low_memory=False)
    tp_ev = events_df[events_df["status"] == "TP"]
    tp_total = int(len(tp_ev))
    fp_total = int((events_df["status"] == "FP").sum())
    fn_total = int((events_df["status"] == "FN").sum())
    gt_total = tp_total + fn_total

    exact_events_path = run_dir / "test/results/test_events_exact.csv"
    if exact_events_path.is_file():
        exact_events_df = pd.read_csv(exact_events_path, low_memory=False)
        tp_ex_ev = exact_events_df[exact_events_df["status"] == "TP"]
        tp_ex = int(len(tp_ex_ev))
        fp_ex = int((exact_events_df["status"] == "FP").sum())
        fn_ex = int((exact_events_df["status"] == "FN").sum())
        exact_abs_delay_ms = (
            1000.0 * float(tp_ex_ev["delay_s"].astype(float).abs().mean())
            if tp_ex > 0
            else 0.0
        )
        exact_abs_delay_std_ms = (
            1000.0 * float(tp_ex_ev["delay_s"].astype(float).abs().std(ddof=0))
            if tp_ex > 0
            else 0.0
        )
        exact_summary = {
            "precision_exact_overall": tp_ex / (tp_ex + fp_ex + 1e-6),
            "recall_exact_overall": tp_ex / (tp_ex + fn_ex + 1e-6),
            "F1score_exact_overall": (
                2.0 * tp_ex / (2.0 * tp_ex + fp_ex + fn_ex + 1e-6)
            ),
            "delay_abs_mean_exact_overall": exact_abs_delay_ms / 1000.0,
            "delay_abs_std_exact_overall": exact_abs_delay_std_ms / 1000.0,
        }
    else:
        exact_summary, exact_events_df = recompute_exact_events_from_relative_df(
            events_df,
            past_tolerance_frames=100,
            future_tolerance_frames=100,
            frame_shift_s=0.01,
        )
        tp_ex = int((exact_events_df["status"] == "TP").sum())
        fp_ex = int((exact_events_df["status"] == "FP").sum())
        fn_ex = int((exact_events_df["status"] == "FN").sum())
    gt_ex = tp_ex + fn_ex

    delays_act_ms = (
        tp_ev.loc[tp_ev["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    delays_deact_ms = (
        tp_ev.loc[tp_ev["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    tp_ex_all = exact_events_df[exact_events_df["status"] == "TP"]
    exact_delays_act_ms = (
        tp_ex_all.loc[tp_ex_all["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    exact_delays_deact_ms = (
        tp_ex_all.loc[tp_ex_all["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    all_dir_delays_ms = np.concatenate([delays_act_ms, delays_deact_ms])
    abs_delay_std_ms = (
        float(np.std(np.abs(all_dir_delays_ms.astype(np.float64)), ddof=0))
        if len(all_dir_delays_ms) > 0
        else 0.0
    )

    trans_rows: list[dict[str, Any]] = []
    for step in TRANSITION_STEPS:
        # Direction-matched counts (legacy table approximation)
        tp_t = int(((events_df["status"] == "TP") & (events_df["true_step"] == step)).sum())
        fn_t = int(((events_df["status"] == "FN") & (events_df["true_step"] == step)).sum())
        tp_p = int(((events_df["status"] == "TP") & (events_df["pred_step"] == step)).sum())
        fp_p = int(((events_df["status"] == "FP") & (events_df["pred_step"] == step)).sum())
        dir_rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else float("nan")
        dir_prec = tp_p / (tp_p + fp_p) if (tp_p + fp_p) > 0 else float("nan")
        dir_f1 = (
            (2.0 * dir_prec * dir_rec / (dir_prec + dir_rec))
            if (dir_prec + dir_rec) > 0
            else float("nan")
        )

        # True exact-step counts (TP always has true_step == pred_step == step)
        ex_tp_s = int(
            ((exact_events_df["status"] == "TP") & (exact_events_df["true_step"] == step)).sum()
        )
        ex_fn_s = int(
            ((exact_events_df["status"] == "FN") & (exact_events_df["true_step"] == step)).sum()
        )
        ex_fp_s = int(
            ((exact_events_df["status"] == "FP") & (exact_events_df["pred_step"] == step)).sum()
        )
        ex_rec = ex_tp_s / (ex_tp_s + ex_fn_s) if (ex_tp_s + ex_fn_s) > 0 else float("nan")
        ex_prec = ex_tp_s / (ex_tp_s + ex_fp_s) if (ex_tp_s + ex_fp_s) > 0 else float("nan")
        ex_f1 = (
            (2.0 * ex_prec * ex_rec / (ex_prec + ex_rec))
            if (ex_prec + ex_rec) > 0
            else float("nan")
        )
        d_step = (
            exact_events_df.loc[
                (exact_events_df["status"] == "TP") & (exact_events_df["true_step"] == step),
                "delay_s",
            ]
            .astype(float)
            * 1000.0
        )
        trans_rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "step": step,
                "gt_count": ex_tp_s + ex_fn_s,
                "pred_count": ex_tp_s + ex_fp_s,
                "precision_pct": 100.0 * ex_prec,
                "recall_pct": 100.0 * ex_rec,
                "f1_pct": 100.0 * ex_f1,
                "dir_precision_pct": 100.0 * dir_prec,
                "dir_recall_pct": 100.0 * dir_rec,
                "dir_f1_pct": 100.0 * dir_f1,
                "mean_delay_ms": float(d_step.mean()) if len(d_step) else float("nan"),
                "abs_delay_ms": float(d_step.abs().mean()) if len(d_step) else float("nan"),
            }
        )
    trans_df = pd.DataFrame(trans_rows)

    json_payload = {
        "key": spec.key,
        "run_dir": str(run_dir),
        "best_ckpt_path": str(best_ckpt_path),
        "metrics": row,
        "exact_metrics": exact_summary,
        "complexity": comp,
        "causality": caus,
        "wandb": {k: v for k, v in wb_sum.items() if isinstance(v, (int, float, str, bool))},
        "best_epoch": best_epoch_0idx + 1,
        "stopped_epoch": stopped_epoch_0idx + 1,
        "best_val_loss": best_val_loss,
        "test_loss": float(wb_sum.get("test/loss", float("nan"))),
        "tp_events": tp_total,
        "fp_events": fp_total,
        "fn_events": fn_total,
        "gt_events": gt_total,
        "fp_to_gt_ratio": fp_total / gt_total if gt_total > 0 else float("nan"),
        "abs_delay_std_ms": abs_delay_std_ms,
        "tp_exact_events": tp_ex,
        "fp_exact_events": fp_ex,
        "fn_exact_events": fn_ex,
        "gt_exact_events": gt_ex,
        "exact_fp_to_gt_ratio": fp_ex / gt_ex if gt_ex > 0 else float("nan"),
    }
    with open(meta_cache_path, "w", encoding="utf-8") as fp:
        json.dump(json_payload, fp, indent=2)
    np.savez(
        delays_cache_path,
        act_ms=delays_act_ms,
        deact_ms=delays_deact_ms,
        exact_act_ms=exact_delays_act_ms,
        exact_deact_ms=exact_delays_deact_ms,
    )
    trans_df.to_csv(trans_cache_path, index=False)

    return {
        **json_payload,
        "spec": spec,
        "run_dir": run_dir,
        "best_ckpt_path": best_ckpt_path,
        "delays_act_ms": delays_act_ms,
        "delays_deact_ms": delays_deact_ms,
        "exact_delays_act_ms": exact_delays_act_ms,
        "exact_delays_deact_ms": exact_delays_deact_ms,
        "trans_df": trans_df,
    }


def verify_cm_against_summary(cm: np.ndarray, summary_row: dict[str, Any], name: str) -> None:
    """Asserts that raw 5x5 confusion matrix matches Accuracy, MAE, and MSE in CSV."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    idx = np.arange(cm.shape[0], dtype=np.float64)
    abs_diff = np.abs(idx[None, :] - idx[:, None])
    sq_diff = abs_diff ** 2

    cm_acc = float(np.diag(cm_f).sum() / total)
    cm_mae = float(np.sum(abs_diff * cm_f) / total)
    cm_mse = float(np.sum(sq_diff * cm_f) / total)

    for metric_name, cm_val, csv_key in [
        ("Accuracy", cm_acc, "Accuracy"),
        ("MAE", cm_mae, "MAE"),
        ("MSE", cm_mse, "MSE"),
    ]:
        csv_val = float(summary_row[csv_key])
        diff = abs(cm_val - csv_val)
        if diff > 1e-6:
            raise AssertionError(
                f"[{name}] {metric_name} mismatch between CM ({cm_val:.7f}) "
                f"and CSV ({csv_val:.7f}), diff={diff:.2e}"
            )


def compute_cm_derived_metrics(cm: np.ndarray) -> dict[str, Any]:
    """Computes balanced accuracy, macro-F1, recall/precision vectors, and Cohen's kappa."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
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


def _select_device(requested_gpu: int | None = 1) -> torch.device:
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        idx = 0 if requested_gpu is None else min(requested_gpu, torch.cuda.device_count() - 1)
        return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def _load_osc_module_from_run(
    run_info: dict[str, Any], device: torch.device
) -> tuple[Any, Any]:
    """Instantiates OSCmodule & OmegaConf from saved Hydra config and best checkpoint."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg_path = run_info["run_dir"] / "logging/.hydra/config.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg.paths.root_dir = str(PROJECT_ROOT)
    cfg.paths.data_dir = str(PROJECT_ROOT / "data")
    cfg.dataset.data_dir = str(PROJECT_ROOT / "data")
    cfg.dataset.raw_data_dir = str(PROJECT_ROOT / "data/databases/ami")
    cfg.model.compute_complexity_metrics = False
    cfg.model.check_causality = False

    osc_model = instantiate(cfg.model)
    ckpt = torch.load(run_info["best_ckpt_path"], map_location="cpu", weights_only=False)
    osc_model.load_state_dict(ckpt["state_dict"], strict=True)
    osc_model.eval()
    osc_model.to(device)
    return osc_model, cfg


def recompute_confusion_matrices_from_checkpoints(
    run_infos: dict[str, dict[str, Any]],
    model_keys: list[str],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Optional full AMI test evaluation from checkpoints to extract raw 5x5 counts."""
    from torch.utils.data import DataLoader
    from muse_toolbox.data.components.collate import raw_audio_collate_fn
    from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset

    results: dict[str, np.ndarray] = {}
    for key in model_keys:
        info = run_infos[key]
        print(f"[GPU ConfMat] Running full AMI test evaluation for {key}...")
        osc_model, cfg = _load_osc_module_from_run(info, device)
        is_single = osc_model.is_single_channel_system
        test_dir = PROJECT_ROOT / "data/datasets/ami/test"
        allowed_8ch = sorted(
            p.name[: -len("_audio.npy")]
            for p in test_dir.glob("*_audio.npy")
            if np.load(p, mmap_mode="r").shape[0] == 8
        )
        ds = DynamicChunkDataset(
            data_dir=test_dir,
            split="test",
            chunk_length_s=float(cfg.dataset.chunk_length_s),
            min_context_s=float(cfg.dataset.min_context_s),
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=int(cfg.transform.sampling_frequency),
            transform=osc_model.transform,
            eval_chunk_length_s=float(cfg.dataset.eval_chunk_length_s),
            eval_min_context_s=float(cfg.dataset.eval_min_context_s),
            allowed_keys=allowed_8ch,
            single_channel_expansion=is_single,
            seed=int(cfg.dataset.seed),
            include_sad_tensors=False,
        )

        dl = DataLoader(ds, batch_size=16, num_workers=4, shuffle=False, collate_fn=raw_audio_collate_fn)
        cm = np.zeros((5, 5), dtype=np.int64)
        osc_model.on_test_epoch_start()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.no_grad()
        )
        with torch.no_grad(), amp_ctx:
            for batch in dl:
                batch_dev = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                processed = osc_model(batch_dev)
                ests, tgts, _ = osc_model._prepare_eval_estimates_and_targets(processed, "test")
                for est_i, tgt_i in zip(ests, tgts):
                    pred_i = torch.argmax(est_i, dim=-1).reshape(-1).cpu().numpy()
                    true_i = tgt_i.reshape(-1).cpu().numpy()
                    flat = 5 * true_i + pred_i
                    cm += np.bincount(flat, minlength=25).reshape(5, 5)
        osc_model.on_test_epoch_end()
        verify_cm_against_summary(cm, info["metrics"], key)
        results[key] = cm
    return results


def get_or_load_confusion_matrices(
    run_infos: dict[str, dict[str, Any]],
    recompute: bool = False,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Loads cached 5x5 confusion matrices and verifies every matrix against CSVs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "confusion_matrices.npz"

    cms: dict[str, np.ndarray] = {}
    if cache_path.exists() and not recompute:
        with np.load(cache_path) as data:
            for k in data.files:
                cms[k] = data[k].astype(np.int64)

    missing_keys = [k for k in ACTIVE_MODELS if k not in cms]
    if missing_keys or recompute:
        if not recompute:
            # Seed any known verified matrices first
            for k in list(missing_keys):
                if k in VERIFIED_CONFUSION_MATRICES:
                    cms[k] = VERIFIED_CONFUSION_MATRICES[k].astype(np.int64)
                    missing_keys.remove(k)
        else:
            missing_keys = list(ACTIVE_MODELS)

        if missing_keys:
            dev = device if device is not None else _select_device(1)
            recomputed = recompute_confusion_matrices_from_checkpoints(
                run_infos, missing_keys, dev
            )
            cms.update(recomputed)

    for k in ACTIVE_MODELS:
        verify_cm_against_summary(cms[k], run_infos[k]["metrics"], k)

    np.savez(cache_path, **{k: cms[k] for k in ACTIVE_MODELS})
    return cms


def extract_stitched_recording_timeline(
    run_info: dict[str, Any],
    recording_id: str,
    single_ch_mic: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Runs exact eval-mode stitched inference on one continuous AMI test recording."""
    from torch.utils.data import DataLoader
    from muse_toolbox.data.components.collate import raw_audio_collate_fn
    from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset

    osc_model, cfg = _load_osc_module_from_run(run_info, device)
    is_single = osc_model.is_single_channel_system
    target_rec_id = f"{recording_id}_ch{single_ch_mic}" if is_single else recording_id

    ds = DynamicChunkDataset(
        data_dir=PROJECT_ROOT / "data/datasets/ami/test",
        split="test",
        chunk_length_s=float(cfg.dataset.chunk_length_s),
        min_context_s=float(cfg.dataset.min_context_s),
        train_items_per_epoch=None,
        augmentation={"enabled": False},
        fs=int(cfg.transform.sampling_frequency),
        transform=osc_model.transform,
        eval_chunk_length_s=float(cfg.dataset.eval_chunk_length_s),
        eval_min_context_s=float(cfg.dataset.eval_min_context_s),
        allowed_keys=[recording_id],
        single_channel_expansion=is_single,
        seed=int(cfg.dataset.seed),
        include_sad_tensors=False,
    )
    keep_idx = [
        idx for idx, rid in enumerate(ds._grid_rec_id_override) if rid == target_rec_id
    ]
    if not keep_idx:
        raise RuntimeError(f"No chunks matched recording '{target_rec_id}'")
    ds.grid = [ds.grid[idx] for idx in keep_idx]
    ds._grid_mic_override = [ds._grid_mic_override[idx] for idx in keep_idx]
    ds._grid_rec_id_override = [ds._grid_rec_id_override[idx] for idx in keep_idx]

    dl = DataLoader(ds, batch_size=16, num_workers=2, shuffle=False, collate_fn=raw_audio_collate_fn)
    prob_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []

    osc_model.on_test_epoch_start()
    use_cuda_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in dl:
            batch_dev = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            if use_cuda_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    processed = osc_model(batch_dev)
            else:
                processed = osc_model(batch_dev)
            ests, tgts, _ = osc_model._prepare_eval_estimates_and_targets(processed, "test")
            for est_i, tgt_i in zip(ests, tgts):
                probs_i = torch.softmax(est_i.float(), dim=-1).cpu().numpy().astype(np.float32)
                prob_chunks.append(probs_i)
                tgt_chunks.append(tgt_i.cpu().numpy().astype(np.int16))
    osc_model.on_test_epoch_end()

    probs = np.concatenate(prob_chunks, axis=0)
    targets = np.concatenate(tgt_chunks, axis=0)
    preds = np.argmax(probs, axis=-1).astype(np.int16)

    # Cross-check extracted transitions count against saved test_events.csv
    ev_df = pd.read_csv(run_info["run_dir"] / "test/results/test_events.csv", low_memory=False)
    csv_sub = ev_df[ev_df["recording_id"] == target_rec_id]
    csv_gt_events = int(csv_sub["status"].isin(["TP", "FN"]).sum())
    gt_unit_steps = int(np.sum(np.abs(np.diff(targets, prepend=targets[:1]))))
    if csv_gt_events > 0 and gt_unit_steps != csv_gt_events:
        raise AssertionError(
            f"Timeline target mismatch on {target_rec_id}: computed {gt_unit_steps} "
            f"GT unit events vs {csv_gt_events} in test_events.csv"
        )
    csv_pred_events = int(csv_sub["status"].isin(["TP", "FP"]).sum())
    pred_unit_steps = int(np.sum(np.abs(np.diff(preds, prepend=preds[:1]))))
    print(
        f"  [Timeline] {run_info['key']:11s} ({target_rec_id}): "
        f"{len(targets)} frames | GT steps={gt_unit_steps} (CSV={csv_gt_events}) | "
        f"Pred steps={pred_unit_steps} (CSV={csv_pred_events})"
    )

    return {"probs": probs, "preds": preds, "targets": targets}


def get_or_load_timelines(
    run_infos: dict[str, dict[str, Any]],
    recording_id: str,
    model_keys: list[str],
    single_ch_mic: int = 0,
    recompute: bool = False,
    device: torch.device | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Loads or builds cached stitched recording timelines (`probs`, `preds`, `targets`)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "stitched_timelines.npz"

    cached: dict[str, np.ndarray] = {}
    if cache_path.exists():
        with np.load(cache_path) as data:
            for k in data.files:
                cached[k] = data[k]

    need_keys = [
        mk for mk in model_keys
        if recompute or f"{recording_id}__{mk}__preds" not in cached
    ]
    if need_keys:
        dev = device if device is not None else _select_device(1)
        print(f"Extracting stitched timeline '{recording_id}' on {dev} for {need_keys}...")
        for mk in need_keys:
            res = extract_stitched_recording_timeline(
                run_infos[mk],
                recording_id=recording_id,
                single_ch_mic=single_ch_mic,
                device=dev,
            )
            cached[f"{recording_id}__{mk}__probs"] = res["probs"]
            cached[f"{recording_id}__{mk}__preds"] = res["preds"]
            cached[f"{recording_id}__{mk}__targets"] = res["targets"]
        np.savez(cache_path, **cached)

    return {
        mk: {
            "probs": cached[f"{recording_id}__{mk}__probs"],
            "preds": cached[f"{recording_id}__{mk}__preds"],
            "targets": cached[f"{recording_id}__{mk}__targets"],
        }
        for mk in model_keys
    }


#%% Cell 3: Tabular Aggregations & LaTeX Export
def build_benchmark_dataframe(
    run_infos: dict[str, dict[str, Any]],
    cms: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Combines complexity, AP, frame counting, and event metrics across models."""
    rows: list[dict[str, Any]] = []
    for key in ACTIVE_MODELS:
        info = run_infos[key]
        spec = info["spec"]
        m = info["metrics"]
        ex_m = info["exact_metrics"]
        c = info["complexity"]
        cm_d = compute_cm_derived_metrics(cms[key])

        rows.append(
            {
                "key": key,
                "label": spec.label,
                "pairs": spec.num_pairs,
                "d_spec": spec.d_spec,
                "d_spat": spec.d_spat,
                "params_m": float(c["total_params"]) / 1e6,
                "gflops_per_sec": float(c["gflops_per_sec"]),
                "train_vram_gb": float(c["gpu_train_peak_alloc_mb"]) / 1024.0,
                "AP_0spk_pct": 100.0 * float(m["AP_0spk"]),
                "AP_1spk_pct": 100.0 * float(m["AP_1spk"]),
                "AP_2spk_pct": 100.0 * float(m["AP_2spk"]),
                "AP_3spk_pct": 100.0 * float(m["AP_3spk"]),
                "AP_4spk_pct": 100.0 * float(m["AP_4spk"]),
                "mAP_pct": 100.0 * float(m["mAP"]),
                "AP_VAD_pct": 100.0 * float(m["AP_VAD"]),
                "AP_OSD_pct": 100.0 * float(m["AP_OSD"]),
                "Accuracy_pct": 100.0 * float(m["Accuracy"]),
                "Balanced_Acc_pct": cm_d["balanced_acc_pct"],
                "Macro_F1_pct": cm_d["macro_f1_pct"],
                "Cohen_Kappa": cm_d["cohen_kappa"],
                "MAE": float(m["MAE"]),
                "MSE": float(m["MSE"]),
                "Event_P_pct": 100.0 * float(m["precision_overall"]),
                "Event_R_pct": 100.0 * float(m["recall_overall"]),
                "Event_F1_pct": 100.0 * float(m["F1score_overall"]),
                "Exact_Event_P_pct": 100.0 * float(ex_m["precision_exact_overall"]),
                "Exact_Event_R_pct": 100.0 * float(ex_m["recall_exact_overall"]),
                "Exact_Event_F1_pct": 100.0 * float(ex_m["F1score_exact_overall"]),
                "Exact_Abs_Delay_ms": 1000.0 * float(ex_m["delay_abs_mean_exact_overall"]),
                "Exact_Abs_Delay_std_ms": 1000.0 * float(ex_m["delay_abs_std_exact_overall"]),
                "Event_P_act_pct": 100.0 * float(m["precision_act"]),
                "Event_R_act_pct": 100.0 * float(m["recall_act"]),
                "Event_F1_act_pct": 100.0 * float(m["F1score_act"]),
                "Event_P_deact_pct": 100.0 * float(m["precision_deact"]),
                "Event_R_deact_pct": 100.0 * float(m["recall_deact"]),
                "Event_F1_deact_pct": 100.0 * float(m["F1score_deact"]),
                "Abs_Delay_ms": 1000.0 * float(m["delay_abs_mean_overall"]),
                "Abs_Delay_std_ms": float(info["abs_delay_std_ms"]),
                "Mean_Delay_act_ms": 1000.0 * float(m["delay_mean_act"]),
                "Mean_Delay_deact_ms": 1000.0 * float(m["delay_mean_deact"]),
                "IQR_Delay_act_ms": 1000.0 * float(m["delay_iqr_act"]),
                "IQR_Delay_deact_ms": 1000.0 * float(m["delay_iqr_deact"]),
                "best_epoch": info["best_epoch"],
                "stopped_epoch": info["stopped_epoch"],
                "best_val_loss": info["best_val_loss"],
                "test_loss": info["test_loss"],
                "tp_events": info["tp_events"],
                "fp_events": info["fp_events"],
                "fn_events": info["fn_events"],
                "gt_events": info["gt_events"],
                "fp_to_gt_ratio": info["fp_to_gt_ratio"],
                "exact_fp_to_gt_ratio": info["exact_fp_to_gt_ratio"],
            }
        )
    return pd.DataFrame(rows)


def compute_transition_stratified_dataframe(
    run_infos: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Concatenates cached transition-stratified event tracking statistics."""
    return pd.concat(
        [run_infos[key]["trans_df"] for key in ACTIVE_MODELS],
        axis=0,
        ignore_index=True,
    )


def export_tables(
    bench_df: pd.DataFrame,
    trans_df: pd.DataFrame,
) -> None:
    """Writes CSV summaries and ready-to-paste LaTeX snippet tables to TABLES_DIR."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    bench_df.to_csv(TABLES_DIR / "benchmark_summary.csv", index=False)
    trans_df.to_csv(TABLES_DIR / "convergence_and_transitions.csv", index=False)

    # Helper to bold best value cleanly
    def _fmt(val: float, best_val: float, decimals: int = 1, lower_better: bool = False) -> str:
        s = f"{val:.{decimals}f}"
        is_best = np.isclose(val, best_val, atol=10 ** (-decimals - 1))
        return rf"\textbf{{{s}}}" if is_best else s

    best_map = bench_df["mAP_pct"].max()
    best_ap = {k: bench_df[f"AP_{k}spk_pct"].max() for k in range(5)}
    best_vad = bench_df["AP_VAD_pct"].max()
    best_osd = bench_df["AP_OSD_pct"].max()
    best_acc = bench_df["Accuracy_pct"].max()
    best_bacc = bench_df["Balanced_Acc_pct"].max()
    best_mae = bench_df["MAE"].min()
    best_p = bench_df["Event_P_pct"].max()
    best_r = bench_df["Event_R_pct"].max()
    best_f1 = bench_df["Event_F1_pct"].max()
    best_del = bench_df["Abs_Delay_ms"].min()

    t1_lines = [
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
    for _, r in bench_df.iterrows():
        spec = MODEL_SPECS[r["key"]]
        prf = (
            f"{_fmt(r['Event_P_pct'], best_p)} / "
            f"{_fmt(r['Event_R_pct'], best_r)} / "
            f"{_fmt(r['Event_F1_pct'], best_f1)}"
        )
        t1_lines.append(
            f"{spec.table_label} & {spec.pairs_label} & {r['params_m']:.2f} & {r['gflops_per_sec']:.3f} & "
            f"{_fmt(r['AP_0spk_pct'], best_ap[0])} & {_fmt(r['AP_1spk_pct'], best_ap[1])} & "
            f"{_fmt(r['AP_2spk_pct'], best_ap[2])} & {_fmt(r['AP_3spk_pct'], best_ap[3])} & "
            f"{_fmt(r['AP_4spk_pct'], best_ap[4])} & {_fmt(r['mAP_pct'], best_map)} & "
            f"{_fmt(r['AP_VAD_pct'], best_vad)} & {_fmt(r['AP_OSD_pct'], best_osd)} & "
            f"{_fmt(r['Accuracy_pct'], best_acc)} & {_fmt(r['Balanced_Acc_pct'], best_bacc)} & "
            f"{_fmt(r['MAE'], best_mae, 3, lower_better=True)} & {prf} & "
            f"{_fmt(r['Abs_Delay_ms'], best_del, 0, lower_better=True)}$\\pm${r['Abs_Delay_std_ms']:.0f} \\\\"
        )
    t1_lines.append(r"\midrule")
    for ref in CORNELL_2022_REFERENCES:
        def _ref_cell(v: float, dec: int = 1) -> str:
            return "--" if np.isnan(v) else f"{v:.{dec}f}"
        t1_lines.append(
            f"{ref['label']} & {ref['pairs']} & -- & -- & "
            f"{_ref_cell(ref['AP_0spk'])} & {_ref_cell(ref['AP_1spk'])} & "
            f"{_ref_cell(ref['AP_2spk'])} & {_ref_cell(ref['AP_3spk'])} & "
            f"{_ref_cell(ref['AP_4spk'], 2)} & {_ref_cell(ref['mAP'])} & "
            f"{_ref_cell(ref['AP_VAD'])} & {_ref_cell(ref['AP_OSD'])} & "
            r"-- & -- & -- & -- & -- \\"
        )
    t1_lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table1_benchmark.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Table 2 snippet
    best_ex_p = bench_df["Exact_Event_P_pct"].max()
    best_ex_r = bench_df["Exact_Event_R_pct"].max()
    best_ex_f1 = bench_df["Exact_Event_F1_pct"].max()
    best_ex_del = bench_df["Exact_Abs_Delay_ms"].min()
    t2_lines = [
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
    for _, r in bench_df.iterrows():
        key = r["key"]
        spec = MODEL_SPECS[key]
        sub = trans_df[trans_df["key"] == key].set_index("step")
        pair_cells = [
            f"{sub.loc[a, 'f1_pct']:.1f} / {sub.loc[d, 'f1_pct']:.1f}"
            for a, d, _ in TRANSITION_PAIRS
        ]
        ex_prf = (
            f"{_fmt(r['Exact_Event_P_pct'], best_ex_p)} / "
            f"{_fmt(r['Exact_Event_R_pct'], best_ex_r)} / "
            f"{_fmt(r['Exact_Event_F1_pct'], best_ex_f1)}"
        )
        ex_del = (
            f"{_fmt(r['Exact_Abs_Delay_ms'], best_ex_del, 0, lower_better=True)}"
            f"$\\pm${r['Exact_Abs_Delay_std_ms']:.0f}"
        )
        t2_lines.append(
            f"{spec.table_label} & {int(r['best_epoch'])} / {int(r['stopped_epoch'])} & "
            f"{r['train_vram_gb']:.2f} & {r['best_val_loss']:.4f} & {r['test_loss']:.4f} & "
            f"{r['fp_to_gt_ratio']:.2f} / {r['exact_fp_to_gt_ratio']:.2f}$\\times$ & {ex_prf} & {ex_del} & "
            + " & ".join(pair_cells)
            + r" \\"
        )
    t2_lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table2_diagnostics.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")


#%% Cell 4: Figure 1 — Threshold-Free AP Breakdown & Complexity Pareto Trade-Off
def plot_ap_and_pareto(
    bench_df: pd.DataFrame,
    cfg: dict[str, Any] = FIG1_CONFIG,
) -> plt.Figure:
    """Plots (a) per-class + aggregate AP bars and (b) Complexity vs. mAP Pareto curve."""
    apply_publication_style()
    fig, (ax_ap, ax_par) = plt.subplots(
        1,
        2,
        figsize=cfg["figsize"],
        gridspec_kw={"width_ratios": [1.58, 1.0], "wspace": 0.24},
    )

    df = bench_df.set_index("key").loc[ACTIVE_MODELS].reset_index()
    n_models = len(df)
    ap_cols = [f"{m}_pct" for m in cfg["ap_metrics"]]
    x_pos = np.arange(len(ap_cols), dtype=np.float64)
    # Add visual separation before summary columns (mAP, AP_OSD)
    x_pos[-2:] += 0.32
    bar_w = 0.78 / n_models

    for i, row in df.iterrows():
        spec = MODEL_SPECS[row["key"]]
        offsets = x_pos + (i - (n_models - 1) / 2.0) * bar_w
        vals = [float(row[c]) for c in ap_cols]
        ax_ap.bar(
            offsets,
            vals,
            width=bar_w * 0.92,
            color=spec.color,
            edgecolor="white",
            linewidth=0.35,
            label=spec.label,
            zorder=3,
        )

    sep_x = 0.5 * (x_pos[4] + x_pos[5])
    ax_ap.axvline(sep_x, color="#666666", linestyle="--", linewidth=0.8, zorder=2)
    ax_ap.set_xticks(x_pos)
    ax_ap.set_xticklabels(cfg["ap_labels"])
    ax_ap.set_ylim(*cfg["ap_ylim"])
    ax_ap.set_ylabel("Average Precision [%]")
    ax_ap.set_title("(a) Speaker-Count & Aggregate AP")
    ax_ap.grid(axis="y", zorder=0)
    ax_ap.spines["top"].set_visible(False)
    ax_ap.spines["right"].set_visible(False)

    # Panel (b): Complexity vs. Performance Pareto Trade-Off
    x_col = cfg["pareto_x"]
    y_col = cfg["pareto_y"]

    # Connect P=4 -> P=28 pairs within each fusion family to illustrate scaling slopes
    df_idx = df.set_index("key")
    for fam_keys, ls in [(["early_fur4", "early_all28"], "-"), (["film_fur4", "film_all28"], "--")]:
        if all(k in df_idx.index for k in fam_keys):
            xs = [float(df_idx.loc[k, x_col]) for k in fam_keys]
            ys = [float(df_idx.loc[k, y_col]) for k in fam_keys]
            ax_par.plot(
                xs,
                ys,
                linestyle=ls,
                color="#888888",
                linewidth=1.0,
                alpha=0.85,
                zorder=2,
            )

    for _, row in df.iterrows():
        k = row["key"]
        spec = MODEL_SPECS[k]
        xv = float(row[x_col])
        yv = float(row[y_col])
        ax_par.scatter(
            xv,
            yv,
            s=46,
            color=spec.color,
            marker=spec.marker,
            edgecolor="black",
            linewidth=0.55,
            zorder=4,
        )
        dx, dy, ha, va = cfg["pareto_label_offsets"].get(k, (5, 4, "left", "bottom"))
        annot_txt = (
            f"{spec.short_label}\n"
            f"({row['gflops_per_sec']:.2f} GF/s, F1 {row['Event_F1_pct']:.1f}%)"
        )
        ax_par.annotate(
            annot_txt,
            xy=(xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=STYLE_CONFIG["annot_fontsize"] - 0.3,
            color="#222222",
            linespacing=1.08,
        )

    ax_par.set_xscale("log")
    ax_par.set_xlim(2.5, 2400.0)
    ax_par.set_xticks([5, 15, 70, 500])
    ax_par.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_par.set_ylim(*cfg["pareto_ylim"])
    ax_par.set_xlabel("Trainable Parameters [M] (log scale)")
    ax_par.set_ylabel("Macro-AP (mAP) [%]")
    ax_par.set_title("(b) Complexity–Accuracy Pareto")
    ax_par.grid(True, which="major", zorder=0)
    ax_par.spines["top"].set_visible(False)
    ax_par.spines["right"].set_visible(False)

    # Shared figure-level legend cleanly placed above both panels
    handles, labels = ax_ap.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(handles),
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
    )
    return fig


#%% Cell 5: Figure 2 — Row-Normalized Confusion Matrices (1x5 Panel)
def plot_confusion_matrix_grid(
    cms: dict[str, np.ndarray],
    cfg: dict[str, Any] = FIG2_CONFIG,
) -> plt.Figure:
    """Plots a horizontal grid of normalized 5x5 confusion matrices across models."""
    apply_publication_style()
    models = cfg["models"]
    norm_mode = cfg["norm_mode"]
    n_models = len(models)

    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=cfg["figsize"],
        sharey=True,
        gridspec_kw={"wspace": 0.06},
    )
    if n_models == 1:
        axes = [axes]

    ref_cm = cms[cfg["ref_model"]]
    ref_d = compute_cm_derived_metrics(ref_cm)

    def _transform_mat(cm: np.ndarray) -> tuple[np.ndarray, float, float, str]:
        cm_f = cm.astype(np.float64)
        row_s = cm_f.sum(axis=1, keepdims=True)
        col_s = cm_f.sum(axis=0, keepdims=True)
        if norm_mode == "row":
            return 100.0 * _safe_div(cm_f, row_s), 0.0, 100.0, cfg["cmap"]
        if norm_mode == "col":
            return 100.0 * _safe_div(cm_f, col_s), 0.0, 100.0, cfg["cmap"]
        if norm_mode == "f1_dice":
            return 100.0 * _safe_div(2.0 * cm_f, row_s + col_s), 0.0, 100.0, cfg["cmap"]
        if norm_mode == "diff_vs_ref":
            mat_t = 100.0 * _safe_div(cm_f, row_s)
            ref_f = ref_cm.astype(np.float64)
            mat_r = 100.0 * _safe_div(ref_f, ref_f.sum(axis=1, keepdims=True))
            diff = mat_t - mat_r
            return diff, -15.0, 15.0, cfg["diff_cmap"]
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}")

    last_im = None
    for idx, (ax, key) in enumerate(zip(axes, models)):
        cm = cms[key]
        d = compute_cm_derived_metrics(cm)
        mat, vmin, vmax, cmap = _transform_mat(cm)
        last_im = ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)

        spec = MODEL_SPECS[key]
        ax.set_title(
            f"{spec.short_label}\nAcc {d['accuracy_pct']:.1f}% | Bal {d['balanced_acc_pct']:.1f}%",
            fontsize=6.1,
            linespacing=1.15,
            pad=4,
        )
        ax.set_xticks(range(5))
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_xlabel("Predicted $K$")
        ax.set_yticks(range(5))
        if idx == 0:
            ax.set_yticklabels(
                [f"{k} ({p:.1f}%)" for k, p in zip(CLASS_LABELS, d["true_dist_pct"])]
            )
            ax.set_ylabel("True $K$ (Share)")
        else:
            ax.tick_params(axis="y", length=2)

        for r_i in range(5):
            for c_i in range(5):
                val = mat[r_i, c_i]
                if norm_mode == "diff_vs_ref":
                    txt = f"{val:+.1f}"
                    t_color = "white" if abs(val) > 0.55 * vmax else "black"
                else:
                    txt = f"{val:.1f}"
                    t_color = "white" if val > 55.0 else "black"
                ax.text(
                    c_i,
                    r_i,
                    txt,
                    ha="center",
                    va="center",
                    color=t_color,
                    fontsize=cfg["cell_fontsize"],
                    fontweight="bold" if r_i == c_i else "normal",
                )

    cbar = fig.colorbar(last_im, ax=axes, fraction=0.012, pad=0.015)
    cbar_lbl = (
        f"Delta Recall vs. {MODEL_SPECS[cfg['ref_model']].short_label} [pp]"
        if norm_mode == "diff_vs_ref"
        else ("Row-Norm. Recall [%]" if norm_mode == "row" else f"{norm_mode} [%]")
    )
    cbar.set_label(cbar_lbl, fontsize=STYLE_CONFIG["label_fontsize"] - 0.5)
    return fig


#%% Cell 6: Figure 3 — Event Tracking Chattering, Delays & Stitched Timeline
def plot_events_and_timeline(
    bench_df: pd.DataFrame,
    run_infos: dict[str, dict[str, Any]],
    timelines: dict[str, dict[str, np.ndarray]],
    cfg: dict[str, Any] = FIG3_CONFIG,
) -> plt.Figure:
    """Plots (a) Event P/R/F1 & FP/GT chattering, (b) delays, and (c) 20 s timeline."""
    apply_publication_style()
    fig = plt.figure(figsize=cfg["figsize"])
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 1.42],
        hspace=0.44,
    )
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)
    ax_prf = fig.add_subplot(top_gs[0])
    ax_del = fig.add_subplot(top_gs[1])

    df = bench_df.set_index("key").loc[ACTIVE_MODELS].reset_index()
    x = np.arange(len(df), dtype=np.float64)
    bw = 0.25

    # Panel (a): Event Precision, Recall, F1 + FP/GT Ratio
    bars_spec = [
        ("Event_P_pct", "Precision", "#4E79A7"),
        ("Event_R_pct", "Recall", "#59A14F"),
        ("Event_F1_pct", "F1 Score", "#E15759"),
    ]
    for idx, (col, lbl, col_hex) in enumerate(bars_spec):
        ax_prf.bar(
            x + (idx - 1.0) * bw,
            df[col].to_numpy(),
            width=bw * 0.9,
            color=col_hex,
            edgecolor="white",
            linewidth=0.35,
            label=lbl,
            zorder=3,
        )
    for i, row in df.iterrows():
        top_y = max(row["Event_P_pct"], row["Event_R_pct"], row["Event_F1_pct"])
        ax_prf.text(
            x[i],
            top_y + 1.8,
            f"FP/GT\n{row['fp_to_gt_ratio']:.2f}x",
            ha="center",
            va="bottom",
            fontsize=STYLE_CONFIG["annot_fontsize"] - 0.5,
            color="#333333",
            linespacing=0.95,
        )

    ax_prf.set_xticks(x)
    ax_prf.set_xticklabels([MODEL_SPECS[k].short_label for k in df["key"]], rotation=15, ha="right")
    ax_prf.set_ylim(0.0, 121.0)
    ax_prf.set_ylabel("Event Metric [%]")
    ax_prf.set_title("(a) Event Tracking & Boundary Chattering")
    ax_prf.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=3,
        handlelength=1.1,
        columnspacing=0.9,
        fontsize=STYLE_CONFIG["legend_fontsize"] - 0.3,
    )
    ax_prf.grid(axis="y", zorder=0)
    ax_prf.spines["top"].set_visible(False)
    ax_prf.spines["right"].set_visible(False)

    # Panel (b): Signed Detection Delays (Split Violins: Exact-Step Activations vs Deactivations)
    use_exact = str(cfg.get("delay_mode", "exact")) == "exact"
    act_key = "exact_delays_act_ms" if use_exact else "delays_act_ms"
    deact_key = "exact_delays_deact_ms" if use_exact else "delays_deact_ms"
    act_data: list[np.ndarray] = []
    deact_data: list[np.ndarray] = []
    lo_ms, hi_ms = cfg["delay_ylim_ms"]

    for key in df["key"]:
        act_data.append(run_infos[key][act_key])
        deact_data.append(run_infos[key][deact_key])

    vp_act = ax_del.violinplot(
        act_data,
        positions=x,
        widths=0.80,
        side="low",
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.18,
    )
    vp_deact = ax_del.violinplot(
        deact_data,
        positions=x,
        widths=0.80,
        side="high",
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.18,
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

    # Embedded IQR bars (Q25-Q75) and medians inside each half-violin
    iqr_dx = 0.065
    for idx_m, (a_arr, d_arr) in enumerate(zip(act_data, deact_data)):
        if len(a_arr) > 0:
            q25, med, q75 = np.percentile(a_arr, [25.0, 50.0, 75.0])
            ax_del.plot(
                [x[idx_m] - iqr_dx, x[idx_m] - iqr_dx],
                [q25, q75],
                color="#1F4E78",
                linewidth=1.55,
                solid_capstyle="round",
                zorder=4,
            )
            ax_del.scatter(
                [x[idx_m] - iqr_dx],
                [med],
                s=11.0,
                facecolor="white",
                edgecolor="#1F4E78",
                linewidth=0.85,
                zorder=5,
            )
        if len(d_arr) > 0:
            q25, med, q75 = np.percentile(d_arr, [25.0, 50.0, 75.0])
            ax_del.plot(
                [x[idx_m] + iqr_dx, x[idx_m] + iqr_dx],
                [q25, q75],
                color="#A63603",
                linewidth=1.55,
                solid_capstyle="round",
                zorder=4,
            )
            ax_del.scatter(
                [x[idx_m] + iqr_dx],
                [med],
                s=11.0,
                facecolor="white",
                edgecolor="#A63603",
                linewidth=0.85,
                zorder=5,
            )

    ax_del.axhline(0.0, color="#333333", linestyle="--", linewidth=0.75, zorder=1)
    ax_del.axhline(1000.0, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
    ax_del.axhline(-1000.0, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
    ax_del.set_xticks(x)
    ax_del.set_xticklabels([MODEL_SPECS[k].short_label for k in df["key"]], rotation=15, ha="right")
    ax_del.set_xlim(-0.55, len(df) - 0.45)
    ax_del.set_ylim(lo_ms, hi_ms)
    ax_del.set_yticks([-1000, -500, 0, 500, 1000])
    ax_del.set_ylabel("Exact Signed Delay $\\Delta t_e$ [ms]" if use_exact else "Signed Delay $\\Delta t_e$ [ms]")
    ax_del.set_title(
        "(b) Exact-Step Delay (Violin + IQR / Med.)"
        if use_exact
        else "(b) Detection Delay (Violin + IQR / Med.)"
    )
    ax_del.legend(
        handles=[
            Patch(facecolor="#6BAED6", edgecolor="#1F4E78", label="Activation (left)"),
            Patch(facecolor="#FDAE6B", edgecolor="#A63603", label="Deactivation (right)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=2,
        handlelength=1.1,
        columnspacing=0.9,
        fontsize=STYLE_CONFIG["legend_fontsize"] - 0.3,
    )
    ax_del.grid(axis="y", zorder=0)
    ax_del.spines["top"].set_visible(False)
    ax_del.spines["right"].set_visible(False)

    # Panel (c): Stacked Slim Stitched Timeline Excerpts (GT filled gray vs Model step)
    tl_models = cfg["timeline_models"]
    t0_s, t1_s = cfg["timeline_window_s"]
    bot_gs = outer[1].subgridspec(len(tl_models), 1, hspace=0.14)
    tl_axes = [fig.add_subplot(bot_gs[i]) for i in range(len(tl_models))]

    for idx, (ax, mk) in enumerate(zip(tl_axes, tl_models)):
        if idx > 0:
            ax.sharex(tl_axes[0])
        spec = MODEL_SPECS[mk]
        rec = timelines[mk]
        targets = rec["targets"]
        preds = rec["preds"]
        t_axis = np.arange(len(targets), dtype=np.float64) * 0.010  # 10 ms frame shift
        mask = (t_axis >= t0_s) & (t_axis <= t1_s)
        t_w = t_axis[mask] - t0_s
        gt_w = targets[mask]
        pr_w = preds[mask]

        ax.fill_between(
            t_w,
            0,
            gt_w,
            step="post",
            color="#D0D0D0",
            alpha=0.85,
            label="Ground Truth $K_t$" if idx == 0 else None,
            zorder=1,
        )
        ax.step(
            t_w,
            gt_w,
            where="post",
            color="#666666",
            linewidth=0.75,
            zorder=2,
        )
        ax.step(
            t_w,
            pr_w,
            where="post",
            color=spec.color,
            linewidth=1.1,
            label=rf"$\widehat{{K}}_t$: {spec.label}",
            zorder=3,
        )
        ax.set_ylim(-0.15, 4.78)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlim(0.0, t1_s - t0_s)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx < len(tl_models) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(
                f"Elapsed Time from $t = {t0_s:.0f}\\,\\mathrm{{s}}$ [s] "
                f"(AMI {cfg['timeline_recording_id']})"
            )

        # Compact inline strip badge on the upper right
        win_acc = 100.0 * float(np.mean(pr_w == gt_w))
        win_trans = int(np.sum(np.abs(np.diff(pr_w, prepend=pr_w[:1]))))
        gt_trans = int(np.sum(np.abs(np.diff(gt_w, prepend=gt_w[:1]))))
        ax.text(
            0.992,
            0.94,
            f"{spec.label} | Acc {win_acc:.1f}% | Trans {win_trans} vs. GT {gt_trans}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=STYLE_CONFIG["annot_fontsize"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )

    tl_axes[0].set_title(
        "(c) Continuous Stitched Frame-Level Predictions $\\widehat{K}_t$ (Shaded: Ground Truth $K_t$)"
    )
    tl_axes[len(tl_models) // 2].set_ylabel("Speakers")
    return fig


#%% Cell 7: Main Execution Driver
def run_all(
    show: bool = True,
    recompute_meta: bool = False,
    recompute_confmats: bool = False,
    recompute_timelines: bool = False,
    gpu_id: int = 1,
) -> dict[str, Any]:
    """Executes extraction, verification, caching, CSV/TeX export, and figure plotting."""
    device = _select_device(gpu_id)
    run_infos = {
        k: load_run_metadata(MODEL_SPECS[k], recompute=recompute_meta)
        for k in ACTIVE_MODELS
    }
    cms = get_or_load_confusion_matrices(
        run_infos, recompute=recompute_confmats, device=device
    )

    rec_id = FIG3_CONFIG["timeline_recording_id"]
    precache_keys = list(
        dict.fromkeys(list(FIG3_CONFIG["timeline_models"]) + ACTIVE_MODELS)
    )
    timelines = get_or_load_timelines(
        run_infos,
        recording_id=rec_id,
        model_keys=precache_keys,
        single_ch_mic=int(FIG3_CONFIG["timeline_single_ch_mic"]),
        recompute=recompute_timelines,
        device=device,
    )

    bench_df = build_benchmark_dataframe(run_infos, cms)
    trans_df = compute_transition_stratified_dataframe(run_infos)
    export_tables(bench_df, trans_df)

    print("\n=== BENCHMARK SUMMARY (CORNELL NON-CAUSAL BASELINES) ===")
    cols_print = [
        "label",
        "params_m",
        "gflops_per_sec",
        "mAP_pct",
        "AP_OSD_pct",
        "Accuracy_pct",
        "Balanced_Acc_pct",
        "MAE",
        "Event_P_pct",
        "Event_R_pct",
        "Event_F1_pct",
        "Abs_Delay_ms",
        "best_epoch",
        "stopped_epoch",
        "best_val_loss",
        "test_loss",
    ]
    print(bench_df[cols_print].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig1 = plot_ap_and_pareto(bench_df)
    s1 = save_figure_outputs(fig1, FIG1_CONFIG["filename"])

    fig2 = plot_confusion_matrix_grid(cms)
    s2 = save_figure_outputs(fig2, FIG2_CONFIG["filename"])

    fig3 = plot_events_and_timeline(bench_df, run_infos, timelines)
    s3 = save_figure_outputs(fig3, FIG3_CONFIG["filename"])

    print("\nSaved figures:")
    for p in [*s1, *s2, *s3]:
        print(" ", p)

    if show:
        plt.show()
    else:
        plt.close("all")

    return {
        "run_infos": run_infos,
        "cms": cms,
        "timelines": timelines,
        "bench_df": bench_df,
        "trans_df": trans_df,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Cornell non-causal baselines and render publication figures."
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI windows.")
    parser.add_argument(
        "--recompute-meta",
        action="store_true",
        help="Re-read checkpoints and test_events.csv to rebuild metadata/delay cache.",
    )
    parser.add_argument(
        "--recompute-confmats",
        action="store_true",
        help="Re-run full AMI test inference from checkpoints for confusion matrices.",
    )
    parser.add_argument(
        "--recompute-timelines",
        action="store_true",
        help="Re-run stitched recording inference for timeline excerpts.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="CUDA GPU index on ysera when extracting timeline cache (default: 1).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    if "ipykernel" in sys.modules or "VSCODE_PID" in os.environ:
        run_all(show=True)
    else:
        args = _parse_args()
        run_all(
            show=not args.no_show,
            recompute_meta=args.recompute_meta,
            recompute_confmats=args.recompute_confmats,
            recompute_timelines=args.recompute_timelines,
            gpu_id=args.gpu,
        )
# %%
