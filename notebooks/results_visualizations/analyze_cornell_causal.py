#%% [markdown]
# # Strictly Causal Cornell Baselines & Non-Causal Comparison (Raw, No Post-Processing)
#
# Cell-structured (`#%%`) AND CLI-runnable script for Section 7.B of `journal3.tex`:
#   1. Extracts & verifies all raw metrics, complexity/latency profiles, 5x5 confusion
#      matrices, per-transition exact/direction event logs, and stitched timelines
#      from the **5 Strictly Causal** (`causal=True, subsample=1`) and **5 Non-Causal**
#      (`causal=False, subsample=10`) Cornell AMI baseline runs (100% read-only,
#      zero GPU re-inference required via saved `test_confusion_matrix.npy` and
#      `test_frame_outputs.npz`).
#   2. Exports publication-ready CSV and LaTeX tables (`Table 1`: Causal Benchmark &
#      Complexity; `Table 2`: Causal Convergence, Chattering & Exact-Step Transitions;
#      `Table 3`: Direct Causal vs. Non-Causal Impact Summary).
#   3. Renders publication vector `.pdf` figures (into `journal3.tex`'s `figures/`
#      directory) and `.png` previews, **and displays every figure/table inline**
#      immediately when executing individual `#%%` cells in Antigravity / VS Code!
#
# Quick adjustments:
#   - Edit `ACTIVE_ARCHS`, `FIG1_CONFIG`, `FIG2_CONFIG`, `FIG3_CONFIG`, or `FIG4_CONFIG`
#     in Cell 1, then click **Run Cell** on any figure/table cell (`< 1 s` from cache).

#%% Cell 1: Imports, Inline Plotting Setup & Centralized User Configuration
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path("/data4/Henri/MuSE-Toolbox")
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from muse_toolbox.metrics.source_counting.eventF1 import (
    recompute_exact_events_from_relative_df,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

# ==============================================================================
# USER CONFIGURATION BLOCK (Adjust paths, colors, windows, and figure layouts)
# ==============================================================================
RUNS_BASE_DIR = PROJECT_ROOT / "outputs/source_counting/J3_cornell_ami_baselines"
CACHE_DIR = PROJECT_ROOT / "outputs/analysis/cornell_causal"
TABLES_DIR = CACHE_DIR / "tables"
PREVIEW_FIG_DIR = CACHE_DIR / "figures"
PAPER_FIGURES_DIR = (
    PROJECT_ROOT
    / "documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/figures"
)

# Set False while experimenting if you only want local previews in PREVIEW_FIG_DIR
SAVE_TO_PAPER_FIGURES: bool = True

CLASS_LABELS: list[str] = ["0", "1", "2", "3", "4"]
TRANSITION_STEPS: list[str] = [
    "0->1",
    "1->0",
    "1->2",
    "2->1",
    "2->3",
    "3->2",
    "3->4",
    "4->3",
]
TRANSITION_PAIRS: list[tuple[str, str, str]] = [
    ("0->1", "1->0", "0 <-> 1"),
    ("1->2", "2->1", "1 <-> 2"),
    ("2->3", "3->2", "2 <-> 3"),
    ("3->4", "4->3", "3 <-> 4"),
]


@dataclass(frozen=True)
class ArchPairSpec:
    """Paired metadata & visual styling for one architecture across NC and Causal runs."""

    arch_key: str
    causal_rel_dir: str
    noncausal_rel_dir: str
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


ARCH_SPECS: dict[str, ArchPairSpec] = {
    "logmel": ArchPairSpec(
        arch_key="logmel",
        causal_rel_dir="ami_8ch_logmel_transformer_causal/2026-12-03_17-36-08",
        noncausal_rel_dir="ami_8ch_logmel_transformer_noncausal/2026-12-02_11-10-33",
        label="LogMel (1-ch)",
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
    "early_fur4": ArchPairSpec(
        arch_key="early_fur4",
        causal_rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_causal/2026-12-03_17-36-08",
        noncausal_rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_noncausal/2026-12-03_15-19-56",
        label="Early (P=4)",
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
    "early_all28": ArchPairSpec(
        arch_key="early_all28",
        causal_rel_dir="ami_8ch_logmel+csipd_transformer_early_causal/2026-12-03_17-36-08",
        noncausal_rel_dir="ami_8ch_logmel+csipd_transformer_early_noncausal/2026-12-02_11-10-35",
        label="Early (P=28)",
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
    "film_fur4": ArchPairSpec(
        arch_key="film_fur4",
        causal_rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_causal/2026-12-03_17-36-08",
        noncausal_rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_noncausal/2026-12-03_16-38-55",
        label="FiLM (P=4)",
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
    "film_all28": ArchPairSpec(
        arch_key="film_all28",
        causal_rel_dir="ami_8ch_logmel+csipd_transformer_film_causal/2026-12-03_17-36-08",
        noncausal_rel_dir="ami_8ch_logmel+csipd_transformer_film_noncausal/2026-12-02_11-10-37",
        label="FiLM (P=28)",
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

# Reorder or subset architectures here; all tables and figures respect this list.
ACTIVE_ARCHS: list[str] = [
    "logmel",
    "early_fur4",
    "early_all28",
    "film_fur4",
    "film_all28",
]

# Publication styling tuned for IEEEtran (7.16 in textwidth, serif font)
STYLE_CONFIG: dict[str, Any] = {
    "font_family": "serif",
    "base_fontsize": 8.0,
    "title_fontsize": 8.4,
    "label_fontsize": 7.9,
    "tick_fontsize": 7.1,
    "legend_fontsize": 6.9,
    "annot_fontsize": 6.4,
    "preview_dpi": 300,
    "save_pdf": True,
    "save_png": True,
}

# Figure 1: (a) Causal AP bars + Non-Causal reference caps, (b) Params vs mAP, (c) GFLOP/s vs mAP
FIG1_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_causal_ap_pareto",
    "figsize": (7.16, 2.68),
    "show_noncausal_refs": True,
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
    "ap_ylim": (22.0, 103.5),
    "pareto_ylim": (52.8, 70.5),
}

# Figure 2: 2x5 Panel — Row 1: Causal Row-Norm Confusion Matrices; Row 2: Causal - Non-Causal Delta [pp]
FIG2_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_causal_confmats",
    "archs": list(ACTIVE_ARCHS),
    "include_delta_row": True,  # Set False for a single-row 1x5 causal-only grid
    "cmap": "Blues",
    "diff_cmap": "RdBu_r",
    "diff_vlim": (-25.0, 25.0),
    "figsize_2row": (7.16, 3.88),
    "figsize_1row": (7.16, 2.22),
    "cell_fontsize": 5.4,
}

# Figure 3: (a) Causal vs NC Event Tracking & Chattering, (b) Causal Delay Violins + NC Medians,
#           (c) Paired NC vs Causal Stitched 20 s Timelines
FIG3_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_causal_events_timeline",
    "figsize": (7.16, 5.10),
    "event_match_mode": "dir",     # "dir" (matches Sec 7.A Fig. 3a) or "exact"
    "delay_mode": "exact",         # "exact" (matches Sec 7.A Fig. 3b) or "dir"
    "show_noncausal_refs": True,   # Overlay NC F1 / FP-GT & NC delay medians + NC timeline trace
    "delay_ylim_ms": (-95.0, 1180.0),
    "timeline_recording_id": "EN2002a_Array1",
    "timeline_window_s": (511.0, 531.0),
    "timeline_archs": ["logmel", "early_fur4", "film_all28"],
    "timeline_single_ch_mic": 0,
}

# Figure 4 (Extra Deep-Dive Dashboard saved in preview folder):
# Direct Causalization Deltas across Per-Class AP, Per-Class Recall, & Exact Transition Steps
FIG4_CONFIG: dict[str, Any] = {
    "filename": "fig_cornell_causalization_delta_dashboard",
    "figsize": (7.16, 4.45),
    "save_to_paper": False,  # Saved to outputs/analysis/cornell_causal/figures by default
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


def save_and_show_figure(
    fig: plt.Figure,
    stem: str,
    save_to_paper: bool = SAVE_TO_PAPER_FIGURES,
    style_cfg: dict[str, Any] = STYLE_CONFIG,
    show_inline: bool | None = None,
) -> list[Path]:
    """Saves vector PDF and/or PNG preview, and displays inline in Interactive Window."""
    saved: list[Path] = []
    if style_cfg.get("save_pdf", True):
        if save_to_paper:
            PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            pdf_paper = PAPER_FIGURES_DIR / f"{stem}.pdf"
            fig.savefig(pdf_paper, format="pdf")
            saved.append(pdf_paper)
        PREVIEW_FIG_DIR.mkdir(parents=True, exist_ok=True)
        pdf_local = PREVIEW_FIG_DIR / f"{stem}.pdf"
        fig.savefig(pdf_local, format="pdf")
        if pdf_local not in saved:
            saved.append(pdf_local)

    if style_cfg.get("save_png", True):
        PREVIEW_FIG_DIR.mkdir(parents=True, exist_ok=True)
        png_path = PREVIEW_FIG_DIR / f"{stem}.png"
        fig.savefig(png_path, format="png", dpi=int(style_cfg.get("preview_dpi", 300)))
        saved.append(png_path)

    do_inline = IN_INTERACTIVE if show_inline is None else show_inline
    if do_inline:
        try:
            from IPython.display import display

            display(fig)
        except Exception:
            plt.show()
        plt.close(fig)
    return saved


#%% Cell 2: Read-Only Artifact Extraction, CM Verification & Fast Cache
def _safe_div(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray | float:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den != 0)


def _find_best_ckpt_in_run(run_dir: Path, last_ckpt_meta: dict[str, Any]) -> Path:
    """Resolves best checkpoint path locally even if trained on another machine."""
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


def verify_cm_against_summary(
    cm: np.ndarray,
    summary_row: dict[str, Any],
    name: str,
    atol: float = 1e-4,
) -> None:
    """Asserts that raw 5x5 confusion matrix matches Accuracy, MAE, and MSE in CSV (within fp16/bf16 tie tolerance)."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    idx = np.arange(cm.shape[0], dtype=np.float64)
    abs_diff = np.abs(idx[None, :] - idx[:, None])
    sq_diff = abs_diff**2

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
        if diff > atol:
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


def load_single_raw_run(
    run_id: str,
    rel_dir: str,
    spec: ArchPairSpec,
    regime: str,
    recompute: bool = False,
) -> dict[str, Any]:
    """Loads summary CSV, verified 5x5 CM, complexity/latency profile, epochs & event stats."""
    run_dir = RUNS_BASE_DIR / rel_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = CACHE_DIR / f"meta_{run_id}.json"
    delays_cache = CACHE_DIR / f"delays_{run_id}.npz"
    trans_cache = CACHE_DIR / f"transitions_{run_id}.csv"
    cm_npy = run_dir / "test/results/test_confusion_matrix.npy"
    cm = np.load(cm_npy).astype(np.int64)

    if (
        not recompute
        and meta_cache.is_file()
        and delays_cache.is_file()
        and trans_cache.is_file()
    ):
        payload = json.loads(meta_cache.read_text(encoding="utf-8"))
        verify_cm_against_summary(cm, payload["metrics"], run_id)
        trans_df = pd.read_csv(trans_cache)
        with np.load(delays_cache) as dnp:
            return {
                **payload,
                "spec": spec,
                "regime": regime,
                "run_dir": run_dir,
                "cm": cm,
                "delays_act_ms": dnp["act_ms"],
                "delays_deact_ms": dnp["deact_ms"],
                "exact_delays_act_ms": dnp["exact_act_ms"],
                "exact_delays_deact_ms": dnp["exact_deact_ms"],
                "trans_df": trans_df,
            }

    row = pd.read_csv(run_dir / "test/results/test_metrics_summary.csv").iloc[0].to_dict()
    verify_cm_against_summary(cm, row, run_id)

    prof_path = run_dir / "train/results/system_profile.json"
    if not prof_path.is_file():
        prof_path = run_dir / "test/results/system_profile.json"
    sys_prof = json.loads(prof_path.read_text(encoding="utf-8"))
    comp = sys_prof["complexity"]
    caus = sys_prof["causality_and_latency"]

    wb_files = glob.glob(str(run_dir / "logging/wandb/run-*/files/wandb-summary.json"))
    wb_sum = json.loads(Path(wb_files[0]).read_text(encoding="utf-8")) if wb_files else {}

    ckpt = torch.load(run_dir / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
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

    use_cols = ["status", "event_type", "true_step", "pred_step", "delay_s"]
    events_df = pd.read_csv(
        run_dir / "test/results/test_events.csv", usecols=use_cols, low_memory=False
    )
    tp_ev = events_df[events_df["status"] == "TP"]
    tp_total = int(len(tp_ev))
    fp_total = int((events_df["status"] == "FP").sum())
    fn_total = int((events_df["status"] == "FN").sum())
    gt_total = tp_total + fn_total

    exact_path = run_dir / "test/results/test_events_exact.csv"
    if exact_path.is_file():
        exact_df = pd.read_csv(exact_path, usecols=use_cols, low_memory=False)
    else:
        _, exact_df = recompute_exact_events_from_relative_df(
            pd.read_csv(run_dir / "test/results/test_events.csv", low_memory=False),
            past_tolerance_frames=0 if regime == "causal" else 100,
            future_tolerance_frames=100,
            frame_shift_s=0.01,
        )
    tp_ex_df = exact_df[exact_df["status"] == "TP"]
    tp_ex = int(len(tp_ex_df))
    fp_ex = int((exact_df["status"] == "FP").sum())
    fn_ex = int((exact_df["status"] == "FN").sum())
    gt_ex = tp_ex + fn_ex

    delays_act_ms = (
        tp_ev.loc[tp_ev["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    delays_deact_ms = (
        tp_ev.loc[tp_ev["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    exact_act_ms = (
        tp_ex_df.loc[tp_ex_df["event_type"] == "act", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)
    exact_deact_ms = (
        tp_ex_df.loc[tp_ex_df["event_type"] == "deact", "delay_s"].astype(float).to_numpy() * 1000.0
    ).astype(np.float32)

    all_dir_ms = np.concatenate([delays_act_ms, delays_deact_ms])
    all_ex_ms = np.concatenate([exact_act_ms, exact_deact_ms])
    dir_abs_std_ms = float(np.std(np.abs(all_dir_ms.astype(np.float64)), ddof=0)) if len(all_dir_ms) else 0.0
    ex_abs_mean_ms = float(np.mean(np.abs(all_ex_ms.astype(np.float64)))) if len(all_ex_ms) else 0.0
    ex_abs_std_ms = float(np.std(np.abs(all_ex_ms.astype(np.float64)), ddof=0)) if len(all_ex_ms) else 0.0

    exact_summary = {
        "precision_exact_overall": float(
            row.get("precision_exact_overall", tp_ex / (tp_ex + fp_ex + 1e-6))
        ),
        "recall_exact_overall": float(
            row.get("recall_exact_overall", tp_ex / (tp_ex + fn_ex + 1e-6))
        ),
        "F1score_exact_overall": float(
            row.get("F1score_exact_overall", 2.0 * tp_ex / (2.0 * tp_ex + fp_ex + fn_ex + 1e-6))
        ),
        "delay_abs_mean_exact_overall": float(
            row.get("delay_abs_mean_exact_overall", ex_abs_mean_ms / 1000.0)
        ),
        "delay_abs_std_exact_overall": float(
            row.get("delay_abs_std_exact_overall", ex_abs_std_ms / 1000.0)
        ),
        "delay_mean_exact_act": float(
            row.get(
                "delay_mean_exact_act",
                float(np.mean(exact_act_ms)) / 1000.0 if len(exact_act_ms) else 0.0,
            )
        ),
        "delay_mean_exact_deact": float(
            row.get(
                "delay_mean_exact_deact",
                float(np.mean(exact_deact_ms)) / 1000.0 if len(exact_deact_ms) else 0.0,
            )
        ),
    }

    trans_rows: list[dict[str, Any]] = []
    for step in TRANSITION_STEPS:
        ex_tp_s = int(((exact_df["status"] == "TP") & (exact_df["true_step"] == step)).sum())
        ex_fn_s = int(((exact_df["status"] == "FN") & (exact_df["true_step"] == step)).sum())
        ex_fp_s = int(((exact_df["status"] == "FP") & (exact_df["pred_step"] == step)).sum())
        ex_rec = ex_tp_s / (ex_tp_s + ex_fn_s) if (ex_tp_s + ex_fn_s) > 0 else float("nan")
        ex_prec = ex_tp_s / (ex_tp_s + ex_fp_s) if (ex_tp_s + ex_fp_s) > 0 else float("nan")
        ex_f1 = (2.0 * ex_prec * ex_rec / (ex_prec + ex_rec)) if (ex_prec + ex_rec) > 0 else float("nan")

        d_step = (
            exact_df.loc[(exact_df["status"] == "TP") & (exact_df["true_step"] == step), "delay_s"]
            .astype(float)
            * 1000.0
        )
        trans_rows.append(
            {
                "run_id": run_id,
                "arch_key": spec.arch_key,
                "regime": regime,
                "step": step,
                "gt_count": ex_tp_s + ex_fn_s,
                "pred_count": ex_tp_s + ex_fp_s,
                "precision_pct": 100.0 * ex_prec,
                "recall_pct": 100.0 * ex_rec,
                "f1_pct": 100.0 * ex_f1,
                "mean_delay_ms": float(d_step.mean()) if len(d_step) else float("nan"),
                "abs_delay_ms": float(d_step.abs().mean()) if len(d_step) else float("nan"),
            }
        )
    trans_df = pd.DataFrame(trans_rows)

    payload = {
        "run_id": run_id,
        "arch_key": spec.arch_key,
        "regime": regime,
        "run_dir": str(run_dir),
        "metrics": row,
        "exact_metrics": exact_summary,
        "complexity": comp,
        "causality": caus,
        "best_epoch": best_epoch_0idx + 1,
        "stopped_epoch": stopped_epoch_0idx + 1,
        "best_val_loss": best_val_loss,
        "test_loss": float(wb_sum.get("test/loss", float("nan"))),
        "tp_events": tp_total,
        "fp_events": fp_total,
        "fn_events": fn_total,
        "gt_events": gt_total,
        "pred_events": tp_total + fp_total,
        "pred_to_gt_ratio": (tp_total + fp_total) / gt_total if gt_total > 0 else float("nan"),
        "fp_to_gt_ratio": fp_total / gt_total if gt_total > 0 else float("nan"),
        "abs_delay_std_ms": dir_abs_std_ms,
        "tp_exact_events": tp_ex,
        "fp_exact_events": fp_ex,
        "fn_exact_events": fn_ex,
        "gt_exact_events": gt_ex,
        "exact_fp_to_gt_ratio": fp_ex / gt_ex if gt_ex > 0 else float("nan"),
    }
    meta_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(
        delays_cache,
        act_ms=delays_act_ms,
        deact_ms=delays_deact_ms,
        exact_act_ms=exact_act_ms,
        exact_deact_ms=exact_deact_ms,
    )
    trans_df.to_csv(trans_cache, index=False)

    return {
        **payload,
        "spec": spec,
        "run_dir": run_dir,
        "cm": cm,
        "delays_act_ms": delays_act_ms,
        "delays_deact_ms": delays_deact_ms,
        "exact_delays_act_ms": exact_act_ms,
        "exact_delays_deact_ms": exact_deact_ms,
        "trans_df": trans_df,
    }


def load_recording_timeline_from_npz(
    run_info: dict[str, Any],
    recording_id: str,
    single_ch_mic: int = 0,
) -> dict[str, Any]:
    """Loads saved stitched logits/predictions/targets from `test_frame_outputs.npz` (zero GPU)."""
    spec: ArchPairSpec = run_info["spec"]
    target_rec_id = (
        f"{recording_id}_ch{single_ch_mic}"
        if spec.fusion_family == "spectral"
        else recording_id
    )
    npz_path = Path(run_info["run_dir"]) / "test/predictions/test_frame_outputs.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing frame outputs npz: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        rec_ids = [str(r) for r in z["recording_ids"]]
        if target_rec_id not in rec_ids:
            raise KeyError(f"Recording '{target_rec_id}' not found in {npz_path}")
        idx = rec_ids.index(target_rec_id)
        start = int(z["start_frames"][idx])
        length = int(z["num_frames"][idx])
        logits = z["logits"][start : start + length].astype(np.float32)
        targets = z["targets"][start : start + length].astype(np.int16)
        frame_shift_s = float(z["frame_shift_s"]) if "frame_shift_s" in z.files else 0.01

    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    preds = np.argmax(probs, axis=-1).astype(np.int16)
    return {
        "recording_id": target_rec_id,
        "probs": probs,
        "preds": preds,
        "targets": targets,
        "frame_shift_s": frame_shift_s,
    }


def load_paired_runs(
    arch_keys: list[str] = ACTIVE_ARCHS,
    recompute: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Loads both `causal` and `noncausal` raw run bundles for all ``arch_keys``."""
    causal_runs: dict[str, dict[str, Any]] = {}
    noncausal_runs: dict[str, dict[str, Any]] = {}
    for ak in arch_keys:
        spec = ARCH_SPECS[ak]
        causal_runs[ak] = load_single_raw_run(
            run_id=f"c_{ak}",
            rel_dir=spec.causal_rel_dir,
            spec=spec,
            regime="causal",
            recompute=recompute,
        )
        noncausal_runs[ak] = load_single_raw_run(
            run_id=f"nc_{ak}",
            rel_dir=spec.noncausal_rel_dir,
            spec=spec,
            regime="noncausal",
            recompute=recompute,
        )
    log.info("Loaded & verified %d strictly causal + %d non-causal raw runs.", len(causal_runs), len(noncausal_runs))
    return {"causal": causal_runs, "noncausal": noncausal_runs}


if IN_INTERACTIVE:
    PAIRED_RUNS = load_paired_runs(ACTIVE_ARCHS, recompute=False)


#%% Cell 3: Benchmark, Diagnostics & Causal-vs.-Non-Causal Comparison Tables
def build_regime_benchmark_df(
    runs_by_arch: dict[str, dict[str, Any]],
    arch_keys: list[str] = ACTIVE_ARCHS,
) -> pd.DataFrame:
    """Builds 1-row-per-architecture DataFrame combining complexity, AP, frame & event metrics."""
    rows: list[dict[str, Any]] = []
    for ak in arch_keys:
        info = runs_by_arch[ak]
        spec: ArchPairSpec = info["spec"]
        m = info["metrics"]
        ex_m = info["exact_metrics"]
        c = info["complexity"]
        caus = info["causality"]
        cm_d = compute_cm_derived_metrics(info["cm"])

        rows.append(
            {
                "arch_key": ak,
                "regime": info["regime"],
                "label": spec.label,
                "pairs": spec.num_pairs,
                "params_m": float(c["total_params"]) / 1e6,
                "gflops_per_sec": float(c["gflops_per_sec"]),
                "gflops_per_sec_effective": float(c["gflops_per_sec_effective"]),
                "rtf_cpu_1t_stitched": float(c["rtf_cpu_1t_stitched"]),
                "rtf_gpu_stitched": float(c["rtf_gpu_stitched"]),
                "train_vram_gb": float(c["gpu_train_peak_alloc_mb"]) / 1024.0,
                "alg_latency_ms": float(caus.get("max_sample_to_label_alg_latency_ms", float("nan"))),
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
                "Abs_Delay_ms": 1000.0 * float(m["delay_abs_mean_overall"]),
                "Abs_Delay_std_ms": float(info["abs_delay_std_ms"]),
                "Exact_Event_P_pct": 100.0 * float(ex_m["precision_exact_overall"]),
                "Exact_Event_R_pct": 100.0 * float(ex_m["recall_exact_overall"]),
                "Exact_Event_F1_pct": 100.0 * float(ex_m["F1score_exact_overall"]),
                "Exact_Abs_Delay_ms": 1000.0 * float(ex_m["delay_abs_mean_exact_overall"]),
                "Exact_Abs_Delay_std_ms": 1000.0 * float(ex_m["delay_abs_std_exact_overall"]),
                "Exact_Mean_Delay_act_ms": 1000.0 * float(ex_m["delay_mean_exact_act"]),
                "Exact_Mean_Delay_deact_ms": 1000.0 * float(ex_m["delay_mean_exact_deact"]),
                "best_epoch": int(info["best_epoch"]),
                "stopped_epoch": int(info["stopped_epoch"]),
                "best_val_loss": float(info["best_val_loss"]),
                "test_loss": float(info["test_loss"]),
                "pred_to_gt_ratio": float(info["pred_to_gt_ratio"]),
                "fp_to_gt_ratio": float(info["fp_to_gt_ratio"]),
                "exact_fp_to_gt_ratio": float(info["exact_fp_to_gt_ratio"]),
                "recall_0_pct": float(cm_d["recall_pct"][0]),
                "recall_1_pct": float(cm_d["recall_pct"][1]),
                "recall_2_pct": float(cm_d["recall_pct"][2]),
                "recall_3_pct": float(cm_d["recall_pct"][3]),
                "recall_4_pct": float(cm_d["recall_pct"][4]),
            }
        )
    return pd.DataFrame(rows)


def build_causal_vs_noncausal_comparison_df(
    causal_df: pd.DataFrame,
    noncausal_df: pd.DataFrame,
) -> pd.DataFrame:
    """Builds direct Causal vs. Non-Causal delta/ratio DataFrame across architectures."""
    c_idx = causal_df.set_index("arch_key")
    nc_idx = noncausal_df.set_index("arch_key")
    rows: list[dict[str, Any]] = []
    for ak in causal_df["arch_key"]:
        c = c_idx.loc[ak]
        nc = nc_idx.loc[ak]
        rows.append(
            {
                "arch_key": ak,
                "label": c["label"],
                "params_nc_m": nc["params_m"],
                "params_c_m": c["params_m"],
                "params_ratio": c["params_m"] / nc["params_m"],
                "gflops_nc": nc["gflops_per_sec"],
                "gflops_c": c["gflops_per_sec"],
                "gflops_ratio": c["gflops_per_sec"] / nc["gflops_per_sec"],
                "rtf_cpu_stitched_c": c["rtf_cpu_1t_stitched"],
                "rtf_gpu_stitched_c": c["rtf_gpu_stitched"],
                "vram_nc_gb": nc["train_vram_gb"],
                "vram_c_gb": c["train_vram_gb"],
                "mAP_nc": nc["mAP_pct"],
                "mAP_c": c["mAP_pct"],
                "delta_mAP_pp": c["mAP_pct"] - nc["mAP_pct"],
                "AP_OSD_nc": nc["AP_OSD_pct"],
                "AP_OSD_c": c["AP_OSD_pct"],
                "delta_AP_OSD_pp": c["AP_OSD_pct"] - nc["AP_OSD_pct"],
                "Acc_nc": nc["Accuracy_pct"],
                "Acc_c": c["Accuracy_pct"],
                "delta_Acc_pp": c["Accuracy_pct"] - nc["Accuracy_pct"],
                "BalAcc_nc": nc["Balanced_Acc_pct"],
                "BalAcc_c": c["Balanced_Acc_pct"],
                "delta_BalAcc_pp": c["Balanced_Acc_pct"] - nc["Balanced_Acc_pct"],
                "delta_MAE": c["MAE"] - nc["MAE"],
                "DirF1_nc": nc["Event_F1_pct"],
                "DirF1_c": c["Event_F1_pct"],
                "delta_DirF1_pp": c["Event_F1_pct"] - nc["Event_F1_pct"],
                "ExF1_nc": nc["Exact_Event_F1_pct"],
                "ExF1_c": c["Exact_Event_F1_pct"],
                "delta_ExF1_pp": c["Exact_Event_F1_pct"] - nc["Exact_Event_F1_pct"],
                "PredGT_nc": nc["pred_to_gt_ratio"],
                "PredGT_c": c["pred_to_gt_ratio"],
                "ExFPGT_nc": nc["exact_fp_to_gt_ratio"],
                "ExFPGT_c": c["exact_fp_to_gt_ratio"],
                "ExActDelay_nc_ms": nc["Exact_Mean_Delay_act_ms"],
                "ExActDelay_c_ms": c["Exact_Mean_Delay_act_ms"],
                "ExDeactDelay_nc_ms": nc["Exact_Mean_Delay_deact_ms"],
                "ExDeactDelay_c_ms": c["Exact_Mean_Delay_deact_ms"],
            }
        )
    return pd.DataFrame(rows)


def export_causal_and_comparison_tables(
    paired_runs: dict[str, dict[str, dict[str, Any]]],
    arch_keys: list[str] = ACTIVE_ARCHS,
) -> dict[str, pd.DataFrame]:
    """Exports CSVs and ready-to-paste IEEE LaTeX tables for Section 7.B."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    causal_df = build_regime_benchmark_df(paired_runs["causal"], arch_keys)
    noncausal_df = build_regime_benchmark_df(paired_runs["noncausal"], arch_keys)
    comp_df = build_causal_vs_noncausal_comparison_df(causal_df, noncausal_df)
    causal_trans_df = pd.concat(
        [paired_runs["causal"][ak]["trans_df"] for ak in arch_keys], ignore_index=True
    )
    noncausal_trans_df = pd.concat(
        [paired_runs["noncausal"][ak]["trans_df"] for ak in arch_keys], ignore_index=True
    )

    causal_df.to_csv(TABLES_DIR / "causal_benchmark_summary.csv", index=False)
    noncausal_df.to_csv(TABLES_DIR / "noncausal_benchmark_summary.csv", index=False)
    comp_df.to_csv(TABLES_DIR / "causal_vs_noncausal_deltas.csv", index=False)
    causal_trans_df.to_csv(TABLES_DIR / "causal_transitions.csv", index=False)

    def _fmt(val: float, best_val: float, decimals: int = 1) -> str:
        s = f"{val:.{decimals}f}"
        is_best = np.isclose(val, best_val, atol=10 ** (-decimals - 1))
        return rf"\textbf{{{s}}}" if is_best else s

    # --- Table 1: Strictly Causal Baselines Benchmark (1:1 parity with Sec 7.A Table 1) ---
    best_map = causal_df["mAP_pct"].max()
    best_ap = {k: causal_df[f"AP_{k}spk_pct"].max() for k in range(5)}
    best_vad = causal_df["AP_VAD_pct"].max()
    best_osd = causal_df["AP_OSD_pct"].max()
    best_acc = causal_df["Accuracy_pct"].max()
    best_bacc = causal_df["Balanced_Acc_pct"].max()
    best_mae = causal_df["MAE"].min()
    best_p = causal_df["Event_P_pct"].max()
    best_r = causal_df["Event_R_pct"].max()
    best_f1 = causal_df["Event_F1_pct"].max()
    best_del = causal_df["Abs_Delay_ms"].min()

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
    for _, r in causal_df.iterrows():
        spec = ARCH_SPECS[r["arch_key"]]
        prf = (
            f"{_fmt(r['Event_P_pct'], best_p)} / "
            f"{_fmt(r['Event_R_pct'], best_r)} / "
            f"{_fmt(r['Event_F1_pct'], best_f1)}"
        )
        t1.append(
            f"{spec.table_label} & {spec.pairs_label} & {r['params_m']:.2f} & {r['gflops_per_sec']:.3f} & "
            f"{_fmt(r['AP_0spk_pct'], best_ap[0])} & {_fmt(r['AP_1spk_pct'], best_ap[1])} & "
            f"{_fmt(r['AP_2spk_pct'], best_ap[2])} & {_fmt(r['AP_3spk_pct'], best_ap[3])} & "
            f"{_fmt(r['AP_4spk_pct'], best_ap[4])} & {_fmt(r['mAP_pct'], best_map)} & "
            f"{_fmt(r['AP_VAD_pct'], best_vad)} & {_fmt(r['AP_OSD_pct'], best_osd)} & "
            f"{_fmt(r['Accuracy_pct'], best_acc)} & {_fmt(r['Balanced_Acc_pct'], best_bacc)} & "
            f"{_fmt(r['MAE'], best_mae, 3)} & {prf} & "
            f"{_fmt(r['Abs_Delay_ms'], best_del, 0)}$\\pm${r['Abs_Delay_std_ms']:.0f} \\\\"
        )
    t1.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table1_causal_benchmark.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # --- Table 2: Strictly Causal Diagnostics & Exact-Step Transitions (1:1 parity) ---
    best_val = causal_df["best_val_loss"].min()
    best_tst = causal_df["test_loss"].min()
    best_fp_d = causal_df["fp_to_gt_ratio"].min()
    best_fp_e = causal_df["exact_fp_to_gt_ratio"].min()
    best_ex_p = causal_df["Exact_Event_P_pct"].max()
    best_ex_r = causal_df["Exact_Event_R_pct"].max()
    best_ex_f1 = causal_df["Exact_Event_F1_pct"].max()
    best_ex_del = causal_df["Exact_Abs_Delay_ms"].min()

    t2 = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccr}",
        r"\toprule",
        r"\textbf{System} & \textbf{Best / Stop} & \textbf{VRAM} & \textbf{Best Val.} & \textbf{Test} & "
        r"\textbf{FP / GT} & \textbf{Exact Event} & \textbf{Ex.\,$\overline{|\Delta t_e|}$} & "
        r"\textbf{$0\!\leftrightarrow\!1$ Ex.\,\gls{F1}} & \textbf{$1\!\leftrightarrow\!2$ Ex.\,\gls{F1}} & "
        r"\textbf{$2\!\leftrightarrow\!3$ Ex.\,\gls{F1}} & \textbf{$3\!\leftrightarrow\!4$ Ex.\,\gls{F1}} \\",
        r" & \textbf{Epoch} & \textbf{[GiB]} & \textbf{Loss} & \textbf{Loss} & \textbf{(Dir. / Ex.)} & "
        r"\textbf{P / R / F1 [\%]} & \textbf{[ms]} & \textbf{($0\!\to\!1$ / $1\!\to\!0$)} & "
        r"\textbf{($1\!\to\!2$ / $2\!\to\!1$)} & \textbf{($2\!\to\!3$ / $3\!\to\!2$)} & "
        r"\textbf{($3\!\to\!4$ / $4\!\to\!3$)} \\",
        r"\midrule",
    ]
    best_step = {
        s: causal_trans_df[causal_trans_df["step"] == s]["f1_pct"].max()
        for s in TRANSITION_STEPS
    }
    for _, r in causal_df.iterrows():
        ak = r["arch_key"]
        spec = ARCH_SPECS[ak]
        sub = causal_trans_df[causal_trans_df["arch_key"] == ak].set_index("step")
        pair_cells = [
            f"{_fmt(sub.loc[a, 'f1_pct'], best_step[a])} / {_fmt(sub.loc[d, 'f1_pct'], best_step[d])}"
            for a, d, _ in TRANSITION_PAIRS
        ]
        ex_prf = (
            f"{_fmt(r['Exact_Event_P_pct'], best_ex_p)} / "
            f"{_fmt(r['Exact_Event_R_pct'], best_ex_r)} / "
            f"{_fmt(r['Exact_Event_F1_pct'], best_ex_f1)}"
        )
        t2.append(
            f"{spec.table_label} & {int(r['best_epoch'])} / {int(r['stopped_epoch'])} & "
            f"{r['train_vram_gb']:.2f} & {_fmt(r['best_val_loss'], best_val, 4)} & "
            f"{_fmt(r['test_loss'], best_tst, 4)} & "
            f"{_fmt(r['fp_to_gt_ratio'], best_fp_d, 2)} / {_fmt(r['exact_fp_to_gt_ratio'], best_fp_e, 2)}$\\times$ & "
            f"{ex_prf} & {_fmt(r['Exact_Abs_Delay_ms'], best_ex_del, 0)}$\\pm${r['Exact_Abs_Delay_std_ms']:.0f} & "
            + " & ".join(pair_cells)
            + r" \\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table2_causal_diagnostics.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # --- Table 3: Direct Causalization Impact Summary (Causal vs. Non-Causal) ---
    best_dmap = comp_df["delta_mAP_pp"].max()
    best_dosd = comp_df["delta_AP_OSD_pp"].max()
    best_dacc = comp_df["delta_Acc_pp"].max()
    best_dbal = comp_df["delta_BalAcc_pp"].max()
    best_dexf = comp_df["delta_ExF1_pp"].max()
    best_cpu_rtf = comp_df["rtf_cpu_stitched_c"].min()

    t3 = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccccc}",
        r"\toprule",
        r"\textbf{System} & \textbf{Params} & \textbf{GFLOP/s} & \textbf{Proc.\,Factor} & "
        r"\textbf{$\Delta\mathrm{mAP}$} & \textbf{$\Delta\mathrm{AP}_{\mathrm{OSD}}$} & "
        r"\textbf{$\Delta\mathrm{Acc}$} & \textbf{$\Delta\mathrm{Bal.\,Acc}$} & "
        r"\textbf{$\Delta\mathrm{F1}_{\mathrm{ev}}^{\mathrm{ex}}$} & "
        r"\textbf{Pred/GT} & \textbf{Ex.\,FP/GT} & "
        r"\textbf{Ex.\,Mean $\Delta t_e$ (Act/Deact)} \\",
        r" & \textbf{Ratio} & \textbf{Ratio} & \textbf{(CPU-1T/GPU)} & "
        r"\textbf{[pp]} & \textbf{[pp]} & \textbf{[pp]} & \textbf{[pp]} & \textbf{[pp]} & "
        r"\textbf{(NC $\to$ C)} & \textbf{(NC $\to$ C)} & \textbf{NC $\to$ C [ms]} \\",
        r"\midrule",
    ]
    for _, r in comp_df.iterrows():
        spec = ARCH_SPECS[r["arch_key"]]
        d_map_s = _fmt(r["delta_mAP_pp"], best_dmap, 1)
        d_osd_s = _fmt(r["delta_AP_OSD_pp"], best_dosd, 1)
        d_acc_s = _fmt(r["delta_Acc_pp"], best_dacc, 1)
        d_bal_s = _fmt(r["delta_BalAcc_pp"], best_dbal, 1)
        d_exf_s = _fmt(r["delta_ExF1_pp"], best_dexf, 1)
        rtf_cpu_s = _fmt(r["rtf_cpu_stitched_c"], best_cpu_rtf, 3)
        t3.append(
            f"{spec.table_label} & ${r['params_ratio']:.2f}\\times$ & ${r['gflops_ratio']:.1f}\\times$ & "
            f"{rtf_cpu_s} / {r['rtf_gpu_stitched_c']:.4f} & "
            f"{d_map_s} & {d_osd_s} & {d_acc_s} & {d_bal_s} & {d_exf_s} & "
            f"${r['PredGT_nc']:.2f}\\!\\to\\!{r['PredGT_c']:.2f}\\times$ & "
            f"${r['ExFPGT_nc']:.2f}\\!\\to\\!{r['ExFPGT_c']:.2f}\\times$ & "
            f"${r['ExActDelay_nc_ms']:+.0f}/{r['ExDeactDelay_nc_ms']:+.0f}\\!\\to\\!"
            f"{r['ExActDelay_c_ms']:+.0f}/{r['ExDeactDelay_c_ms']:+.0f}$ \\\\"
        )
    t3.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES_DIR / "table3_causal_vs_noncausal.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    return {
        "causal_df": causal_df,
        "noncausal_df": noncausal_df,
        "comp_df": comp_df,
        "causal_trans_df": causal_trans_df,
        "noncausal_trans_df": noncausal_trans_df,
    }


if IN_INTERACTIVE:
    TABLES = export_causal_and_comparison_tables(PAIRED_RUNS, ACTIVE_ARCHS)
    try:
        from IPython.display import display

        display(TABLES["causal_df"][[
            "label", "params_m", "gflops_per_sec", "mAP_pct", "AP_OSD_pct",
            "Accuracy_pct", "Balanced_Acc_pct", "MAE", "Event_F1_pct",
            "Exact_Event_F1_pct", "exact_fp_to_gt_ratio", "Exact_Abs_Delay_ms",
        ]])
        display(TABLES["comp_df"])
    except Exception:
        pass


#%% Cell 4: Figure 1 — Causal AP Breakdown & Joint Parameter/Compute Pareto vs. Non-Causal
def plot_causal_ap_and_pareto(
    causal_df: pd.DataFrame,
    noncausal_df: pd.DataFrame,
    cfg: dict[str, Any] = FIG1_CONFIG,
) -> plt.Figure:
    """Plots (a) Causal AP bars + NC reference ticks, (b) Params vs mAP, (c) GFLOP/s vs mAP."""
    apply_publication_style()
    fig, (ax_ap, ax_par, ax_flp) = plt.subplots(
        1,
        3,
        figsize=cfg["figsize"],
        gridspec_kw={"width_ratios": [1.62, 1.0, 1.0], "wspace": 0.27},
    )

    c_df = causal_df.set_index("arch_key").loc[ACTIVE_ARCHS].reset_index()
    nc_df = noncausal_df.set_index("arch_key").loc[ACTIVE_ARCHS].reset_index()
    n_models = len(c_df)
    ap_cols = [f"{m}_pct" for m in cfg["ap_metrics"]]
    x_pos = np.arange(len(ap_cols), dtype=np.float64)
    x_pos[-2:] += 0.32
    bar_w = 0.80 / n_models

    # Panel (a): Causal AP bars + hollow horizontal tick caps indicating Non-Causal AP
    for i, row in c_df.iterrows():
        ak = row["arch_key"]
        spec = ARCH_SPECS[ak]
        offsets = x_pos + (i - (n_models - 1) / 2.0) * bar_w
        c_vals = [float(row[col]) for col in ap_cols]
        ax_ap.bar(
            offsets,
            c_vals,
            width=bar_w * 0.91,
            color=spec.color,
            edgecolor="white",
            linewidth=0.35,
            label=spec.label,
            zorder=3,
        )
        if cfg.get("show_noncausal_refs", True):
            nc_row = nc_df.iloc[i]
            nc_vals = [float(nc_row[col]) for col in ap_cols]
            for x_o, cv, ncv in zip(offsets, c_vals, nc_vals):
                ax_ap.plot(
                    [x_o, x_o],
                    [cv, ncv],
                    color=spec.color,
                    linewidth=0.55,
                    alpha=0.55,
                    zorder=2,
                )
                ax_ap.plot(
                    [x_o - bar_w * 0.36, x_o + bar_w * 0.36],
                    [ncv, ncv],
                    color=spec.color,
                    linewidth=0.95,
                    alpha=0.90,
                    zorder=4,
                )

    sep_x = 0.5 * (x_pos[4] + x_pos[5])
    ax_ap.axvline(sep_x, color="#666666", linestyle="--", linewidth=0.8, zorder=2)
    ax_ap.set_xticks(x_pos)
    ax_ap.set_xticklabels(cfg["ap_labels"])
    ax_ap.set_ylim(*cfg["ap_ylim"])
    ax_ap.set_ylabel("Average Precision [%]")
    ax_ap.set_title("(a) Causal AP (Ticks: Non-Causal)")
    ax_ap.grid(axis="y", zorder=0)
    ax_ap.spines["top"].set_visible(False)
    ax_ap.spines["right"].set_visible(False)

    # Helper for Panels (b) & (c): Paired Non-Causal (hollow) -> Causal (solid) scaling + arrows
    c_idx = c_df.set_index("arch_key")
    nc_idx = nc_df.set_index("arch_key")

    param_offsets = {
        "logmel": (0, -9, "center", "top"),
        "early_fur4": (0, 6, "center", "bottom"),
        "early_all28": (-2, 6, "center", "bottom"),
        "film_fur4": (0, -9, "center", "top"),
        "film_all28": (2, -10, "center", "top"),
    }
    flop_offsets = {
        "logmel": (-3, -9, "right", "top"),
        "early_fur4": (0, 6, "center", "bottom"),
        "early_all28": (-2, 6, "center", "bottom"),
        "film_fur4": (0, -9, "center", "top"),
        "film_all28": (2, -10, "center", "top"),
    }

    for ax_p, x_col, offsets_dict, x_lbl, p_title, xlim, xticks in [
        (
            ax_par,
            "params_m",
            param_offsets,
            "Parameters [M] (log)",
            "(b) Parameter Scaling",
            (3.0, 900.0),
            [5, 15, 70, 350],
        ),
        (
            ax_flp,
            "gflops_per_sec",
            flop_offsets,
            "Throughput [GFLOP/s] (log)",
            "(c) Compute Scaling",
            (0.07, 130.0),
            [0.1, 1, 10, 60],
        ),
    ]:
        # Family scaling lines (P=4 -> P=28) for both regimes
        for fam_keys, ls in [
            (["early_fur4", "early_all28"], "-"),
            (["film_fur4", "film_all28"], "--"),
        ]:
            if all(k in c_idx.index for k in fam_keys):
                ax_p.plot(
                    [float(nc_idx.loc[k, x_col]) for k in fam_keys],
                    [float(nc_idx.loc[k, "mAP_pct"]) for k in fam_keys],
                    linestyle=ls,
                    color="#BBBBBB",
                    linewidth=0.85,
                    zorder=1,
                )
                ax_p.plot(
                    [float(c_idx.loc[k, x_col]) for k in fam_keys],
                    [float(c_idx.loc[k, "mAP_pct"]) for k in fam_keys],
                    linestyle=ls,
                    color="#666666",
                    linewidth=1.0,
                    zorder=2,
                )

        for ak in ACTIVE_ARCHS:
            spec = ARCH_SPECS[ak]
            x_nc, y_nc = float(nc_idx.loc[ak, x_col]), float(nc_idx.loc[ak, "mAP_pct"])
            x_c, y_c = float(c_idx.loc[ak, x_col]), float(c_idx.loc[ak, "mAP_pct"])

            if cfg.get("show_noncausal_refs", True):
                ax_p.scatter(
                    x_nc,
                    y_nc,
                    s=30,
                    facecolor="white",
                    edgecolor=spec.color,
                    marker=spec.marker,
                    linewidth=0.95,
                    zorder=3,
                )
                ax_p.annotate(
                    "",
                    xy=(x_c, y_c),
                    xytext=(x_nc, y_nc),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.32,head_width=0.18",
                        color=spec.color,
                        lw=0.72,
                        alpha=0.65,
                        shrinkA=3.5,
                        shrinkB=4.0,
                    ),
                    zorder=3,
                )

            ax_p.scatter(
                x_c,
                y_c,
                s=42,
                color=spec.color,
                marker=spec.marker,
                edgecolor="black",
                linewidth=0.55,
                zorder=5,
            )
            dx, dy, ha, va = offsets_dict.get(ak, (4, 4, "left", "bottom"))
            ax_p.annotate(
                spec.short_label,
                xy=(x_c, y_c),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=STYLE_CONFIG["annot_fontsize"] - 0.5,
                color="#222222",
            )

        ax_p.set_xscale("log")
        ax_p.set_xlim(*xlim)
        ax_p.set_xticks(xticks)
        ax_p.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        )
        ax_p.set_ylim(*cfg["pareto_ylim"])
        ax_p.set_xlabel(x_lbl)
        if ax_p is ax_par:
            ax_p.set_ylabel("Macro-AP (mAP) [%]")
        else:
            ax_p.tick_params(axis="y", labelleft=False)
        ax_p.set_title(p_title)
        ax_p.grid(True, which="major", zorder=0)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

    # Shared figure-level legend above all 3 panels
    handles, labels = ax_ap.get_legend_handles_labels()
    if cfg.get("show_noncausal_refs", True):
        handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="white",
                    markeredgecolor="#444444",
                    markeredgewidth=1.0,
                    markersize=5.2,
                    label="Non-Causal (3.0 s)",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#444444",
                    markeredgecolor="black",
                    markeredgewidth=0.6,
                    markersize=5.6,
                    label="Causal (10 ms)",
                ),
            ]
        )
        labels.extend(["Non-Causal (3.0 s)", "Causal (10 ms)"])

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=len(handles),
        frameon=False,
        handlelength=1.2,
        columnspacing=0.95,
        fontsize=STYLE_CONFIG["legend_fontsize"] - 0.2,
    )
    return fig


if IN_INTERACTIVE:
    _fig1 = plot_causal_ap_and_pareto(TABLES["causal_df"], TABLES["noncausal_df"])
    save_and_show_figure(_fig1, FIG1_CONFIG["filename"])


#%% Cell 5: Figure 2 — 2x5 Causal Confusion Matrices & Direct Causal-minus-Non-Causal Shift
def plot_causal_confusion_matrices(
    paired_runs: dict[str, dict[str, dict[str, Any]]],
    cfg: dict[str, Any] = FIG2_CONFIG,
) -> plt.Figure:
    """Plots Row 1: 1x5 Causal Confusion Matrices [%]; Row 2: Causal - Non-Causal Recall Shift [pp]."""
    apply_publication_style()
    archs = cfg["archs"]
    n_models = len(archs)
    include_delta = bool(cfg.get("include_delta_row", True))
    n_rows = 2 if include_delta else 1
    fsize = cfg["figsize_2row"] if include_delta else cfg["figsize_1row"]

    fig, axes = plt.subplots(
        n_rows,
        n_models,
        figsize=fsize,
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.06, "hspace": 0.35},
    )
    if n_rows == 1:
        axes = np.asarray([axes])
    if n_models == 1:
        axes = axes[:, None]

    last_im_top = None
    last_im_bot = None
    diff_vmin, diff_vmax = cfg["diff_vlim"]

    for idx, ak in enumerate(archs):
        spec = ARCH_SPECS[ak]
        c_cm = paired_runs["causal"][ak]["cm"]
        nc_cm = paired_runs["noncausal"][ak]["cm"]
        c_d = compute_cm_derived_metrics(c_cm)
        nc_d = compute_cm_derived_metrics(nc_cm)

        c_f = c_cm.astype(np.float64)
        nc_f = nc_cm.astype(np.float64)
        c_mat = 100.0 * _safe_div(c_f, c_f.sum(axis=1, keepdims=True))
        nc_mat = 100.0 * _safe_div(nc_f, nc_f.sum(axis=1, keepdims=True))

        # --- Top Row: Strictly Causal Row-Normalized Confusion Matrix ---
        ax_t = axes[0, idx]
        last_im_top = ax_t.imshow(
            c_mat, interpolation="nearest", cmap=cfg["cmap"], vmin=0.0, vmax=100.0
        )
        ax_t.set_title(
            f"{spec.short_label} (Causal)\nAcc {c_d['accuracy_pct']:.1f}% | Bal {c_d['balanced_acc_pct']:.1f}%",
            fontsize=5.95,
            linespacing=1.15,
            pad=3.5,
        )
        ax_t.set_yticks(range(5))
        if idx == 0:
            ax_t.set_yticklabels(
                [f"{k} ({p:.1f}%)" for k, p in zip(CLASS_LABELS, c_d["true_dist_pct"])]
            )
            ax_t.set_ylabel("True $K$ (Share)")
        else:
            ax_t.tick_params(axis="y", length=2)

        for r_i in range(5):
            for c_i in range(5):
                val = c_mat[r_i, c_i]
                ax_t.text(
                    c_i,
                    r_i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    color="white" if val > 55.0 else "black",
                    fontsize=cfg["cell_fontsize"],
                    fontweight="bold" if r_i == c_i else "normal",
                )

        if not include_delta:
            ax_t.set_xticks(range(5))
            ax_t.set_xticklabels(CLASS_LABELS)
            ax_t.set_xlabel("Predicted $K$")
            continue

        # --- Bottom Row: Direct Causal - Non-Causal Row-Recall Shift [pp] ---
        ax_b = axes[1, idx]
        diff_mat = c_mat - nc_mat
        last_im_bot = ax_b.imshow(
            diff_mat,
            interpolation="nearest",
            cmap=cfg["diff_cmap"],
            vmin=diff_vmin,
            vmax=diff_vmax,
        )
        d_acc = c_d["accuracy_pct"] - nc_d["accuracy_pct"]
        d_bal = c_d["balanced_acc_pct"] - nc_d["balanced_acc_pct"]
        ax_b.set_title(
            f"{spec.short_label} ($\\Delta$ C$-$NC)\n$\\Delta$Acc {d_acc:+.1f} | $\\Delta$Bal {d_bal:+.1f}",
            fontsize=5.8,
            linespacing=1.12,
            pad=3.0,
        )
        ax_b.set_xticks(range(5))
        ax_b.set_xticklabels(CLASS_LABELS)
        ax_b.set_xlabel("Predicted $K$")
        if idx == 0:
            ax_b.set_ylabel("True $K$ (Share)")
        else:
            ax_b.tick_params(axis="y", length=2)

        for r_i in range(5):
            for c_i in range(5):
                val = diff_mat[r_i, c_i]
                ax_b.text(
                    c_i,
                    r_i,
                    f"{val:+.1f}",
                    ha="center",
                    va="center",
                    color="white" if abs(val) > 0.55 * diff_vmax else "black",
                    fontsize=cfg["cell_fontsize"] - 0.15,
                    fontweight="bold" if r_i == c_i else "normal",
                )

    cbar_t = fig.colorbar(last_im_top, ax=list(axes[0, :]), fraction=0.012, pad=0.015)
    cbar_t.set_label("Causal Recall [%]", fontsize=STYLE_CONFIG["label_fontsize"] - 0.6)
    if include_delta and last_im_bot is not None:
        cbar_b = fig.colorbar(last_im_bot, ax=list(axes[1, :]), fraction=0.012, pad=0.015)
        cbar_b.set_label("$\\Delta$ Recall (C$-$NC) [pp]", fontsize=STYLE_CONFIG["label_fontsize"] - 0.6)
    return fig


if IN_INTERACTIVE:
    _fig2 = plot_causal_confusion_matrices(PAIRED_RUNS)
    save_and_show_figure(_fig2, FIG2_CONFIG["filename"])


#%% Cell 6: Figure 3 — Causal Event Chattering, Delay Shift & Paired NC-vs-Causal Timelines
def plot_causal_events_and_timeline(
    causal_df: pd.DataFrame,
    noncausal_df: pd.DataFrame,
    paired_runs: dict[str, dict[str, dict[str, Any]]],
    cfg: dict[str, Any] = FIG3_CONFIG,
) -> plt.Figure:
    """Plots (a) Event P/R/F1 & FP/GT vs NC, (b) Causal Delay Violins + NC medians, (c) Paired timelines."""
    apply_publication_style()
    fig = plt.figure(figsize=cfg["figsize"])
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.46], hspace=0.44)
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.28)
    ax_prf = fig.add_subplot(top_gs[0])
    ax_del = fig.add_subplot(top_gs[1])

    c_df = causal_df.set_index("arch_key").loc[ACTIVE_ARCHS].reset_index()
    nc_df = noncausal_df.set_index("arch_key").loc[ACTIVE_ARCHS].reset_index()
    x = np.arange(len(c_df), dtype=np.float64)
    bw = 0.25
    show_nc = bool(cfg.get("show_noncausal_refs", True))

    use_exact_bars = str(cfg.get("event_match_mode", "dir")) == "exact"
    p_col = "Exact_Event_P_pct" if use_exact_bars else "Event_P_pct"
    r_col = "Exact_Event_R_pct" if use_exact_bars else "Event_R_pct"
    f_col = "Exact_Event_F1_pct" if use_exact_bars else "Event_F1_pct"
    fp_col = "exact_fp_to_gt_ratio" if use_exact_bars else "fp_to_gt_ratio"

    # Panel (a): Causal Event P / R / F1 bars + Non-Causal F1 diamonds & FP/GT shift annotations
    for idx, (col, lbl, col_hex) in enumerate(
        [
            (p_col, "Precision (C)", "#4E79A7"),
            (r_col, "Recall (C)", "#59A14F"),
            (f_col, "F1 (C)", "#E15759"),
        ]
    ):
        ax_prf.bar(
            x + (idx - 1.0) * bw,
            c_df[col].to_numpy(),
            width=bw * 0.90,
            color=col_hex,
            edgecolor="white",
            linewidth=0.35,
            label=lbl,
            zorder=3,
        )

    if show_nc:
        ax_prf.scatter(
            x + 1.0 * bw,
            nc_df[f_col].to_numpy(),
            s=22,
            facecolor="white",
            edgecolor="#9E1B1E",
            marker="D",
            linewidth=1.0,
            label="F1 (NC)",
            zorder=5,
        )
        for i in range(len(x)):
            ax_prf.plot(
                [x[i] + bw, x[i] + bw],
                [float(c_df.loc[i, f_col]), float(nc_df.loc[i, f_col])],
                color="#9E1B1E",
                linestyle=":",
                linewidth=0.75,
                zorder=4,
            )

    for i, row in c_df.iterrows():
        nc_row = nc_df.iloc[i]
        top_y = max(
            float(row[p_col]),
            float(row[r_col]),
            float(row[f_col]),
            float(nc_row[f_col]) if show_nc else 0.0,
        )
        fp_txt = (
            f"FP/GT\n{nc_row[fp_col]:.1f}$\\to${row[fp_col]:.1f}x"
            if show_nc
            else f"FP/GT\n{row[fp_col]:.2f}x"
        )
        ax_prf.text(
            x[i],
            top_y + 1.8,
            fp_txt,
            ha="center",
            va="bottom",
            fontsize=STYLE_CONFIG["annot_fontsize"] - 0.65,
            color="#333333",
            linespacing=0.95,
        )

    ax_prf.set_xticks(x)
    ax_prf.set_xticklabels(
        [ARCH_SPECS[k].short_label for k in c_df["arch_key"]], rotation=15, ha="right"
    )
    ax_prf.set_ylim(0.0, 123.0)
    ax_prf.set_ylabel("Exact Event Metric [%]" if use_exact_bars else "Event Metric [%]")
    ax_prf.set_title("(a) Event Tracking & Chattering Explosion")
    ax_prf.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=4 if show_nc else 3,
        handlelength=1.0,
        columnspacing=0.7,
        fontsize=STYLE_CONFIG["legend_fontsize"] - 0.45,
    )
    ax_prf.grid(axis="y", zorder=0)
    ax_prf.spines["top"].set_visible(False)
    ax_prf.spines["right"].set_visible(False)

    # Panel (b): Causal Exact-Step Signed Delay Split Violins + Non-Causal Median Ticks
    use_exact_del = str(cfg.get("delay_mode", "exact")) == "exact"
    act_key = "exact_delays_act_ms" if use_exact_del else "delays_act_ms"
    deact_key = "exact_delays_deact_ms" if use_exact_del else "delays_deact_ms"
    act_data = [paired_runs["causal"][ak][act_key] for ak in c_df["arch_key"]]
    deact_data = [paired_runs["causal"][ak][deact_key] for ak in c_df["arch_key"]]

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

    iqr_dx = 0.068
    for idx_m, ak in enumerate(c_df["arch_key"]):
        a_arr = act_data[idx_m]
        d_arr = deact_data[idx_m]
        if len(a_arr) > 0:
            q25, med, q75 = np.percentile(a_arr, [25.0, 50.0, 75.0])
            ax_del.plot(
                [x[idx_m] - iqr_dx, x[idx_m] - iqr_dx],
                [q25, q75],
                color="#1F4E78",
                lw=1.5,
                solid_capstyle="round",
                zorder=4,
            )
            ax_del.scatter(
                [x[idx_m] - iqr_dx],
                [med],
                s=11.0,
                facecolor="white",
                edgecolor="#1F4E78",
                lw=0.85,
                zorder=5,
            )
        if len(d_arr) > 0:
            q25, med, q75 = np.percentile(d_arr, [25.0, 50.0, 75.0])
            ax_del.plot(
                [x[idx_m] + iqr_dx, x[idx_m] + iqr_dx],
                [q25, q75],
                color="#A63603",
                lw=1.5,
                solid_capstyle="round",
                zorder=4,
            )
            ax_del.scatter(
                [x[idx_m] + iqr_dx],
                [med],
                s=11.0,
                facecolor="white",
                edgecolor="#A63603",
                lw=0.85,
                zorder=5,
            )
        if show_nc:
            nc_a = paired_runs["noncausal"][ak][act_key]
            nc_d = paired_runs["noncausal"][ak][deact_key]
            if len(nc_a) > 0:
                ax_del.scatter(
                    [x[idx_m] - 0.17],
                    [float(np.median(nc_a))],
                    s=14.0,
                    marker="D",
                    facecolor="white",
                    edgecolor="#1F4E78",
                    lw=0.85,
                    zorder=5,
                )
            if len(nc_d) > 0:
                ax_del.scatter(
                    [x[idx_m] + 0.17],
                    [float(np.median(nc_d))],
                    s=14.0,
                    marker="D",
                    facecolor="white",
                    edgecolor="#A63603",
                    lw=0.85,
                    zorder=5,
                )

    ax_del.axhline(0.0, color="#333333", linestyle="--", linewidth=0.75, zorder=1)
    ax_del.axhline(1000.0, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
    ax_del.set_xticks(x)
    ax_del.set_xticklabels(
        [ARCH_SPECS[k].short_label for k in c_df["arch_key"]], rotation=15, ha="right"
    )
    ax_del.set_xlim(-0.55, len(c_df) - 0.45)
    ax_del.set_ylim(*cfg["delay_ylim_ms"])
    ax_del.set_yticks([0, 250, 500, 750, 1000])
    ax_del.set_ylabel(
        "Exact Signed Delay $\\Delta t_e$ [ms]"
        if use_exact_del
        else "Signed Delay $\\Delta t_e$ [ms]"
    )
    ax_del.set_title("(b) Causal Delay Shift (Diamonds: NC Med.)")
    del_handles: list[Any] = [
        Patch(facecolor="#6BAED6", edgecolor="#1F4E78", label="Act. (left)"),
        Patch(facecolor="#FDAE6B", edgecolor="#A63603", label="Deact. (right)"),
    ]
    if show_nc:
        del_handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor="white",
                markeredgecolor="#444444",
                markersize=4.5,
                label="NC Med.",
            )
        )
    ax_del.legend(
        handles=del_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=len(del_handles),
        handlelength=1.0,
        columnspacing=0.75,
        fontsize=STYLE_CONFIG["legend_fontsize"] - 0.45,
    )
    ax_del.grid(axis="y", zorder=0)
    ax_del.spines["top"].set_visible(False)
    ax_del.spines["right"].set_visible(False)

    # Panel (c): Paired Non-Causal (dashed dark) vs Strictly Causal (solid colored) Stitched Timelines
    tl_archs = cfg["timeline_archs"]
    rec_id = cfg["timeline_recording_id"]
    mic_idx = int(cfg["timeline_single_ch_mic"])
    t0_s, t1_s = cfg["timeline_window_s"]
    bot_gs = outer[1].subgridspec(len(tl_archs), 1, hspace=0.14)
    tl_axes = [fig.add_subplot(bot_gs[i]) for i in range(len(tl_archs))]

    for idx, (ax, ak) in enumerate(zip(tl_axes, tl_archs)):
        if idx > 0:
            ax.sharex(tl_axes[0])
        spec = ARCH_SPECS[ak]
        c_rec = load_recording_timeline_from_npz(
            paired_runs["causal"][ak], recording_id=rec_id, single_ch_mic=mic_idx
        )
        nc_rec = load_recording_timeline_from_npz(
            paired_runs["noncausal"][ak], recording_id=rec_id, single_ch_mic=mic_idx
        )

        targets = c_rec["targets"]
        t_axis = np.arange(len(targets), dtype=np.float64) * float(c_rec["frame_shift_s"])
        mask = (t_axis >= t0_s) & (t_axis <= t1_s)
        t_w = t_axis[mask] - t0_s
        gt_w = targets[mask]
        c_pr = c_rec["preds"][mask]
        nc_pr = nc_rec["preds"][mask]

        ax.fill_between(t_w, 0, gt_w, step="post", color="#DCDCDC", alpha=0.88, zorder=1)
        ax.step(t_w, gt_w, where="post", color="#777777", linewidth=0.70, zorder=2)
        if show_nc:
            ax.step(
                t_w,
                nc_pr,
                where="post",
                color="#222222",
                linestyle="--",
                linewidth=0.80,
                alpha=0.72,
                zorder=3,
            )
        ax.step(t_w, c_pr, where="post", color=spec.color, linewidth=1.05, zorder=4)

        ax.set_ylim(-0.15, 4.82)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlim(0.0, t1_s - t0_s)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx < len(tl_archs) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(
                f"Elapsed Time from $t = {t0_s:.0f}\\,\\mathrm{{s}}$ [s] (AMI {rec_id})"
            )

        c_acc = 100.0 * float(np.mean(c_pr == gt_w))
        nc_acc = 100.0 * float(np.mean(nc_pr == gt_w))
        c_tr = int(np.sum(np.abs(np.diff(c_pr, prepend=c_pr[:1]))))
        nc_tr = int(np.sum(np.abs(np.diff(nc_pr, prepend=nc_pr[:1]))))
        gt_tr = int(np.sum(np.abs(np.diff(gt_w, prepend=gt_w[:1]))))
        badge = (
            f"{spec.label} | Acc: NC {nc_acc:.1f}% $\\to$ C {c_acc:.1f}% | "
            f"Trans: NC {nc_tr} $\\to$ C {c_tr} (GT {gt_tr})"
            if show_nc
            else f"{spec.label} (Causal) | Acc {c_acc:.1f}% | Trans {c_tr} vs. GT {gt_tr}"
        )
        ax.text(
            0.992,
            0.94,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=STYLE_CONFIG["annot_fontsize"] - 0.15,
            bbox=dict(
                boxstyle="round,pad=0.17",
                facecolor="white",
                edgecolor="#CCCCCC",
                alpha=0.93,
            ),
        )

    tl_axes[0].set_title(
        "(c) Stitched Frame Predictions $\\widehat{K}_t$ (Solid: Causal 10 ms; Dashed: Non-Causal 3.0 s; Shaded: GT $K_t$)"
    )
    tl_axes[len(tl_archs) // 2].set_ylabel("Speakers")
    return fig


if IN_INTERACTIVE:
    _fig3 = plot_causal_events_and_timeline(
        TABLES["causal_df"], TABLES["noncausal_df"], PAIRED_RUNS
    )
    save_and_show_figure(_fig3, FIG3_CONFIG["filename"])


#%% Cell 7: Figure 4 (Extra Analysis Dashboard) — Detailed Causal-minus-Non-Causal Breakdown
def plot_causalization_delta_dashboard(
    causal_df: pd.DataFrame,
    noncausal_df: pd.DataFrame,
    causal_trans_df: pd.DataFrame,
    noncausal_trans_df: pd.DataFrame,
    cfg: dict[str, Any] = FIG4_CONFIG,
) -> plt.Figure:
    """Plots 2x2 deep-dive of Causal - Non-Causal deltas across classes and transition steps."""
    apply_publication_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=cfg["figsize"],
        gridspec_kw={"hspace": 0.42, "wspace": 0.26},
    )
    ax_dap, ax_drec, ax_dtr, ax_inf = axes.ravel()

    c_df = causal_df.set_index("arch_key").loc[ACTIVE_ARCHS]
    nc_df = noncausal_df.set_index("arch_key").loc[ACTIVE_ARCHS]
    n_m = len(ACTIVE_ARCHS)

    # Panel (a): Delta AP per speaker count (C - NC) [pp]
    ap_keys = ["AP_0spk_pct", "AP_1spk_pct", "AP_2spk_pct", "AP_3spk_pct", "AP_4spk_pct", "mAP_pct", "AP_OSD_pct"]
    ap_lbls = ["AP0", "AP1", "AP2", "AP3", "AP4", "mAP", "OSD"]
    x_a = np.arange(len(ap_keys), dtype=np.float64)
    bw_a = 0.78 / n_m
    for i, ak in enumerate(ACTIVE_ARCHS):
        spec = ARCH_SPECS[ak]
        vals = [float(c_df.loc[ak, k] - nc_df.loc[ak, k]) for k in ap_keys]
        ax_dap.bar(
            x_a + (i - (n_m - 1) / 2.0) * bw_a,
            vals,
            width=bw_a * 0.90,
            color=spec.color,
            label=spec.short_label,
            zorder=3,
        )
    ax_dap.axhline(0.0, color="#333333", lw=0.7)
    ax_dap.set_xticks(x_a)
    ax_dap.set_xticklabels(ap_lbls)
    ax_dap.set_ylabel("$\\Delta$ AP (C $-$ NC) [pp]")
    ax_dap.set_title("(a) Threshold-Free AP Drop Under Causalization")

    # Panel (b): Delta Class Recall per true speaker count (C - NC) [pp]
    rec_keys = [f"recall_{k}_pct" for k in range(5)] + ["Accuracy_pct", "Balanced_Acc_pct"]
    rec_lbls = ["$K=0$", "$K=1$", "$K=2$", "$K=3$", "$K=4$", "Acc", "Bal"]
    x_r = np.arange(len(rec_keys), dtype=np.float64)
    for i, ak in enumerate(ACTIVE_ARCHS):
        spec = ARCH_SPECS[ak]
        vals = [float(c_df.loc[ak, k] - nc_df.loc[ak, k]) for k in rec_keys]
        ax_drec.bar(
            x_r + (i - (n_m - 1) / 2.0) * bw_a,
            vals,
            width=bw_a * 0.90,
            color=spec.color,
            zorder=3,
        )
    ax_drec.axhline(0.0, color="#333333", lw=0.7)
    ax_drec.set_xticks(x_r)
    ax_drec.set_xticklabels(rec_lbls)
    ax_drec.set_ylabel("$\\Delta$ Recall / Acc [pp]")
    ax_drec.set_title("(b) Hard-Decision Recall Shift by Speaker Count")

    # Panel (c): Exact-Step Transition F1 (0->1 .. 4->3) Causal vs Non-Causal for Early (P=4) & LogMel
    x_t = np.arange(len(TRANSITION_STEPS), dtype=np.float64)
    bw_t = 0.19
    for idx_k, (ak, ls_nc) in enumerate([("logmel", "//"), ("early_fur4", "//")]):
        spec = ARCH_SPECS[ak]
        nc_sub = noncausal_trans_df[noncausal_trans_df["arch_key"] == ak].set_index("step").reindex(TRANSITION_STEPS)
        c_sub = causal_trans_df[causal_trans_df["arch_key"] == ak].set_index("step").reindex(TRANSITION_STEPS)
        off_nc = x_t + (2 * idx_k - 1.5) * bw_t
        off_c = x_t + (2 * idx_k - 0.5) * bw_t
        ax_dtr.bar(
            off_nc,
            nc_sub["f1_pct"].to_numpy(),
            width=bw_t * 0.90,
            facecolor="white",
            edgecolor=spec.color,
            hatch=ls_nc,
            linewidth=0.8,
            label=f"{spec.short_label} (NC)",
            zorder=3,
        )
        ax_dtr.bar(
            off_c,
            c_sub["f1_pct"].to_numpy(),
            width=bw_t * 0.90,
            color=spec.color,
            label=f"{spec.short_label} (C)",
            zorder=3,
        )
    ax_dtr.set_xticks(x_t)
    ax_dtr.set_xticklabels([f"${s.replace('->', r'\to ')}$" for s in TRANSITION_STEPS], rotation=22, ha="right")
    ax_dtr.set_ylim(0.0, 69.5)
    ax_dtr.set_ylabel("Exact-Step Event F1 [%]")
    ax_dtr.set_title("(c) Elementary Transition F1 (NC vs. Causal)")
    ax_dtr.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.9)

    # Panel (d): Total Emitted Predicted Transitions / GT (Pred/GT) Non-Causal vs Causal
    x_m = np.arange(n_m, dtype=np.float64)
    ax_inf.bar(
        x_m - 0.18,
        [float(nc_df.loc[ak, "pred_to_gt_ratio"]) for ak in ACTIVE_ARCHS],
        width=0.34,
        color="#A6CEE3",
        edgecolor="#1F78B4",
        lw=0.7,
        label="Non-Causal ($T_{\\mathrm{sub}}=10$)",
        zorder=3,
    )
    ax_inf.bar(
        x_m + 0.18,
        [float(c_df.loc[ak, "pred_to_gt_ratio"]) for ak in ACTIVE_ARCHS],
        width=0.34,
        color="#FB9A99",
        edgecolor="#E31A1C",
        lw=0.7,
        label="Causal ($T_{\\mathrm{sub}}=1$)",
        zorder=3,
    )
    ax_inf.axhline(1.0, color="#333333", linestyle="--", lw=0.75)
    ax_inf.set_xticks(x_m)
    ax_inf.set_xticklabels([ARCH_SPECS[ak].short_label for ak in ACTIVE_ARCHS], rotation=15, ha="right")
    ax_inf.set_ylabel("Emitted Transitions / GT [$\\times$]")
    ax_inf.set_title("(d) Total Raw Emitted Transitions vs. Ground Truth")
    ax_inf.legend(loc="upper left", frameon=False, fontsize=6.1)

    for ax in axes.ravel():
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax_dap.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(handles),
        frameon=False,
        fontsize=6.6,
    )
    return fig


if IN_INTERACTIVE:
    _fig4 = plot_causalization_delta_dashboard(
        TABLES["causal_df"],
        TABLES["noncausal_df"],
        TABLES["causal_trans_df"],
        TABLES["noncausal_trans_df"],
    )
    save_and_show_figure(
        _fig4,
        FIG4_CONFIG["filename"],
        save_to_paper=bool(FIG4_CONFIG.get("save_to_paper", False)),
    )


#%% Cell 8: Batch CLI Runner & Interactive Customization Recipes
def run_all(
    show: bool = False,
    recompute: bool = False,
) -> dict[str, Any]:
    """Executes extraction, verification, table export, and all figure renders."""
    paired_runs = load_paired_runs(ACTIVE_ARCHS, recompute=recompute)
    tables = export_causal_and_comparison_tables(paired_runs, ACTIVE_ARCHS)

    log.info("=== STRICTLY CAUSAL BASELINES SUMMARY (RAW, SUBSAMPLE=1, 10 ms LATENCY) ===")
    cols_c = [
        "label",
        "params_m",
        "gflops_per_sec",
        "rtf_cpu_1t_stitched",
        "mAP_pct",
        "AP_OSD_pct",
        "Accuracy_pct",
        "Balanced_Acc_pct",
        "MAE",
        "Event_F1_pct",
        "Exact_Event_F1_pct",
        "exact_fp_to_gt_ratio",
        "Exact_Abs_Delay_ms",
    ]
    print(tables["causal_df"][cols_c].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    log.info("=== DIRECT CAUSAL vs. NON-CAUSAL DELTAS ===")
    cols_d = [
        "label",
        "params_ratio",
        "gflops_ratio",
        "delta_mAP_pp",
        "delta_AP_OSD_pp",
        "delta_Acc_pp",
        "delta_BalAcc_pp",
        "delta_ExF1_pp",
        "PredGT_nc",
        "PredGT_c",
        "ExFPGT_nc",
        "ExFPGT_c",
    ]
    print(tables["comp_df"][cols_d].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    saved: list[Path] = []
    f1 = plot_causal_ap_and_pareto(tables["causal_df"], tables["noncausal_df"])
    saved.extend(save_and_show_figure(f1, FIG1_CONFIG["filename"], show_inline=show))

    f2 = plot_causal_confusion_matrices(paired_runs)
    saved.extend(save_and_show_figure(f2, FIG2_CONFIG["filename"], show_inline=show))

    f3 = plot_causal_events_and_timeline(
        tables["causal_df"], tables["noncausal_df"], paired_runs
    )
    saved.extend(save_and_show_figure(f3, FIG3_CONFIG["filename"], show_inline=show))

    f4 = plot_causalization_delta_dashboard(
        tables["causal_df"],
        tables["noncausal_df"],
        tables["causal_trans_df"],
        tables["noncausal_trans_df"],
    )
    saved.extend(
        save_and_show_figure(
            f4,
            FIG4_CONFIG["filename"],
            save_to_paper=bool(FIG4_CONFIG.get("save_to_paper", False)),
            show_inline=show,
        )
    )

    if not show:
        plt.close("all")

    log.info("Saved %d figure files and LaTeX tables in %s", len(saved), TABLES_DIR)
    return {"paired_runs": paired_runs, "tables": tables, "saved_figures": saved}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze strictly causal Cornell baselines & compare to non-causal runs."
    )
    parser.add_argument("--show", action="store_true", help="Display figures interactively.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Re-parse checkpoints and event CSVs to refresh local cache.",
    )
    return parser.parse_args()


if __name__ == "__main__" and not IN_INTERACTIVE:
    _args = _parse_args()
    run_all(show=_args.show, recompute=_args.recompute)

# ------------------------------------------------------------------------------
# Interactive Quick-Customization Examples (Uncomment in Interactive Window):
# ------------------------------------------------------------------------------
# # 1) Switch Figure 3(a) to Exact-Step bars instead of Direction-Matched bars:
# _cfg3 = {**FIG3_CONFIG, "event_match_mode": "exact"}
# save_and_show_figure(
#     plot_causal_events_and_timeline(TABLES["causal_df"], TABLES["noncausal_df"], PAIRED_RUNS, _cfg3),
#     "fig_cornell_causal_events_timeline_exact",
#     save_to_paper=False,
# )
#
# # 2) Inspect another AMI test recording or 20 s window in the paired NC-vs-Causal timeline:
# _cfg_tl = {**FIG3_CONFIG, "timeline_recording_id": "ES2004c_Array1", "timeline_window_s": (300.0, 320.0)}
# save_and_show_figure(
#     plot_causal_events_and_timeline(TABLES["causal_df"], TABLES["noncausal_df"], PAIRED_RUNS, _cfg_tl),
#     "fig_cornell_causal_timeline_ES2004c",
#     save_to_paper=False,
# )
#
# # 3) Render a Causal-only 1x5 confusion matrix row without the bottom delta row:
# save_and_show_figure(
#     plot_causal_confusion_matrices(PAIRED_RUNS, {**FIG2_CONFIG, "include_delta_row": False}),
#     "fig_cornell_causal_confmats_1row",
#     save_to_paper=False,
# )
