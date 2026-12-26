#%% [markdown]
# # Forensic Comparison: Cornell et al. (2022) vs. MuSE-Toolbox Non-Causal Baselines
#
# Interactive (`#%%` cells) AND CLI-runnable script to rigorously quantify and
# visualize every scoring, label, dataset, loss, and architectural difference
# between Cornell et al. (2020/2022; `OSDC` repository) and our non-causal
# AMI baseline reproductions (`LogMel`, `Early P=4`, `Late FiLM P=4`).
#
# Outputs:
#   - 7 quantitative CSV tables in `outputs/analysis/cornell_vs_ours_investigation/tables/`
#   - 4 publication-grade PDF + PNG figures in
#     `documents/source_counting/journal3_wGMSC_Transformer/figures_cornell_investigation/`
#
# Non-destructive: reads existing `test_frame_outputs.npz` files and raw AMI XML
# annotations without modifying any model outputs, configs, or library code.

#%% Cell 1: Imports, Logging & Centralized Configuration
from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib

if not ("ipykernel" in sys.modules or "VSCODE_PID" in os.environ):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scipy.special
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path("/data4/Henri/MuSE-Toolbox")
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from muse_toolbox.data.databases.ami_label_parsers import (
    AMISegmentsXMLParser,
    AMIWordsXMLParser,
)

log = logging.getLogger(__name__)

AMI_ROOT = PROJECT_ROOT / "data/databases/ami"
AMI_SEGMENTS_DIR = AMI_ROOT / "Annotations_1.6.2_manual/segments"
RUNS_BASE_DIR = PROJECT_ROOT / "outputs/source_counting/J3_cornell_ami_baselines"
OUT_BASE_DIR = PROJECT_ROOT / "outputs/analysis/cornell_vs_ours_investigation"
CACHE_DIR = OUT_BASE_DIR / "cache"
TABLES_DIR = OUT_BASE_DIR / "tables"
FIGURES_DIR = (
    PROJECT_ROOT
    / "documents/source_counting/journal3_wGMSC_Transformer/figures_cornell_investigation"
)

FS_HZ: int = 16000
HOP_SAMPLES: int = 160
FRAME_SHIFT_S: float = 0.01
NUM_CLASSES: int = 5

VAL_MEETINGS: list[str] = [
    "ES2011a", "ES2011b", "ES2011c", "ES2011d",
    "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011",
    "IS1008a", "IS1008b", "IS1008c", "IS1008d",
    "TS3004a", "TS3004b", "TS3004c", "TS3004d",
]

TEST_MEETINGS: list[str] = [
    "EN2002a", "EN2002b", "EN2002c", "EN2002d",
    "ES2004a", "ES2004b", "ES2004c", "ES2004d",
    "IS1009a", "IS1009b", "IS1009c", "IS1009d",
    "TS3003a", "TS3003b", "TS3003c", "TS3003d",
]

ROOM_GROUPS: list[tuple[str, str, str]] = [
    ("EN", "EN2002 (Edin. 8+8)", "EN2002a-d\n(8+8 ch)"),
    ("ES", "ES2004 (Edin. 8+8)", "ES2004a-d\n(8+8 ch)"),
    ("IS", "IS1009 (Idiap 8+4)", "IS1009a-d\n(8+4 ch)"),
    ("TS", "TS3003 (TNO 8+10)", "TS3003a-d\n(8+10 lin)"),
]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and path configuration for a stored non-causal baseline run."""

    key: str
    rel_dir: str
    label: str
    short_label: str
    color: str
    marker: str
    is_single_channel: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "logmel": ModelSpec(
        key="logmel",
        rel_dir="ami_8ch_logmel_transformer_noncausal/2026-12-02_11-10-33",
        label="LogMel (1-ch)",
        short_label="LogMel",
        color="#4D4D4D",
        marker="o",
        is_single_channel=True,
    ),
    "early_fur4": ModelSpec(
        key="early_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_early_noncausal/2026-12-03_15-19-56",
        label="Early Fusion (P=4)",
        short_label="Early (P=4)",
        color="#2B83BA",
        marker="s",
        is_single_channel=False,
    ),
    "film_fur4": ModelSpec(
        key="film_fur4",
        rel_dir="ami_8ch_logmel+csipd_fur4_transformer_film_noncausal/2026-12-03_16-38-55",
        label="Late FiLM (P=4)",
        short_label="FiLM (P=4)",
        color="#E66100",
        marker="^",
        is_single_channel=False,
    ),
    "early_all28": ModelSpec(
        key="early_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_early_noncausal/2026-12-02_11-10-35",
        label="Early Fusion (P=28)",
        short_label="Early (P=28)",
        color="#0B3C68",
        marker="D",
        is_single_channel=False,
    ),
    "film_all28": ModelSpec(
        key="film_all28",
        rel_dir="ami_8ch_logmel+csipd_transformer_film_noncausal/2026-12-02_11-10-37",
        label="Late FiLM (P=28)",
        short_label="FiLM (P=28)",
        color="#9E1B1E",
        marker="v",
        is_single_channel=False,
    ),
}

PRIMARY_MODELS: list[str] = ["logmel", "early_fur4", "film_fur4"]

# Literature values published in Cornell et al. (2022) Tables 1, 6, 10, 11, 12.
CORNELL_2022_LIT: dict[str, dict[str, float]] = {
    "logmel": {
        "AP_0spk": 50.9,
        "AP_1spk": 87.2,
        "AP_2spk": 41.8,
        "AP_3spk": 11.2,
        "AP_4spk": 0.03,
        "mAP": (50.9 + 87.2 + 41.8 + 11.2 + 0.03) / 5.0,
        "AP_VAD": 98.5,
        "AP_OSD": 57.8,
    },
    "early_fur4": {
        "AP_VAD": 98.7,
        "AP_OSD": 58.9,
    },
    "film_fur4": {
        "AP_0spk": 52.9,
        "AP_1spk": 88.4,
        "AP_2spk": 45.1,
        "AP_3spk": 12.7,
        "AP_4spk": 0.03,
        "mAP": (52.9 + 88.4 + 45.1 + 12.7 + 0.03) / 5.0,
        "AP_VAD": 98.7,
        "AP_OSD": 60.4,
    },
}

CORNELL_CLASS_WEIGHTS = np.array([1.0, 2.13, 6.89, 20.0, 115.0], dtype=np.float64)

STYLE_CONFIG: dict[str, Any] = {
    "font_family": "serif",
    "base_fontsize": 8.5,
    "title_fontsize": 9.0,
    "label_fontsize": 8.5,
    "tick_fontsize": 7.5,
    "legend_fontsize": 7.5,
    "annot_fontsize": 7.0,
    "preview_dpi": 300,
}


def setup_logging(verbose: bool = False) -> None:
    """Configures root logger cleanly without duplicate handlers."""
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    else:
        root.setLevel(level)


def apply_publication_style(cfg: dict[str, Any] = STYLE_CONFIG) -> None:
    """Applies consistent publication-ready Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": cfg["font_family"],
            "font.size": cfg["base_fontsize"],
            "axes.titlesize": cfg["title_fontsize"],
            "axes.labelsize": cfg["label_fontsize"],
            "xtick.labelsize": cfg["tick_fontsize"],
            "ytick.labelsize": cfg["tick_fontsize"],
            "legend.fontsize": cfg["legend_fontsize"],
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    """Saves a figure as both vector PDF and 300-DPI PNG."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=int(STYLE_CONFIG["preview_dpi"]))
    log.info("Saved figure: %s (.pdf & .png)", stem)
    return [pdf_path, png_path]


#%% Cell 2: Exact Vectorized AP Engine & Cornell Table 1 Verification
def fast_binary_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Computes exact scikit-learn-equivalent Average Precision via vectorized sort.

    Implements Cornell et al. (2022) Eq. (4) ``sum_k (R_k - R_{k-1}) * P_k`` while
    handling tied prediction scores identically to
    ``sklearn.metrics.average_precision_score``.

    Args:
        y_true (np.ndarray): Binary ground-truth labels in ``{0, 1}`` of shape ``(N,)``.
        y_score (np.ndarray): Continuous prediction scores (probabilities or logits)
            of shape ``(N,)``.

    Returns:
        float: Average Precision in ``[0.0, 1.0]`` (returns ``0.0`` if zero positives).
    """
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    n = y_t.shape[0]
    if n == 0:
        return 0.0

    # Mergesort descending gives deterministic behavior and matches sklearn's tie grouping.
    desc_idx = np.argsort(-y_s, kind="mergesort")
    y_s_sorted = y_s[desc_idx]
    y_t_sorted = y_t[desc_idx]

    distinct_idx = np.where(np.diff(y_s_sorted) != 0.0)[0]
    threshold_idxs = np.r_[distinct_idx, n - 1]

    tps = np.cumsum(y_t_sorted, dtype=np.float64)[threshold_idxs]
    total_pos = float(tps[-1])
    if total_pos <= 0.0:
        return 0.0

    counts = (threshold_idxs + 1).astype(np.float64)
    precision = tps / counts
    recall = tps / total_pos
    recall_prev = np.empty_like(recall)
    recall_prev[0] = 0.0
    if recall.size > 1:
        recall_prev[1:] = recall[:-1]
    return float(np.sum((recall - recall_prev) * precision))


def verify_fast_binary_ap() -> None:
    """Asserts ``fast_binary_ap`` matches ``sklearn.metrics.average_precision_score``."""
    rng = np.random.default_rng(12345)
    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "random_continuous",
            (rng.random(5000) < 0.08).astype(np.int64),
            rng.normal(size=5000),
        ),
        (
            "heavy_float16_ties",
            (rng.random(5000) < 0.03).astype(np.int64),
            rng.normal(size=5000).astype(np.float16).astype(np.float64),
        ),
        (
            "all_constant_zero",
            (rng.random(2000) < 0.01).astype(np.int64),
            np.zeros(2000, dtype=np.float64),
        ),
        (
            "single_positive_last",
            np.r_[np.zeros(1999, dtype=np.int64), 1],
            np.r_[np.linspace(1.0, 0.0, 1999), 0.0],
        ),
    ]
    max_err = 0.0
    for name, yt, ys in cases:
        ap_fast = fast_binary_ap(yt, ys)
        ap_sk = float(average_precision_score(yt, ys))
        err = abs(ap_fast - ap_sk)
        max_err = max(max_err, err)
        if err > 1e-11:
            raise AssertionError(
                f"fast_binary_ap mismatch on {name}: fast={ap_fast}, sk={ap_sk}, err={err}"
            )
    log.info("Verified fast_binary_ap vs sklearn (max abs diff = %.2e < 1e-11).", max_err)


def eval_multiclass_ap_arrays(
    score_list: list[np.ndarray],
    target_list: list[np.ndarray],
    *,
    pooled: bool,
    inject_last_4: bool = False,
    skip_empty_k: bool = False,
) -> dict[str, float]:
    """Computes AP_0..4, mAP, AP_VAD, AP_OSD in percent from score/target sequence lists.

    Args:
        score_list (list[np.ndarray]): Sequence of ``(T_i, 5)`` score matrices
            (softmax probabilities or raw logits).
        target_list (list[np.ndarray]): Sequence of ``(T_i,)`` integer targets.
        pooled (bool): If ``True``, concatenates all sessions before AP computation
            (micro-pooled); if ``False``, computes per-session AP and averages.
        inject_last_4 (bool, optional): Reproduces Cornell ``score_ap.py:41`` by
            overwriting the final frame target of each session with ``4``.
        skip_empty_k (bool, optional): When ``pooled=False``, skips sessions with 0
            positive frames instead of assigning ``0.0``. Defaults to ``False``.

    Returns:
        dict[str, float]: Dictionary with ``AP_0spk``..``AP_4spk``, ``mAP``,
            ``AP_VAD``, and ``AP_OSD`` in percentage points (0..100).
    """
    aligned_scores: list[np.ndarray] = []
    aligned_targets: list[np.ndarray] = []
    for s_arr, t_arr in zip(score_list, target_list):
        t_cur = np.asarray(t_arr, dtype=np.int64).copy()
        if inject_last_4 and t_cur.size > 0:
            t_cur[-1] = 4
        ml = min(int(s_arr.shape[0]), int(t_cur.shape[0]))
        if ml <= 0:
            continue
        aligned_scores.append(np.asarray(s_arr[:ml], dtype=np.float64))
        aligned_targets.append(t_cur[:ml])

    if pooled:
        scores_cat = np.concatenate(aligned_scores, axis=0)
        targets_cat = np.concatenate(aligned_targets, axis=0)
        out: dict[str, float] = {}
        aps: list[float] = []
        for k in range(NUM_CLASSES):
            yk = (targets_cat == k).astype(np.int64)
            val = 100.0 * fast_binary_ap(yk, scores_cat[:, k]) if yk.sum() > 0 else 0.0
            out[f"AP_{k}spk"] = val
            aps.append(val)
        out["mAP"] = float(np.mean(aps))
        out["AP_VAD"] = 100.0 * fast_binary_ap(
            (targets_cat >= 1).astype(np.int64), np.sum(scores_cat[:, 1:], axis=-1)
        )
        out["AP_OSD"] = 100.0 * fast_binary_ap(
            (targets_cat >= 2).astype(np.int64), np.sum(scores_cat[:, 2:], axis=-1)
        )
        return out

    ap_mat = np.full((len(aligned_scores), NUM_CLASSES), np.nan, dtype=np.float64)
    vads: list[float] = []
    osds: list[float] = []
    for i, (sc, tg) in enumerate(zip(aligned_scores, aligned_targets)):
        for k in range(NUM_CLASSES):
            yk = (tg == k).astype(np.int64)
            if yk.sum() == 0:
                if not skip_empty_k:
                    ap_mat[i, k] = 0.0
            else:
                ap_mat[i, k] = 100.0 * fast_binary_ap(yk, sc[:, k])
        vads.append(100.0 * fast_binary_ap((tg >= 1).astype(np.int64), np.sum(sc[:, 1:], axis=-1)))
        osds.append(100.0 * fast_binary_ap((tg >= 2).astype(np.int64), np.sum(sc[:, 2:], axis=-1)))

    out_macro = {f"AP_{k}spk": float(np.nanmean(ap_mat[:, k])) for k in range(NUM_CLASSES)}
    out_macro["mAP"] = float(np.mean([out_macro[f"AP_{k}spk"] for k in range(NUM_CLASSES)]))
    out_macro["AP_VAD"] = float(np.mean(vads))
    out_macro["AP_OSD"] = float(np.mean(osds))
    return out_macro


def parse_cornell_xml_targets(meetings: list[str]) -> dict[str, np.ndarray]:
    """Replicates Cornell's ``get_diarization_from_xml.py`` + ``score_ap.py:build_target_vector``.

    Note: ``build_target_vector`` sets length to ``maxlen // 160`` where ``maxlen`` is
    the last ``[-1][-1]`` segment end sample of each meeting, truncating trailing silence.
    """
    out: dict[str, np.ndarray] = {}
    for sess in meetings:
        s_diar: dict[str, list[list[int]]] = {}
        for xml_f in sorted(AMI_SEGMENTS_DIR.glob(f"{sess}.*.segments.xml")):
            spk = xml_f.stem.split(".")[1]
            root = ET.parse(xml_f).getroot()
            segs = [
                [
                    int(float(el.attrib["transcriber_start"]) * FS_HZ),
                    int(float(el.attrib["transcriber_end"]) * FS_HZ),
                ]
                for el in root.iter("segment")
            ]
            if segs:
                s_diar[spk] = segs
        maxlen = max(s_diar[spk][-1][-1] for spk in s_diar)
        dummy = np.zeros(maxlen // HOP_SAMPLES, dtype=np.int64)
        for segs in s_diar.values():
            for st, en in segs:
                s_idx = int(st / HOP_SAMPLES)
                e_idx = int(np.ceil(en / HOP_SAMPLES))
                dummy[s_idx:e_idx] += 1
        out[sess] = np.clip(dummy, 0, 4)
    return out


def parse_cornell_stats_diarization(meetings: list[str]) -> dict[str, Any]:
    """Replicates Cornell's ``egs/AMI/local/get_stats_from_diarization.py``."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for sess in meetings:
        s_diar: dict[str, list[list[int]]] = {}
        for xml_f in sorted(AMI_SEGMENTS_DIR.glob(f"{sess}.*.segments.xml")):
            spk = xml_f.stem.split(".")[1]
            root = ET.parse(xml_f).getroot()
            segs = [
                [
                    int(float(el.attrib["transcriber_start"]) * FS_HZ),
                    int(float(el.attrib["transcriber_end"]) * FS_HZ),
                ]
                for el in root.iter("segment")
            ]
            if segs:
                s_diar[spk] = segs
        maxlen = max(s_diar[spk][-1][-1] for spk in s_diar)
        dummy = np.zeros(int(np.ceil(maxlen / float(HOP_SAMPLES))), dtype=np.int64)
        for segs in s_diar.values():
            for st, en in segs:
                s_idx = int(st / HOP_SAMPLES)
                e_idx = int(en / HOP_SAMPLES)
                dummy[s_idx:e_idx] += 1
        dummy = np.clip(dummy, 0, 4)
        for k in range(NUM_CLASSES):
            counts[k] += int((dummy == k).sum())
    pcts = 100.0 * counts / max(1, int(counts.sum()))
    return {"counts": counts, "pcts": pcts, "total_frames": int(counts.sum())}


def load_model_recordings(spec: ModelSpec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Loads ``(logits_float32, targets_int64)`` per recording from stored `.npz`."""
    npz_path = RUNS_BASE_DIR / spec.rel_dir / "test/predictions/test_frame_outputs.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing predictions archive: {npz_path}")
    archive = np.load(npz_path, allow_pickle=True)
    logits_all = archive["logits"]
    targets_all = archive["targets"]
    rec_ids = archive["recording_ids"]
    starts = archive["start_frames"]
    n_frames = archive["num_frames"]

    rec_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, rid in enumerate(rec_ids):
        s_f = int(starts[idx])
        n_f = int(n_frames[idx])
        rec_map[str(rid)] = (
            logits_all[s_f : s_f + n_f].astype(np.float32),
            targets_all[s_f : s_f + n_f].astype(np.int64),
        )
    return rec_map


def build_session_views(
    rec_map: dict[str, tuple[np.ndarray, np.ndarray]],
    spec: ModelSpec,
) -> dict[str, dict[str, np.ndarray]]:
    """Extracts Array1, Array-avg/8-ch-ensemble logits/probs and targets per session."""
    views: dict[str, dict[str, np.ndarray]] = {}
    for sess in TEST_MEETINGS:
        if spec.is_single_channel:
            l1, t1 = rec_map[f"{sess}_Array1_ch0"]
            p1 = scipy.special.softmax(l1, axis=-1)
            l_chs = [rec_map[f"{sess}_Array1_ch{c}"][0] for c in range(8)]
            p_chs = [scipy.special.softmax(lc, axis=-1) for lc in l_chs]
            l_avg = np.mean(np.stack(l_chs, axis=0), axis=0)
            p_avg = np.mean(np.stack(p_chs, axis=0), axis=0)
        else:
            l1, t1 = rec_map[f"{sess}_Array1"]
            p1 = scipy.special.softmax(l1, axis=-1)
            if f"{sess}_Array2" in rec_map:
                l2, _ = rec_map[f"{sess}_Array2"]
                p2 = scipy.special.softmax(l2, axis=-1)
                ml = min(l1.shape[0], l2.shape[0])
                l_avg = 0.5 * (l1[:ml] + l2[:ml])
                p_avg = 0.5 * (p1[:ml] + p2[:ml])
            else:
                l_avg = l1
                p_avg = p1
        views[sess] = {
            "logits_a1": l1,
            "probs_a1": p1,
            "logits_avg": l_avg,
            "probs_avg": p_avg,
            "targets": t1,
        }
    return views


def compute_table1_verification(
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Reproduces Cornell Table 1 AMI dev/eval stats and compares to our full-WAV targets."""
    rows: list[dict[str, Any]] = []
    val_stats = parse_cornell_stats_diarization(VAL_MEETINGS)
    eval_stats = parse_cornell_stats_diarization(TEST_MEETINGS)

    lit_ref = {
        "dev": [15.87, 67.17, 13.95, 2.59, 0.42],
        "eval": [15.12, 68.39, 12.63, 3.09, 0.76],
    }
    for split, st in [("dev", val_stats), ("eval", eval_stats)]:
        rows.append(
            {
                "source": f"Cornell get_stats_from_diarization.py ({split}, segments.xml)",
                "total_frames": st["total_frames"],
                "K0_pct": round(float(st["pcts"][0]), 2),
                "K1_pct": round(float(st["pcts"][1]), 2),
                "K2_pct": round(float(st["pcts"][2]), 2),
                "K3_pct": round(float(st["pcts"][3]), 2),
                "K4_pct": round(float(st["pcts"][4]), 2),
            }
        )
        rows.append(
            {
                "source": f"Cornell (2022) Table 1 published ({split})",
                "total_frames": np.nan,
                "K0_pct": lit_ref[split][0],
                "K1_pct": lit_ref[split][1],
                "K2_pct": lit_ref[split][2],
                "K3_pct": lit_ref[split][3],
                "K4_pct": lit_ref[split][4],
            }
        )

    # Our AMI8 16-session full-WAV targets vs 24-recording AMI8 pooled targets
    t16 = np.concatenate([model_views["early_fur4"][s]["targets"] for s in TEST_MEETINGS])
    c16 = np.array([(t16 == k).sum() for k in range(NUM_CLASSES)], dtype=np.int64)
    p16 = 100.0 * c16 / len(t16)
    rows.append(
        {
            "source": "Our AMI eval full-WAV 16 sessions (Array1)",
            "total_frames": int(len(t16)),
            "K0_pct": round(float(p16[0]), 2),
            "K1_pct": round(float(p16[1]), 2),
            "K2_pct": round(float(p16[2]), 2),
            "K3_pct": round(float(p16[3]), 2),
            "K4_pct": round(float(p16[4]), 2),
        }
    )
    e4_recs = load_model_recordings(MODEL_SPECS["early_fur4"])
    t24 = np.concatenate([t for _, t in e4_recs.values()])
    c24 = np.array([(t24 == k).sum() for k in range(NUM_CLASSES)], dtype=np.int64)
    p24 = 100.0 * c24 / len(t24)
    rows.append(
        {
            "source": "Our AMI8 eval 24 array recordings (EN/ES weighted 2x)",
            "total_frames": int(len(t24)),
            "K0_pct": round(float(p24[0]), 2),
            "K1_pct": round(float(p24[1]), 2),
            "K2_pct": round(float(p24[2]), 2),
            "K3_pct": round(float(p24[3]), 2),
            "K4_pct": round(float(p24[4]), 2),
        }
    )
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table1_class_distribution_verification.csv", index=False)
    return df


#%% Cell 3: Per-Meeting K=4 Support & Analytical AP_4 Lower-Bound Proof
def compute_per_meeting_k4_and_bounds(
    cornell_targets: dict[str, np.ndarray],
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Computes per-session K=4 frame counts, analytical AP_4 lower bound, and model AP_4."""
    rows: list[dict[str, Any]] = []
    tot_k4 = sum(int((cornell_targets[s] == 4).sum()) for s in TEST_MEETINGS)
    for sess in TEST_MEETINGS:
        t_cornell = cornell_targets[sess].copy()
        t_last4 = t_cornell.copy()
        t_last4[-1] = 4

        n_c = int(len(t_last4))
        k4_real = int((t_cornell == 4).sum())
        k4_with_hack = int((t_last4 == 4).sum())

        # Analytical anti-oracle strict minimum AP when all K_+ positives sit at rank N-K_++1..N:
        # AP_min = (1 / K_+) * sum_{j=1}^{K_+} j / (N - K_+ + j)
        j_idx = np.arange(1, k4_with_hack + 1, dtype=np.float64)
        ap4_min_pct = 100.0 * float(np.mean(j_idx / (n_c - k4_with_hack + j_idx)))
        ap4_rand_pct = 100.0 * k4_with_hack / float(n_c)

        row: dict[str, Any] = {
            "session": sess,
            "room": sess[:2],
            "num_frames_cornell": n_c,
            "num_frames_full_wav": int(len(model_views["early_fur4"][sess]["targets"])),
            "k0_frames": int((t_cornell == 0).sum()),
            "k1_frames": int((t_cornell == 1).sum()),
            "k2_frames": int((t_cornell == 2).sum()),
            "k3_frames": int((t_cornell == 3).sum()),
            "k4_frames_real": k4_real,
            "k4_share_of_eval_pct": 100.0 * k4_real / max(1, tot_k4),
            "k4_pct_in_session": ap4_rand_pct,
            "ap4_strict_lower_bound_pct": ap4_min_pct,
        }
        for mkey in PRIMARY_MODELS:
            v = model_views[mkey][sess]
            ml = min(len(v["probs_a1"]), len(t_last4))
            y4 = (t_last4[:ml] == 4).astype(np.int64)
            y4_clip3_hack = np.zeros(ml, dtype=np.int64)
            y4_clip3_hack[-1] = 1
            row[f"{mkey}_ap4_probs_pct"] = 100.0 * fast_binary_ap(y4, v["probs_a1"][:ml, 4])
            row[f"{mkey}_ap4_logits_pct"] = 100.0 * fast_binary_ap(y4, v["logits_a1"][:ml, 4])
            row[f"{mkey}_ap4_clip3_last4_pct"] = 100.0 * fast_binary_ap(
                y4_clip3_hack, v["logits_a1"][:ml, 4]
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table2_per_meeting_k4_and_ap_bounds.csv", index=False)
    return df


#%% Cell 4: Scoring-Pipeline Waterfall Ablation
def compute_scoring_waterfall(
    model_recs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
    cornell_targets: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Re-scores identical stored predictions across 8 controlled scoring protocols."""
    rows: list[dict[str, Any]] = []
    for mkey in PRIMARY_MODELS:
        spec = MODEL_SPECS[mkey]
        rmap = model_recs[mkey]
        views = model_views[mkey]

        # P1: Our Table V (corpus-pooled across all stored test recordings, softmax)
        p1 = eval_multiclass_ap_arrays(
            [scipy.special.softmax(v[0], axis=-1) for v in rmap.values()],
            [v[1] for v in rmap.values()],
            pooled=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P1_ours_table5", **p1})

        # P2: 16 sessions, Array1 (or Array1_ch0 for LogMel), full-WAV targets, pooled softmax
        p2 = eval_multiclass_ap_arrays(
            [views[s]["probs_a1"] for s in TEST_MEETINGS],
            [views[s]["targets"] for s in TEST_MEETINGS],
            pooled=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P2_16sess_a1_softmax", **p2})

        # P3: 16 sessions, 8-ch Array1 ensemble (LogMel) or Array1+Array2 avg (multi-ch), pooled softmax
        p3 = eval_multiclass_ap_arrays(
            [views[s]["probs_avg"] for s in TEST_MEETINGS],
            [views[s]["targets"] for s in TEST_MEETINGS],
            pooled=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P3_16sess_arr_avg_softmax", **p3})

        # P4: 16 sessions, Cornell maxlen targets, pooled softmax
        src_p = "probs_a1" if spec.is_single_channel else "probs_avg"
        p4 = eval_multiclass_ap_arrays(
            [views[s][src_p] for s in TEST_MEETINGS],
            [cornell_targets[s] for s in TEST_MEETINGS],
            pooled=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P4_16sess_cornell_len_softmax", **p4})

        # P5: Per-session macro-AP (16 sessions), softmax, skip EN2002c for K=4
        p5 = eval_multiclass_ap_arrays(
            [views[s][src_p] for s in TEST_MEETINGS],
            [cornell_targets[s] for s in TEST_MEETINGS],
            pooled=False,
            inject_last_4=False,
            skip_empty_k=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P5_macro_skip_empty_softmax", **p5})

        # P6: Per-session macro-AP (16 sessions), softmax, target_vector[-1]=4
        p6 = eval_multiclass_ap_arrays(
            [views[s][src_p] for s in TEST_MEETINGS],
            [cornell_targets[s] for s in TEST_MEETINGS],
            pooled=False,
            inject_last_4=True,
            skip_empty_k=False,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P6_macro_t_last4_softmax", **p6})

        # P7: Corpus-pooled 16 sessions, RAW LOGITS (no softmax!)
        src_l = "logits_a1" if spec.is_single_channel else "logits_avg"
        p7 = eval_multiclass_ap_arrays(
            [views[s][src_l] for s in TEST_MEETINGS],
            [cornell_targets[s] for s in TEST_MEETINGS],
            pooled=True,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P7_16sess_raw_logits", **p7})

        # P8: Exact Cornell egs/AMI/local/score_ap.py (macro + raw logits + target_vector[-1]=4)
        p8 = eval_multiclass_ap_arrays(
            [views[s][src_l] for s in TEST_MEETINGS],
            [cornell_targets[s] for s in TEST_MEETINGS],
            pooled=False,
            inject_last_4=True,
            skip_empty_k=False,
        )
        rows.append({"model": mkey, "label": spec.short_label, "protocol": "P8_exact_cornell_score_ap", **p8})

        if mkey in CORNELL_2022_LIT:
            lit_row = {
                "model": mkey,
                "label": spec.short_label,
                "protocol": "LIT_cornell_2022_published",
            }
            for col in ["AP_0spk", "AP_1spk", "AP_2spk", "AP_3spk", "AP_4spk", "mAP", "AP_VAD", "AP_OSD"]:
                lit_row[col] = CORNELL_2022_LIT[mkey].get(col, np.nan)
            rows.append(lit_row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table3_scoring_pipeline_ablation.csv", index=False)
    return df


#%% Cell 5: Room-by-Room & Array Comparison
def compute_room_and_array_breakdown(
    model_recs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Computes AP metrics stratified by AMI room site and Array1 vs. Array2."""
    rows: list[dict[str, Any]] = []
    for mkey in PRIMARY_MODELS:
        spec = MODEL_SPECS[mkey]
        views = model_views[mkey]
        rmap = model_recs[mkey]

        for prefix, room_name, _ in ROOM_GROUPS:
            sess_sub = [s for s in TEST_MEETINGS if s.startswith(prefix)]
            res = eval_multiclass_ap_arrays(
                [views[s]["probs_a1"] for s in sess_sub],
                [views[s]["targets"] for s in sess_sub],
                pooled=True,
            )
            t_cat = np.concatenate([views[s]["targets"] for s in sess_sub])
            rows.append(
                {
                    "model": mkey,
                    "label": spec.short_label,
                    "slice": room_name,
                    "k0_pct": 100.0 * float((t_cat == 0).mean()),
                    "k4_pct": 100.0 * float((t_cat == 4).mean()),
                    **res,
                }
            )

        # Edinburgh EN+ES: Array1 vs Array2 vs 2-Array probability average
        edin_sess = [s for s in TEST_MEETINGS if s.startswith(("EN", "ES"))]
        if not spec.is_single_channel:
            for arr_label, get_fn in [
                ("Edinburgh Array1 only", lambda s: scipy.special.softmax(rmap[f"{s}_Array1"][0], axis=-1)),
                ("Edinburgh Array2 only", lambda s: scipy.special.softmax(rmap[f"{s}_Array2"][0], axis=-1)),
                ("Edinburgh 2-Array Prob Avg", lambda s: views[s]["probs_avg"]),
                (
                    "Edinburgh 2-Array Logit Avg (softmaxed)",
                    lambda s: scipy.special.softmax(views[s]["logits_avg"], axis=-1),
                ),
            ]:
                probs_l = [get_fn(s) for s in edin_sess]
                targs_l = [views[s]["targets"] for s in edin_sess]
                res_arr = eval_multiclass_ap_arrays(probs_l, targs_l, pooled=True)
                rows.append({"model": mkey, "label": spec.short_label, "slice": arr_label, **res_arr})

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table4_room_and_array_breakdown.csv", index=False)
    return df


#%% Cell 6: Ground-Truth Label Domain Mismatch (segments.xml vs. Tight words.xml)
def load_or_build_word_and_segment_frame_targets(
    session_lengths: dict[str, int],
    bridge_gaps: tuple[float, ...] = (0.0, 0.05, 0.15, 0.25, 0.50),
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[float, dict[str, np.ndarray]]]]:
    """Parses frame-level ``segments.xml`` and ``words.xml`` targets (with disk cache)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "test_seg_and_word_targets.npz"

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        seg_targets = {s: data[f"seg_{s}"].astype(np.int64) for s in TEST_MEETINGS}
        word_targets: dict[float, dict[str, np.ndarray]] = {}
        ok = True
        for b in bridge_gaps:
            word_targets[b] = {}
            for s in TEST_MEETINGS:
                key = f"w_{b:.2f}_{s}"
                if key not in data:
                    ok = False
                    break
                word_targets[b][s] = data[key].astype(np.int64)
            if not ok:
                break
        if ok:
            log.info("Loaded cached test label targets from %s", cache_path)
            return {"segments": seg_targets}, word_targets

    log.info("Parsing AMI segments.xml and words.xml across %d gap settings...", len(bridge_gaps))
    seg_parser = AMISegmentsXMLParser(AMI_ROOT, FS_HZ)
    seg_targets_out: dict[str, np.ndarray] = {}
    word_targets_out: dict[float, dict[str, np.ndarray]] = {b: {} for b in bridge_gaps}
    to_save: dict[str, np.ndarray] = {}

    for sess in TEST_MEETINGS:
        nf = session_lengths[sess]
        tot_samples = (nf + 2) * HOP_SAMPLES
        idx = (np.arange(nf, dtype=np.int64) + 1) * HOP_SAMPLES - 1

        s_sad = seg_parser.get_sad_samples(sess, tot_samples)
        s_cnt = np.clip(
            sum(v.numpy().astype(np.int8)[idx] for v in s_sad.values()), 0, 4
        ).astype(np.int8)
        seg_targets_out[sess] = s_cnt.astype(np.int64)
        to_save[f"seg_{sess}"] = s_cnt

    for b in bridge_gaps:
        w_parser = AMIWordsXMLParser(
            AMI_ROOT, FS_HZ, include_vocalsounds=False, bridge_gaps_s=float(b)
        )
        for sess in TEST_MEETINGS:
            nf = session_lengths[sess]
            tot_samples = (nf + 2) * HOP_SAMPLES
            idx = (np.arange(nf, dtype=np.int64) + 1) * HOP_SAMPLES - 1
            w_sad = w_parser.get_sad_samples(sess, tot_samples)
            w_cnt = np.clip(
                sum(v.numpy().astype(np.int8)[idx] for v in w_sad.values()), 0, 4
            ).astype(np.int8)
            word_targets_out[b][sess] = w_cnt.astype(np.int64)
            to_save[f"w_{b:.2f}_{sess}"] = w_cnt

    np.savez_compressed(cache_path, **to_save)
    log.info("Cached parsed XML targets to %s", cache_path)
    return {"segments": seg_targets_out}, word_targets_out


def compute_label_mismatch_tables(
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
    seg_targets: dict[str, np.ndarray],
    word_targets: dict[float, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Quantifies frame confusion and AP impact between manual and tight word/FA labels."""
    s_cat = np.concatenate([seg_targets[s] for s in TEST_MEETINGS])
    w0_cat = np.concatenate([word_targets[0.0][s] for s in TEST_MEETINGS])

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for ks in range(NUM_CLASSES):
        for kw in range(NUM_CLASSES):
            cm[ks, kw] = int(((s_cat == ks) & (w0_cat == kw)).sum())

    cm_row_pct = 100.0 * cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
    cm_col_pct = 100.0 * cm / np.maximum(1, cm.sum(axis=0, keepdims=True))

    cm_rows: list[dict[str, Any]] = []
    for norm_name, mat in [
        ("counts", cm),
        ("row_pct_P(word|seg)", cm_row_pct),
        ("col_pct_P(seg|word)", cm_col_pct),
    ]:
        for ks in range(NUM_CLASSES):
            cm_rows.append(
                {
                    "matrix_type": norm_name,
                    "segments_xml_K": ks,
                    **{f"words_tight_K{kw}": float(mat[ks, kw]) for kw in range(NUM_CLASSES)},
                }
            )
    df_cm = pd.DataFrame(cm_rows)
    df_cm.to_csv(TABLES_DIR / "table5_label_confusion_segments_vs_words.csv", index=False)

    # Table 6: Distribution + Oracle FA-proxy on segments.xml + Our models on words.xml
    rows: list[dict[str, Any]] = []

    def _add_dist_row(name: str, arr: np.ndarray, extra: dict[str, float] | None = None) -> None:
        r: dict[str, Any] = {
            "experiment": name,
            "K0_pct": 100.0 * float((arr == 0).mean()),
            "K1_pct": 100.0 * float((arr == 1).mean()),
            "K2_pct": 100.0 * float((arr == 2).mean()),
            "K3_pct": 100.0 * float((arr == 3).mean()),
            "K4_pct": 100.0 * float((arr == 4).mean()),
        }
        if extra:
            r.update(extra)
        rows.append(r)

    _add_dist_row("Target distribution: segments.xml (Manual GT)", s_cat)
    for b in sorted(word_targets.keys()):
        w_b = np.concatenate([word_targets[b][s] for s in TEST_MEETINGS])
        # Oracle tight-word predictor with 150ms boundary softening scored against segments.xml
        w_oh = np.eye(NUM_CLASSES, dtype=np.float64)[w_b]
        w_soft_150 = uniform_filter1d(w_oh, size=15, axis=0)
        ap_res = eval_multiclass_ap_arrays([w_soft_150], [s_cat], pooled=True)
        _add_dist_row(
            f"Oracle words.xml (bridge={b:.2f}s, 150ms soft) -> segments.xml",
            w_b,
            ap_res,
        )

    # Discrete phonetic-pause FA proxy: starting from tight words.xml (b=0), randomly mask
    # contiguous 80 ms phonetic micro-pauses (~22% of word-interior speech time) to silence,
    # mimicking Kaldi tri3 forced alignment with merge_ph=0, collar_ph=0 (where stop closures,
    # breaths, and short inter-phone pauses become confident K=0 silence per speaker).
    rng = np.random.default_rng(777)
    block_len = 8  # 80 ms blocks at 10 ms hop
    n_blocks = int(np.ceil(len(w0_cat) / block_len))
    fa_disc = np.zeros_like(w0_cat)
    for spk_slot in range(4):
        active_slot = (w0_cat > spk_slot)
        keep_blk = rng.random(n_blocks) < 0.78
        keep_frm = np.repeat(keep_blk, block_len)[: len(w0_cat)]
        fa_disc += (active_slot & keep_frm).astype(np.int64)
    fa_disc_oh = np.eye(NUM_CLASSES, dtype=np.float64)[fa_disc]
    fa_sim_probs = uniform_filter1d(fa_disc_oh, size=15, axis=0)
    ap_fa_sim = eval_multiclass_ap_arrays([fa_sim_probs], [s_cat], pooled=True)
    _add_dist_row(
        "Simulated discrete phoneme-FA proxy (80ms pauses on words b=0, 150ms) -> segments.xml",
        fa_disc,
        ap_fa_sim,
    )

    # Reverse test: our segments.xml-trained models evaluated on matched segments vs tight words
    for mkey in PRIMARY_MODELS:
        spec = MODEL_SPECS[mkey]
        probs_a1 = [model_views[mkey][s]["probs_a1"] for s in TEST_MEETINGS]
        res_seg = eval_multiclass_ap_arrays(
            probs_a1, [seg_targets[s] for s in TEST_MEETINGS], pooled=True
        )
        res_w0 = eval_multiclass_ap_arrays(
            probs_a1, [word_targets[0.0][s] for s in TEST_MEETINGS], pooled=True
        )
        rows.append({"experiment": f"{spec.short_label} -> matched segments.xml", **res_seg})
        rows.append({"experiment": f"{spec.short_label} -> tight words.xml (b=0)", **res_w0})

    df_impact = pd.DataFrame(rows)
    df_impact.to_csv(TABLES_DIR / "table6_label_mismatch_ap_impact.csv", index=False)
    return df_cm, df_impact, cm_row_pct


#%% Cell 7: Class-Weighted Cross-Entropy Prior Tilt Sensitivity
def compute_loss_weight_sensitivity(
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
    cornell_targets: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Evaluates prior shift z + alpha * log(w_cornell) across AP and hard balanced acc."""
    rows: list[dict[str, Any]] = []
    log_w = np.log(CORNELL_CLASS_WEIGHTS)
    for mkey in PRIMARY_MODELS:
        spec = MODEL_SPECS[mkey]
        views = model_views[mkey]
        targs = [views[s]["targets"] for s in TEST_MEETINGS]
        t_cat = np.concatenate(targs)

        for alpha in [0.0, 0.25, 0.5, 1.0]:
            shift = alpha * log_w
            shifted_logits = [views[s]["logits_a1"] + shift for s in TEST_MEETINGS]
            shifted_probs = [scipy.special.softmax(z, axis=-1) for z in shifted_logits]

            ap_soft_pool = eval_multiclass_ap_arrays(shifted_probs, targs, pooled=True)
            ap_raw_macro = eval_multiclass_ap_arrays(
                shifted_logits,
                [cornell_targets[s] for s in TEST_MEETINGS],
                pooled=False,
                inject_last_4=True,
            )

            preds_cat = np.argmax(np.concatenate(shifted_probs, axis=0), axis=-1)
            acc = 100.0 * float((preds_cat == t_cat).mean())
            recalls = [
                100.0 * float(((preds_cat == k) & (t_cat == k)).sum()) / max(1, int((t_cat == k).sum()))
                for k in range(NUM_CLASSES)
            ]
            bal_acc = float(np.mean(recalls))
            rows.append(
                {
                    "model": mkey,
                    "label": spec.short_label,
                    "alpha_weight_shift": alpha,
                    "soft_pool_mAP": ap_soft_pool["mAP"],
                    "soft_pool_AP_0spk": ap_soft_pool["AP_0spk"],
                    "soft_pool_AP_3spk": ap_soft_pool["AP_3spk"],
                    "soft_pool_AP_4spk": ap_soft_pool["AP_4spk"],
                    "soft_pool_AP_OSD": ap_soft_pool["AP_OSD"],
                    "score_ap_raw_mAP": ap_raw_macro["mAP"],
                    "score_ap_raw_OSD": ap_raw_macro["AP_OSD"],
                    "hard_acc_pct": acc,
                    "hard_bal_acc_pct": bal_acc,
                    "rec_0_pct": recalls[0],
                    "rec_1_pct": recalls[1],
                    "rec_2_pct": recalls[2],
                    "rec_3_pct": recalls[3],
                    "rec_4_pct": recalls[4],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "table7_loss_weight_sensitivity.csv", index=False)
    return df


#%% Cell 8: Publication-Quality Diagnostic Figures
def plot_fig1_scoring_waterfall(df_waterfall: pd.DataFrame) -> None:
    """Renders scoring-pipeline waterfall and factor-delta attribution."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Grouped progression across key metrics for Early (P=4) and LogMel vs Cornell
    ax = axes[0]
    metrics = ["AP_0spk", "AP_2spk", "AP_3spk", "AP_4spk", "mAP", "AP_OSD"]
    m_labels = [r"$\mathrm{AP}_0$", r"$\mathrm{AP}_2$", r"$\mathrm{AP}_3$", r"$\mathrm{AP}_4$", r"$\mathrm{mAP}$", r"$\mathrm{AP}_{\mathrm{OSD}}$"]
    x = np.arange(len(metrics))
    w = 0.19

    def _get(model: str, proto: str) -> np.ndarray:
        sub = df_waterfall[(df_waterfall["model"] == model) & (df_waterfall["protocol"] == proto)].iloc[0]
        return np.array([sub[m] for m in metrics], dtype=np.float64)

    y_ours_e4 = _get("early_fur4", "P1_ours_table5")
    y_mac_e4 = _get("early_fur4", "P6_macro_t_last4_softmax")
    y_raw_e4 = _get("early_fur4", "P8_exact_cornell_score_ap")
    y_lit_film = _get("film_fur4", "LIT_cornell_2022_published")  # Only Cornell model with full AP_0..4

    ax.bar(x - 1.5 * w, y_ours_e4, w, color="#2B83BA", label=r"Our Early ($P\!=\!4$), Table V (Pooled Softmax)")
    ax.bar(x - 0.5 * w, y_mac_e4, w, color="#74ADD1", label=r"Same Model + Macro 16-Sess ($t_{-1}\!=\!4$)")
    ax.bar(x + 0.5 * w, y_raw_e4, w, color="#FDAE61", label="Same Model + Exact score_ap.py (Raw Logits)")
    ax.bar(x + 1.5 * w, y_lit_film, w, color="#B2182B", label=r"Cornell (2022) Late FiLM ($P\!=\!2/4$, FA Train)")

    for idx_m, val in enumerate(y_raw_e4):
        ax.text(x[idx_m] + 0.5 * w, val + 1.2, f"{val:.0f}", ha="center", va="bottom", fontsize=5.8, color="#8C4B00")
    for idx_m, val in enumerate(y_ours_e4):
        ax.text(x[idx_m] - 1.5 * w, val + 1.2, f"{val:.0f}", ha="center", va="bottom", fontsize=5.8, color="#154B6B")

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("Average Precision [%]")
    ax.set_ylim(0.0, 115.0)
    ax.grid(axis="y")
    ax.set_title("(a) Re-Scoring Identical Predictions Under Cornell Pipeline")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.0)

    # Panel (b): Isolated step-by-step Delta AP relative to Table V (Early P=4 & LogMel)
    ax2 = axes[1]
    sel_metrics = ["AP_0spk", "AP_2spk", "AP_3spk", "AP_4spk", "mAP", "AP_OSD"]
    sel_lbls = [r"$\mathrm{AP}_0$", r"$\mathrm{AP}_2$", r"$\mathrm{AP}_3$", r"$\mathrm{AP}_4$", r"$\mathrm{mAP}$", r"$\mathrm{AP}_{\mathrm{OSD}}$"]
    y_e4_p1 = _get("early_fur4", "P1_ours_table5")
    y_e4_p3 = _get("early_fur4", "P3_16sess_arr_avg_softmax")
    y_e4_p6 = _get("early_fur4", "P6_macro_t_last4_softmax")
    y_e4_p8 = _get("early_fur4", "P8_exact_cornell_score_ap")

    d_16sess = y_e4_p3 - y_e4_p1
    d_macro = y_e4_p6 - y_e4_p3
    d_rawlog = y_e4_p8 - y_e4_p6

    y_pos = np.arange(len(sel_metrics))
    h = 0.25
    ax2.axvline(0.0, color="#333333", linewidth=0.75)
    ax2.barh(y_pos + h, d_16sess, h, color="#4DAF4A", label="16-Sess Eq. Weight + 2-Arr Avg")
    ax2.barh(y_pos, d_macro, h, color="#377EB8", label=r"Per-Session Macro ($t_{-1}\!=\!4$)")
    ax2.barh(y_pos - h, d_rawlog, h, color="#E41A1C", label="Raw Logits (Omitted Softmax)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sel_lbls)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"$\Delta \mathrm{AP}$ on Early ($P\!=\!4$) [pp]")
    ax2.set_xlim(-31.0, 9.0)
    ax2.grid(axis="x")
    ax2.set_title("(b) Isolated Scoring-Script Shifts")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.1)

    fig.tight_layout()
    save_figure(fig, "fig1_scoring_waterfall_ablation")
    plt.close(fig)


def plot_fig2_per_meeting_k4_and_bounds(df_k4: pd.DataFrame) -> None:
    """Renders per-session K=4 prevalence and strict AP_4 mathematical lower bounds."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel (a): K=4 share across the 16 AMI test sessions
    ax = axes[0]
    sess = df_k4["session"].tolist()
    k4_counts = df_k4["k4_frames_real"].to_numpy()
    k4_pct_sess = df_k4["k4_pct_in_session"].to_numpy()
    room_colors = {"EN": "#1B9E77", "ES": "#7570B3", "IS": "#D95F02", "TS": "#E7298A"}
    colors = [room_colors[s[:2]] for s in sess]
    y = np.arange(len(sess))

    ax.barh(y, k4_pct_sess, color=colors, edgecolor="black", linewidth=0.35, alpha=0.88)
    for i, (cnt, pct) in enumerate(zip(k4_counts, k4_pct_sess)):
        ax.text(pct + 0.08, i, f"{cnt}", va="center", ha="left", fontsize=5.8)

    ax.set_yticks(y)
    ax.set_yticklabels(sess, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"$K\!=\!4$ Frame Share per Session [%] (Label = Frames)")
    ax.set_xlim(0.0, 4.95)
    ax.grid(axis="x")
    ax.set_title(r"(a) Extreme $K\!=\!4$ Skew Across 16 AMI Eval Sessions")
    en_k4_share = float(
        df_k4.loc[df_k4["room"] == "EN", "k4_share_of_eval_pct"].sum()
    )
    legend_handles = [
        Patch(
            facecolor=room_colors["EN"],
            label=f"EN2002 ({en_k4_share:.1f}% of all K=4)",
        ),
        Patch(facecolor=room_colors["ES"], label="ES2004 (Edin.)"),
        Patch(facecolor=room_colors["IS"], label="IS1009 (Idiap)"),
        Patch(facecolor=room_colors["TS"], label="TS3003 (TNO)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (b): Per-session AP_4 (Early P=4 & LogMel) vs random baseline, strict lower bound, and Cornell 0.03%
    ax2 = axes[1]
    x = np.arange(len(sess))
    ax2.semilogy(
        x,
        np.maximum(df_k4["early_fur4_ap4_probs_pct"], 1e-4),
        "-s",
        color="#2B83BA",
        markersize=3.8,
        linewidth=1.1,
        label=r"Our Early ($P\!=\!4$) $\mathrm{AP}_4$ (Softmax)",
    )
    ax2.semilogy(
        x,
        np.maximum(df_k4["logmel_ap4_probs_pct"], 1e-4),
        "-o",
        color="#4D4D4D",
        markersize=3.5,
        linewidth=1.0,
        label=r"Our LogMel $\mathrm{AP}_4$ (Softmax)",
    )
    ax2.semilogy(
        x,
        df_k4["k4_pct_in_session"],
        "--",
        color="#238B45",
        linewidth=1.0,
        label=r"Random Baseline $\pi_4 = K_+/N$ (Macro 0.75%)",
    )
    ax2.semilogy(
        x,
        df_k4["ap4_strict_lower_bound_pct"],
        ":",
        color="#984EA3",
        linewidth=1.2,
        label=r"Analytical Lower Bound $\mathrm{AP}_{4,\min}$ (Macro 0.38%)",
    )
    ax2.axhline(
        0.03,
        color="#D73027",
        linestyle="-.",
        linewidth=1.15,
        label=r"Cornell (2022) Tab. 6/12 Reported (0.03%)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(sess, rotation=55, ha="right", fontsize=6.3)
    ax2.set_ylabel(r"Session $\mathrm{AP}_4$ [%] (Log Scale)")
    ax2.set_ylim(2e-4, 120.0)
    ax2.grid(True, which="major")
    ax2.set_title(r"(b) $\mathrm{AP}_4$ Lower Bound (0.38%) vs. Reported 0.03%")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.8)

    fig.tight_layout()
    save_figure(fig, "fig2_per_meeting_k4_and_bounds")
    plt.close(fig)


def plot_fig3_label_mismatch(
    cm_row_pct: np.ndarray,
    df_impact: pd.DataFrame,
    model_views: dict[str, dict[str, dict[str, np.ndarray]]],
    seg_targets: dict[str, np.ndarray],
    word_targets: dict[float, dict[str, np.ndarray]],
) -> None:
    """Renders annotation confusion heatmap, AP mismatch impact, and timeline excerpt."""
    apply_publication_style()
    fig = plt.figure(figsize=(7.8, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], hspace=0.40, wspace=0.34)

    # Panel (a): Row-normalized confusion matrix P(words.xml tight | segments.xml)
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm_row_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            val = cm_row_pct[r, c]
            txt_col = "white" if val > 52.0 else "black"
            ax1.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=6.6)
    ax1.set_xticks(range(NUM_CLASSES))
    ax1.set_xticklabels([f"K={k}" for k in range(NUM_CLASSES)])
    ax1.set_yticks(range(NUM_CLASSES))
    ax1.set_yticklabels([f"K={k}" for k in range(NUM_CLASSES)])
    ax1.set_xlabel("Tight Word-Level (words.xml, b=0)")
    ax1.set_ylabel("Manual (segments.xml)", fontsize=7.8)
    ax1.set_title(r"(a) Annotation Drift: $P(K_{\mathrm{word}} \mid K_{\mathrm{seg}})$ [%]")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Panel (b): AP_0..4 across Matched, FA-Proxy -> Segments, and Reversed -> Words
    ax2 = fig.add_subplot(gs[0, 1])
    k_cols = ["AP_0spk", "AP_1spk", "AP_2spk", "AP_3spk", "AP_4spk"]
    x = np.arange(NUM_CLASSES)
    w = 0.21

    def _row(prefix: str) -> np.ndarray:
        sub = df_impact[df_impact["experiment"] == prefix].iloc[0]
        return np.array([sub[c] for c in k_cols], dtype=np.float64)

    y_e4_seg = _row("Early (P=4) -> matched segments.xml")
    y_e4_w0 = _row("Early (P=4) -> tight words.xml (b=0)")
    y_fa_sim = _row("Simulated discrete phoneme-FA proxy (80ms pauses on words b=0, 150ms) -> segments.xml")
    y_lit = np.array([50.9, 87.2, 41.8, 11.2, 0.03])

    ax2.bar(x - 1.5 * w, y_e4_seg, w, color="#2B83BA", label=r"Our Early ($P\!=\!4$) $\rightarrow$ segments.xml")
    ax2.bar(x - 0.5 * w, y_e4_w0, w, color="#74ADD1", label=r"Our Early ($P\!=\!4$) $\rightarrow$ tight words.xml")
    ax2.bar(x + 0.5 * w, y_fa_sim, w, color="#FDAE61", label=r"Sim. Phoneme FA Oracle $\rightarrow$ segments.xml")
    ax2.bar(x + 1.5 * w, y_lit, w, color="#B2182B", label=r"Cornell (2022) 1-ch (FA $\rightarrow$ segments)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$\mathrm{AP}_0$", r"$\mathrm{AP}_1$", r"$\mathrm{AP}_2$", r"$\mathrm{AP}_3$", r"$\mathrm{AP}_4$"])
    ax2.set_ylabel("Average Precision [%]")
    ax2.set_ylim(0.0, 126.0)
    ax2.grid(axis="y")
    ax2.set_title("(b) Train/Test Label Mismatch Impact")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.8)

    # Panel (c): 20s timeline excerpt showing segments.xml vs words.xml intra-turn gaps and P(K=0)
    ax3 = fig.add_subplot(gs[1, :])
    sess = "EN2002a"
    t0_s, t1_s = 511.0, 531.0
    f0, f1 = int(t0_s / FRAME_SHIFT_S), int(t1_s / FRAME_SHIFT_S)
    t_axis = np.arange(f0, f1) * FRAME_SHIFT_S

    seg_slice = seg_targets[sess][f0:f1]
    wrd_slice = word_targets[0.0][sess][f0:f1]
    probs_slice = model_views["early_fur4"][sess]["probs_a1"][f0:f1]
    pred_k = np.argmax(probs_slice, axis=-1)

    ax3.fill_between(
        t_axis, 0, seg_slice, step="post", color="#D9E8F5", alpha=0.85, label=r"Manual segments.xml $K_t$"
    )
    ax3.step(t_axis, seg_slice, where="post", color="#1F78B4", linewidth=1.2)
    ax3.step(
        t_axis, wrd_slice, where="post", color="#33A02C", linewidth=1.1, linestyle="--",
        label=r"Tight Word-Level words.xml $K_t$ (FA Concept)"
    )
    ax3.step(
        t_axis, pred_k, where="post", color="#E31A1C", linewidth=0.9, alpha=0.85,
        label=r"Our Early ($P\!=\!4$) $\mathrm{argmax}_k\,\widehat{p}_{k,t}$"
    )
    ax3.set_xlim(t0_s, t1_s)
    ax3.set_ylim(-0.15, 4.45)
    ax3.set_yticks([0, 1, 2, 3, 4])
    ax3.set_xlabel("Time in AMI Session EN2002a [s]")
    ax3.set_ylabel("Active Speakers")
    ax3.grid(True, axis="both")
    ax3.set_title(
        "(c) Fine-Scale Annotation Contrast: Intra-Turn Pauses & Multi-Speaker Drops (words.xml vs. segments.xml)"
    )
    ax3.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=6.5)

    save_figure(fig, "fig3_label_domain_mismatch")
    plt.close(fig)


def plot_fig4_room_and_factor_synthesis(
    df_room: pd.DataFrame,
    df_waterfall: pd.DataFrame,
    df_impact: pd.DataFrame,
) -> None:
    """Renders AMI site heterogeneity (EN/ES/IS/TS) and total gap attribution."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): mAP & AP_OSD across the 4 AMI rooms (shows EN vs ES/IS/TS gap & TNO drop)
    ax1 = axes[0]
    room_prefixes = ["EN2002 (Edin. 8+8)", "ES2004 (Edin. 8+8)", "IS1009 (Idiap 8+4)", "TS3003 (TNO 8+10)"]
    room_short = ["EN2002\n(4-spk rich)", "ES2004\n(Low K=4)", "IS1009\n(Idiap)", "TS3003\n(TNO)"]
    x = np.arange(len(room_prefixes))
    w = 0.24

    for idx_m, mkey in enumerate(PRIMARY_MODELS):
        spec = MODEL_SPECS[mkey]
        vals = [
            float(
                df_room[(df_room["model"] == mkey) & (df_room["slice"] == r)]["mAP"].iloc[0]
            )
            for r in room_prefixes
        ]
        ax1.bar(x + (idx_m - 1) * w, vals, w, color=spec.color, label=spec.short_label)

    ax1.axhline(39.8, color="#B2182B", linestyle="--", linewidth=1.0, label="Cornell (2022) FiLM mAP (39.8%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(room_short, fontsize=7.0)
    ax1.set_ylabel("Pooled mAP [%] (Array1)")
    ax1.set_ylim(30.0, 82.0)
    ax1.grid(axis="y")
    ax1.set_title("(a) Room-by-Room mAP on AMI8 Test Set")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.1)

    # Panel (b): Grouped comparison across Table V (Pooled), Same LogMel under score_ap.py,
    # Same LogMel Macro-Softmax, and Cornell (2022) 1-ch published baseline
    ax2 = axes[1]
    metrics = ["AP_0spk", "AP_2spk", "AP_3spk", "AP_4spk", "mAP", "AP_OSD"]
    m_lbls = [r"$\mathrm{AP}_0$", r"$\mathrm{AP}_2$", r"$\mathrm{AP}_3$", r"$\mathrm{AP}_4$", r"$\mathrm{mAP}$", r"$\mathrm{AP}_{\mathrm{OSD}}$"]

    def _get_lm(proto: str) -> np.ndarray:
        sub = df_waterfall[(df_waterfall["model"] == "logmel") & (df_waterfall["protocol"] == proto)].iloc[0]
        return np.array([sub[m] for m in metrics], dtype=np.float64)

    y_ours = _get_lm("P1_ours_table5")
    y_mac_soft = _get_lm("P6_macro_t_last4_softmax")
    y_score_ap = _get_lm("P8_exact_cornell_score_ap")
    y_lit = _get_lm("LIT_cornell_2022_published")

    x2 = np.arange(len(metrics))
    w2 = 0.20
    ax2.bar(x2 - 1.5 * w2, y_ours, w2, color="#4D4D4D", label="Our LogMel (Table V, Pooled Softmax)")
    ax2.bar(x2 - 0.5 * w2, y_mac_soft, w2, color="#80B1D3", label="Same LogMel (Macro Softmax, t[-1]=4)")
    ax2.bar(x2 + 0.5 * w2, y_score_ap, w2, color="#FDB462", label="Same LogMel (Exact score_ap.py, Raw Logits)")
    ax2.bar(x2 + 1.5 * w2, y_lit, w2, color="#B2182B", label="Cornell (2022) 1-ch (FA + Weights + score_ap)")

    for i in range(len(metrics)):
        ax2.text(x2[i] - 1.5 * w2, y_ours[i] + 1.2, f"{y_ours[i]:.0f}", ha="center", va="bottom", fontsize=5.4, color="#222222")
        ax2.text(x2[i] + 1.5 * w2, y_lit[i] + 1.2, f"{y_lit[i]:.0f}" if y_lit[i] >= 1 else "0.03", ha="center", va="bottom", fontsize=5.2, color="#8A0F1D")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls)
    ax2.set_ylabel("AP / mAP [%] (LogMel)")
    ax2.set_ylim(0.0, 114.0)
    ax2.grid(axis="y")
    ax2.set_title("(b) LogMel Gap: Scoring vs. Label/Loss Factors")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.7)

    fig.tight_layout()
    save_figure(fig, "fig4_room_and_factor_synthesis")
    plt.close(fig)


#%% Cell 9: End-to-End Execution Pipeline
def run_all_analyses(verbose: bool = False, recompute: bool = False) -> None:
    """Runs all verification checks, exports 7 CSV tables, and renders 4 figures."""
    setup_logging(verbose=verbose)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    verify_fast_binary_ap()

    t_paths = {
        "t1": TABLES_DIR / "table1_class_distribution_verification.csv",
        "t2": TABLES_DIR / "table2_per_meeting_k4_and_ap_bounds.csv",
        "t3": TABLES_DIR / "table3_scoring_pipeline_ablation.csv",
        "t4": TABLES_DIR / "table4_room_and_array_breakdown.csv",
        "t5": TABLES_DIR / "table5_label_confusion_segments_vs_words.csv",
        "t6": TABLES_DIR / "table6_label_mismatch_ap_impact.csv",
        "t7": TABLES_DIR / "table7_loss_weight_sensitivity.csv",
    }
    all_tables_exist = all(p.exists() for p in t_paths.values())

    if all_tables_exist and not recompute:
        log.info("Reusing cached CSV tables in %s (pass --recompute to regenerate).", TABLES_DIR)
        df_t2 = pd.read_csv(t_paths["t2"])
        df_t3 = pd.read_csv(t_paths["t3"])
        df_t4 = pd.read_csv(t_paths["t4"])
        e4_recs = load_model_recordings(MODEL_SPECS["early_fur4"])
        e4_views = build_session_views(e4_recs, MODEL_SPECS["early_fur4"])
        model_views: dict[str, dict[str, dict[str, np.ndarray]]] = {"early_fur4": e4_views}
        session_lengths = {s: int(len(e4_views[s]["targets"])) for s in TEST_MEETINGS}
        seg_dict, word_dict = load_or_build_word_and_segment_frame_targets(session_lengths)
        # Recompute lightweight table6/table5 cleanly if updated (~4s with cached XMLs)
        l1_recs = load_model_recordings(MODEL_SPECS["logmel"])
        f4_recs = load_model_recordings(MODEL_SPECS["film_fur4"])
        model_views["logmel"] = build_session_views(l1_recs, MODEL_SPECS["logmel"])
        model_views["film_fur4"] = build_session_views(f4_recs, MODEL_SPECS["film_fur4"])
        _, df_t6, cm_row_pct = compute_label_mismatch_tables(
            model_views, seg_dict["segments"], word_dict
        )
        log.info("Table 6 (Label Mismatch):\n%s", df_t6.round(2).to_string(index=False))
    else:
        log.info("Loading stored test_frame_outputs.npz for %s...", PRIMARY_MODELS)
        model_recs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        model_views = {}
        for mkey in PRIMARY_MODELS:
            spec = MODEL_SPECS[mkey]
            recs = load_model_recordings(spec)
            model_recs[mkey] = recs
            model_views[mkey] = build_session_views(recs, spec)

        cornell_targets = parse_cornell_xml_targets(TEST_MEETINGS)
        session_lengths = {s: int(len(model_views["early_fur4"][s]["targets"])) for s in TEST_MEETINGS}

        df_t1 = compute_table1_verification(model_views)
        log.info("Table 1 (Class Distribution Verification):\n%s", df_t1.to_string(index=False))

        df_t2 = compute_per_meeting_k4_and_bounds(cornell_targets, model_views)
        log.info(
            "Table 2 summary: Macro AP_4 lower bound=%.4f%%, Random=%.4f%%, Early P=4 clip(0,3)+t[-1]=4=%.4f%%",
            df_t2["ap4_strict_lower_bound_pct"].mean(),
            df_t2["k4_pct_in_session"].mean(),
            df_t2["early_fur4_ap4_clip3_last4_pct"].mean(),
        )

        df_t3 = compute_scoring_waterfall(model_recs, model_views, cornell_targets)
        log.info("Table 3 (Scoring Waterfall):\n%s", df_t3.round(2).to_string(index=False))

        df_t4 = compute_room_and_array_breakdown(model_recs, model_views)
        log.info("Table 4 saved (%d rows).", len(df_t4))

        seg_dict, word_dict = load_or_build_word_and_segment_frame_targets(session_lengths)
        _, df_t6, cm_row_pct = compute_label_mismatch_tables(
            model_views, seg_dict["segments"], word_dict
        )
        log.info("Table 6 (Label Mismatch):\n%s", df_t6.round(2).to_string(index=False))

        df_t7 = compute_loss_weight_sensitivity(model_views, cornell_targets)
        log.info("Table 7 saved (%d rows).", len(df_t7))

    plot_fig1_scoring_waterfall(df_t3)
    plot_fig2_per_meeting_k4_and_bounds(df_t2)
    plot_fig3_label_mismatch(cm_row_pct, df_t6, model_views, seg_dict["segments"], word_dict)
    plot_fig4_room_and_factor_synthesis(df_t4, df_t3, df_t6)

    log.info("Forensic investigation complete. CSVs in %s; Figures in %s.", TABLES_DIR, FIGURES_DIR)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forensic comparison of Cornell et al. (2022) vs. MuSE-Toolbox baselines."
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute all 7 CSV tables from raw test_frame_outputs.npz archives.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_all_analyses(verbose=bool(args.verbose), recompute=bool(args.recompute))
