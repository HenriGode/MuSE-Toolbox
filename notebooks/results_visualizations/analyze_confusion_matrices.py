#%% [markdown]
# # Confusion Matrix Analysis & Comparison
# Notebook-style script (`#%%` cells) to visualize row/column-normalized confusion
# matrices and compare classification + ordinal counting metrics across models.

#%% Cell 1: Imports & Confusion Matrix Definitions
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

CLASS_LABELS = ["0", "1", "2", "3", "4"]

# Rows = True class (0..4), Columns = Predicted class (0..4)
# Rename the dictionary keys to match your actual experiment names.
CONFUSION_MATRICES: dict[str, np.ndarray] = {
    "Model 1 (9481)": np.array(
        [
            [5244904,   842598,   22490,     816,      0],
            [1326778, 24091576,  937979,   27945,    258],  # Row sum = 26,384,536 (8x)
            [ 114382,  2670540, 2486880,  206573,   7985],
            [  22735,   203630,  755494,  367950,  51623],
            [  10229,    10406,   88516,  181730,  75903],
        ],
        dtype=np.int64,
    ),
    "Model 2 (4616)": np.array(
        [
            [ 653924,   106498,    3218,     211,      0],
            [ 227576,  2934368,  130668,    5362,     93],
            [  19382,   293260,  332890,   38073,   2190],
            [   2715,    24330,   70808,   64260,  13066],
            [    393,     1300,    6307,   16481,  21367],
        ],
        dtype=np.int64,
    ),
    "Model 3 (3119)": np.array(
        [
            [ 637379,   119756,    6512,     200,      4],
            [ 193743,  2889358,  207024,    7683,    259],
            [  13835,   266859,  362061,   41162,   1878],
            [   1484,    14962,   78653,   70186,   9894],
            [    213,      609,    5201,   21512,  18313],
        ],
        dtype=np.int64,
    ),
}

for name, cm in CONFUSION_MATRICES.items():
    print(f"{name:18s} | Total samples: {cm.sum():>11,d} | Row sums: {cm.sum(axis=1).tolist()}")


#%% Cell 2: Metric Computation Utilities
def _safe_div(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray | float:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den != 0)


def _binary_metrics_from_cm(cm: np.ndarray, threshold: int) -> tuple[float, float]:
    """Compute binary accuracy and F1 for (class >= threshold) vs (class < threshold)."""
    tn = cm[:threshold, :threshold].sum()
    fp = cm[:threshold, threshold:].sum()
    fn = cm[threshold:, :threshold].sum()
    tp = cm[threshold:, threshold:].sum()
    total = tn + fp + fn + tp
    acc = (tp + tn) / total if total > 0 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return float(acc), float(f1)


def compute_cm_metrics(cm: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Derive global and per-class classification + ordinal metrics from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    n_classes = cm.shape[0]
    total = cm.sum()

    tp = np.diag(cm)
    true_support = cm.sum(axis=1)  # row sums
    pred_support = cm.sum(axis=0)  # col sums
    fn = true_support - tp
    fp = pred_support - tp
    tn = total - (tp + fp + fn)

    # Per-class classification metrics
    recall = _safe_div(tp, true_support)       # Accuracy per True class (TPR)
    precision = _safe_div(tp, pred_support)    # Accuracy per Estimated class (PPV)
    specificity = _safe_div(tn, tn + fp)       # True Negative Rate (TNR)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)

    # Global classification metrics
    accuracy = tp.sum() / total
    balanced_accuracy = recall.mean()
    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()

    weights = true_support / total
    weighted_precision = float(np.sum(weights * precision))
    weighted_recall = float(np.sum(weights * recall))
    weighted_f1 = float(np.sum(weights * f1))

    # Cohen's Kappa (unweighted, linear-weighted, quadratic-weighted)
    expected = np.outer(true_support, pred_support) / total
    pe = np.diag(expected).sum() / total
    cohen_kappa = (accuracy - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    idx = np.arange(n_classes, dtype=np.float64)
    diff = idx[None, :] - idx[:, None]  # (pred - true)
    abs_diff = np.abs(diff)
    sq_diff = diff ** 2

    w_lin = abs_diff / (n_classes - 1)
    w_quad = sq_diff / ((n_classes - 1) ** 2)
    kappa_lin = 1.0 - (np.sum(w_lin * cm) / np.sum(w_lin * expected))
    kappa_quad = 1.0 - (np.sum(w_quad * cm) / np.sum(w_quad * expected))

    # Multi-class Matthews Correlation Coefficient (Gorodkin R_K)
    c_correct = tp.sum()
    t_dot_p = np.dot(true_support, pred_support)
    mcc_num = c_correct * total - t_dot_p
    mcc_den = np.sqrt((total**2 - np.dot(pred_support, pred_support)) * (total**2 - np.dot(true_support, true_support)))
    mcc = mcc_num / mcc_den if mcc_den > 0 else 0.0

    # Ordinal / Counting error metrics
    mae = float(np.sum(abs_diff * cm) / total)
    mse = float(np.sum(sq_diff * cm) / total)
    rmse = float(np.sqrt(mse))
    bias = float(np.sum(diff * cm) / total)  # E[pred - true]
    within_1_acc = float(np.sum(cm[abs_diff <= 1]) / total)
    underest_rate = float(np.sum(cm[diff < 0]) / total)
    overest_rate = float(np.sum(cm[diff > 0]) / total)

    # Per-true-class ordinal MAE & Bias
    per_class_mae = _safe_div(np.sum(abs_diff * cm, axis=1), true_support)
    per_class_bias = _safe_div(np.sum(diff * cm, axis=1), true_support)

    # Derived binary task metrics (VAD: >=1, Overlap: >=2)
    vad_acc, vad_f1 = _binary_metrics_from_cm(cm, threshold=1)
    ovl_acc, ovl_f1 = _binary_metrics_from_cm(cm, threshold=2)

    global_metrics = {
        "Total Samples": float(total),
        "Accuracy (%)": 100.0 * float(accuracy),
        "Balanced Acc / Macro Recall (%)": 100.0 * float(balanced_accuracy),
        "Macro Precision (%)": 100.0 * float(macro_precision),
        "Macro F1 (%)": 100.0 * float(macro_f1),
        "Weighted Precision (%)": 100.0 * weighted_precision,
        "Weighted Recall (%)": 100.0 * weighted_recall,
        "Weighted F1 (%)": 100.0 * weighted_f1,
        "Cohen's Kappa": float(cohen_kappa),
        "Kappa (Linear Weighted)": float(kappa_lin),
        "Kappa (Quadratic Weighted)": float(kappa_quad),
        "Multi-class MCC": float(mcc),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Mean Bias (Pred - True)": bias,
        "Within +-1 Accuracy (%)": 100.0 * within_1_acc,
        "Underestimation Rate (%)": 100.0 * underest_rate,
        "Overestimation Rate (%)": 100.0 * overest_rate,
        "VAD (>=1) Accuracy (%)": 100.0 * vad_acc,
        "VAD (>=1) F1 (%)": 100.0 * vad_f1,
        "Overlap (>=2) Accuracy (%)": 100.0 * ovl_acc,
        "Overlap (>=2) F1 (%)": 100.0 * ovl_f1,
    }

    per_class_metrics = {
        "True Support": true_support,
        "Pred Support": pred_support,
        "Acc per True Class / Recall (%)": 100.0 * recall,
        "Acc per Est Class / Precision (%)": 100.0 * precision,
        "F1-Score (%)": 100.0 * f1,
        "Specificity (%)": 100.0 * specificity,
        "Per-Class MAE": per_class_mae,
        "Per-Class Bias": per_class_bias,
    }
    return global_metrics, per_class_metrics


#%% Cell 3: Visualizations (Row %, Column %, F1-Dice % + Marginal Distributions)
def _format_count(val: int) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}k"
    return str(val)


def plot_normalized_confusion_matrices(
    cm: np.ndarray,
    title: str,
    class_labels: list[str] = CLASS_LABELS,
    cmap: str = "Blues",
) -> plt.Figure:
    """Plot Row-Normalized (%), Column-Normalized (%), and Harmonic Mean / Dice (Diag=F1)
    matrices with True and Predicted marginal class distributions on the axes.
    """
    cm_float = cm.astype(np.float64)
    total = float(cm_float.sum())
    row_sum = cm_float.sum(axis=1, keepdims=True)
    col_sum = cm_float.sum(axis=0, keepdims=True)

    row_pct = 100.0 * _safe_div(cm_float, row_sum)
    col_pct = 100.0 * _safe_div(cm_float, col_sum)
    f1_dice_pct = 100.0 * _safe_div(2.0 * cm_float, row_sum + col_sum)

    # Marginal distributions (% of total frames + rough count)
    true_counts = cm.sum(axis=1)
    pred_counts = cm.sum(axis=0)
    true_dist_pct = 100.0 * true_counts / total
    pred_dist_pct = 100.0 * pred_counts / total

    y_tick_labels_full = [
        f"{lbl}\n{pct:.1f}%\n({_format_count(int(cnt))})"
        for lbl, pct, cnt in zip(class_labels, true_dist_pct, true_counts)
    ]
    x_tick_labels_full = [
        f"{lbl}\n{pct:.1f}%\n({_format_count(int(cnt))})"
        for lbl, pct, cnt in zip(class_labels, pred_dist_pct, pred_counts)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.0), constrained_layout=True)
    panels = [
        (axes[0], row_pct, "Row-Normalized (%)\n[Recall / Acc. per True Class]"),
        (axes[1], col_pct, "Column-Normalized (%)\n[Precision / Acc. per Est. Class]"),
        (axes[2], f1_dice_pct, "Harmonic Mean / Dice (%)\n[Diagonal = Exact Per-Class F1]"),
    ]

    for panel_idx, (ax, mat, subtitle) in enumerate(panels):
        im = ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=100.0)
        ax.set_title(subtitle, fontsize=11, pad=10)
        ax.set_xlabel("Predicted Class  [% of all frames (count)]", fontsize=10, labelpad=8)
        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(x_tick_labels_full, fontsize=8.5)

        if panel_idx == 0:
            ax.set_ylabel("True Class  [% of all frames (count)]", fontsize=10, labelpad=8)
            ax.set_yticklabels(y_tick_labels_full, fontsize=8.5, va="center")
        else:
            ax.set_ylabel("True Class", fontsize=10)
            ax.set_yticklabels(class_labels, fontsize=9.5)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct_val = mat[i, j]
                text_color = "white" if pct_val > 55.0 else "black"
                ax.text(
                    j,
                    i,
                    f"{pct_val:.1f}%\n({_format_count(int(cm[i, j]))})",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold" if i == j else "normal",
                )

    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Percentage (%)", fontsize=10)
    fig.suptitle(
        f"Confusion Matrix Analysis — {title}  (Total N = {_format_count(int(total))})",
        fontsize=13,
        fontweight="bold",
    )
    return fig


for model_name, cm in CONFUSION_MATRICES.items():
    fig = plot_normalized_confusion_matrices(cm, title=model_name)
    plt.show()


#%% Cell 3b: Difference Matrices vs. Reference Model (Model - Reference, in pp)
def _normalized_views(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_pct, col_pct, f1_dice_pct, true_dist_pct, pred_dist_pct)."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    row_sum = cm_f.sum(axis=1, keepdims=True)
    col_sum = cm_f.sum(axis=0, keepdims=True)

    row_pct = 100.0 * _safe_div(cm_f, row_sum)
    col_pct = 100.0 * _safe_div(cm_f, col_sum)
    f1_dice_pct = 100.0 * _safe_div(2.0 * cm_f, row_sum + col_sum)
    true_dist_pct = 100.0 * cm_f.sum(axis=1) / total
    pred_dist_pct = 100.0 * cm_f.sum(axis=0) / total
    return row_pct, col_pct, f1_dice_pct, true_dist_pct, pred_dist_pct


def plot_difference_confusion_matrices(
    cm_target: np.ndarray,
    cm_ref: np.ndarray,
    target_name: str,
    ref_name: str,
    class_labels: list[str] = CLASS_LABELS,
    cmap: str = "RdBu_r",
    vlim: float | None = None,
) -> plt.Figure:
    """Plot 3-panel difference matrices (target - reference) in percentage points (pp)."""
    t_row, t_col, t_f1, t_true_d, t_pred_d = _normalized_views(cm_target)
    r_row, r_col, r_f1, _, r_pred_d = _normalized_views(cm_ref)

    d_row = t_row - r_row
    d_col = t_col - r_col
    d_f1 = t_f1 - r_f1
    d_pred = t_pred_d - r_pred_d

    vmax = float(vlim) if vlim is not None else max(
        float(np.max(np.abs([d_row, d_col, d_f1]))), 1.0
    )

    y_tick_labels_full = [
        f"{lbl}\n{pct:.1f}%"
        for lbl, pct in zip(class_labels, t_true_d)
    ]
    x_tick_labels_diff = [
        f"{lbl}\n{pct:.1f}%\n({dp:+.1f} pp)"
        for lbl, pct, dp in zip(class_labels, t_pred_d, d_pred)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.0), constrained_layout=True)
    panels = [
        (axes[0], d_row, "Δ Row-Normalized (pp)\n[Δ Recall / Acc. per True Class]"),
        (axes[1], d_col, "Δ Column-Normalized (pp)\n[Δ Precision / Acc. per Est. Class]"),
        (axes[2], d_f1, "Δ Harmonic Mean / Dice (pp)\n[Diagonal = Δ Exact Per-Class F1]"),
    ]

    for panel_idx, (ax, mat, subtitle) in enumerate(panels):
        im = ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title(subtitle, fontsize=11, pad=10)
        ax.set_xlabel("Predicted Class  [Target % (Δ vs. Ref)]", fontsize=10, labelpad=8)
        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(x_tick_labels_diff, fontsize=8.5)

        if panel_idx == 0:
            ax.set_ylabel("True Class  [% of all frames]", fontsize=10, labelpad=8)
            ax.set_yticklabels(y_tick_labels_full, fontsize=8.5, va="center")
        else:
            ax.set_ylabel("True Class", fontsize=10)
            ax.set_yticklabels(class_labels, fontsize=9.5)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                text_color = "white" if abs(val) > 0.55 * vmax else "black"
                ax.text(
                    j,
                    i,
                    f"{val:+.1f} pp",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold" if i == j else "normal",
                )

    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Difference (percentage points, Target − Ref)", fontsize=10)
    fig.suptitle(
        f"Difference Matrices: {target_name} − {ref_name}  (Positive on diag = improvement)",
        fontsize=13,
        fontweight="bold",
    )
    return fig


REF_MODEL_NAME = "Model 1 (9481)"
cm_ref = CONFUSION_MATRICES[REF_MODEL_NAME]

for model_name, cm in CONFUSION_MATRICES.items():
    if model_name == REF_MODEL_NAME:
        continue
    fig = plot_difference_confusion_matrices(
        cm_target=cm,
        cm_ref=cm_ref,
        target_name=model_name,
        ref_name=REF_MODEL_NAME,
        # Optional: pass e.g. vlim=15.0 to enforce an identical color scale across both figures
    )
    plt.show()

#%% Cell 4: Global Metrics Comparison Table
all_global: dict[str, dict[str, float]] = {}
all_per_class: dict[str, dict[str, np.ndarray]] = {}

for model_name, cm in CONFUSION_MATRICES.items():
    g_metrics, c_metrics = compute_cm_metrics(cm)
    all_global[model_name] = g_metrics
    all_per_class[model_name] = c_metrics

print("=" * 88)
print("GLOBAL METRICS COMPARISON")
print("=" * 88)
if HAS_PANDAS:
    df_global = pd.DataFrame(all_global)
    print(df_global.to_string(float_format=lambda x: f"{x:,.4f}"))
else:
    model_names = list(all_global.keys())
    header = f"{'Metric':<34s} | " + " | ".join(f"{m:>15s}" for m in model_names)
    print(header)
    print("-" * len(header))
    for metric_name in next(iter(all_global.values())).keys():
        vals = " | ".join(f"{all_global[m][metric_name]:>15.4f}" for m in model_names)
        print(f"{metric_name:<34s} | {vals}")


#%% Cell 5: Per-Class Metrics Comparison Tables
KEY_PER_CLASS_METRICS = [
    "Acc per True Class / Recall (%)",
    "Acc per Est Class / Precision (%)",
    "F1-Score (%)",
    "Specificity (%)",
    "Per-Class MAE",
    "Per-Class Bias",
]

for metric_name in KEY_PER_CLASS_METRICS:
    print("\n" + "=" * 88)
    print(f"PER-CLASS: {metric_name}")
    print("=" * 88)
    data = {m: all_per_class[m][metric_name] for m in CONFUSION_MATRICES}
    if HAS_PANDAS:
        df_cls = pd.DataFrame(data, index=[f"Class {c}" for c in CLASS_LABELS])
        df_cls.loc["Macro Mean"] = df_cls.mean(axis=0)
        print(df_cls.to_string(float_format=lambda x: f"{x:8.3f}"))
    else:
        model_names = list(data.keys())
        header = f"{'Class':<12s} | " + " | ".join(f"{m:>15s}" for m in model_names)
        print(header)
        print("-" * len(header))
        for idx, c in enumerate(CLASS_LABELS):
            vals = " | ".join(f"{data[m][idx]:>15.3f}" for m in model_names)
            print(f"{'Class ' + c:<12s} | {vals}")

#%% Cell 6: Cornell Average Precision (Exact Eq. 4 + CM Hard-Decision Proxy)
def cornell_average_precision_binary(
    y_true_bin: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """Exact implementation of Cornell's Eq. (4):
        AP = sum_{k=1}^{m} (R_k - R_{k-1}) * P_k
    using all unique values in `y_scores` as thresholds (no interpolation).
    Matches `sklearn.metrics.average_precision_score` to machine precision.
    """
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_scores = np.asarray(y_scores, dtype=np.float64).ravel()

    n_pos = int(y_true_bin.sum())
    if n_pos == 0:
        return float("nan")

    # Sort descending by predicted probability
    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true_bin[order]
    s_sorted = y_scores[order]

    # Unique threshold indices: last position of each distinct probability value
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, s_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idx].astype(np.float64)
    pred_pos = (thresh_idx + 1).astype(np.float64)

    precision = tps / pred_pos
    recall = tps / float(n_pos)

    # Prepend R_0 = 0
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def cornell_average_precision_multiclass(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_labels: list[str] = CLASS_LABELS,
) -> dict[str, float]:
    """Compute One-vs-Rest Cornell AP per class + Macro-AP (mAP) on 10 ms frames.

    Args:
        y_true:  Integer ground-truth class indices of shape (T,).
        y_probs: Predicted class probabilities of shape (T, C).
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_probs = np.asarray(y_probs, dtype=np.float64)
    assert y_probs.ndim == 2 and y_probs.shape[0] == y_true.shape[0]

    results: dict[str, float] = {}
    ap_list: list[float] = []
    for c, label in enumerate(class_labels):
        ap_c = cornell_average_precision_binary((y_true == c).astype(np.int64), y_probs[:, c])
        results[f"AP Class {label}"] = ap_c
        if not np.isnan(ap_c):
            ap_list.append(ap_c)

    results["Macro-AP (mAP)"] = float(np.mean(ap_list)) if ap_list else float("nan")
    return results


def hard_decision_ap_from_cm(cm: np.ndarray) -> np.ndarray:
    """Degenerate 2-threshold AP from hard confusion-matrix counts:
        AP_hard = R * P + (1 - R) * prevalence
    NOTE: This is NOT Cornell's threshold-free AP (which requires continuous probs).
    """
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    tp = np.diag(cm)
    true_sup = cm.sum(axis=1)
    pred_sup = cm.sum(axis=0)

    recall = _safe_div(tp, true_sup)
    precision = _safe_div(tp, pred_sup)
    prevalence = true_sup / total
    return recall * precision + (1.0 - recall) * prevalence


# 1) Verify exact Eq. (4) implementation against scikit-learn (if installed)
rng = np.random.default_rng(42)
_dummy_true = rng.integers(0, len(CLASS_LABELS), size=10_000)
_dummy_logits = rng.normal(size=(10_000, len(CLASS_LABELS)))
_dummy_probs = np.exp(_dummy_logits) / np.exp(_dummy_logits).sum(axis=1, keepdims=True)

_ap_exact = cornell_average_precision_multiclass(_dummy_true, _dummy_probs)
try:
    from sklearn.metrics import average_precision_score

    _sk_ap0 = average_precision_score((_dummy_true == 0).astype(int), _dummy_probs[:, 0])
    assert np.isclose(_ap_exact["AP Class 0"], _sk_ap0, atol=1e-12)
    print(f"Cornell Eq. (4) self-check passed (max diff vs sklearn: {abs(_ap_exact['AP Class 0'] - _sk_ap0):.2e}).")
except ImportError:
    print("Cornell Eq. (4) function ready (install scikit-learn to run cross-check).")

# 2) Print the hard-decision AP proxy from the confusion matrices (for reference only)
print("\n" + "=" * 88)
print("HARD-DECISION AP PROXY FROM CONFUSION MATRICES (NOT TRUE THRESHOLD-FREE CORNELL AP)")
print("=" * 88)
hard_ap_data = {m: 100.0 * hard_decision_ap_from_cm(cm) for m, cm in CONFUSION_MATRICES.items()}
if HAS_PANDAS:
    df_hap = pd.DataFrame(hard_ap_data, index=[f"Class {c}" for c in CLASS_LABELS])
    df_hap.loc["Macro Mean"] = df_hap.mean(axis=0)
    print(df_hap.to_string(float_format=lambda x: f"{x:8.3f}"))
else:
    model_names = list(hard_ap_data.keys())
    header = f"{'Class':<12s} | " + " | ".join(f"{m:>15s}" for m in model_names)
    print(header)
    print("-" * len(header))
    for idx, c in enumerate(CLASS_LABELS):
        vals = " | ".join(f"{hard_ap_data[m][idx]:>15.3f}" for m in model_names)
        print(f"{'Class ' + c:<12s} | {vals}")
# %%
