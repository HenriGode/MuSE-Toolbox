import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from torchmetrics.classification import MulticlassConfusionMatrix

from muse_toolbox.metrics.base_metric import BaseMetric

log = logging.getLogger(__name__)


def compute_classification_metrics_from_cm(
    cm: np.ndarray | torch.Tensor | None,
) -> dict[str, float]:
    """Computes aggregate and per-class P/R/F1 metrics from a confusion matrix.

    Follows the convention where rows represent ground-truth classes and columns
    represent predicted classes. Macro-averages are computed over the set of
    present ground-truth classes (``row_sums > 0``), matching ``Balanced_Accuracy``
    and ``mAP``.

    Args:
        cm (np.ndarray | torch.Tensor | None): Square confusion matrix count array
            of shape ``(C, C)``.

    Returns:
        dict[str, float]: Ordered dictionary containing ``Balanced_Accuracy``,
            ``Macro_{Precision,Recall,F1}``, ``Micro_{Precision,Recall,F1}``,
            ``Weighted_{Precision,Recall,F1}``, and per-class
            ``{Precision,Recall,F1,Support}_class_{k}``, or ``{}`` if empty/invalid.
    """
    if cm is None:
        return {}
    cm_arr = (
        cm.detach().cpu().numpy() if isinstance(cm, torch.Tensor) else np.asarray(cm)
    )
    cm_f = cm_arr.astype(np.float64, copy=False)
    if cm_f.ndim != 2 or cm_f.shape[0] != cm_f.shape[1] or cm_f.size == 0:
        return {}

    total = float(cm_f.sum())
    if total <= 0.0:
        return {}

    tp = np.diag(cm_f)
    row_sums = cm_f.sum(axis=1)
    col_sums = cm_f.sum(axis=0)
    valid = row_sums > 0.0
    if not np.any(valid):
        return {}

    recalls = np.divide(tp, row_sums, out=np.zeros_like(tp), where=row_sums > 0.0)
    precisions = np.divide(tp, col_sums, out=np.zeros_like(tp), where=col_sums > 0.0)
    denom = precisions + recalls
    f1s = np.divide(
        2.0 * precisions * recalls, denom, out=np.zeros_like(tp), where=denom > 0.0
    )

    micro = float(tp.sum() / total)
    macro_p = float(np.mean(precisions[valid]))
    macro_r = float(np.mean(recalls[valid]))
    macro_f1 = float(np.mean(f1s[valid]))

    weights = row_sums / total
    weighted_p = float(np.sum(weights * precisions))
    weighted_r = float(np.sum(weights * recalls))
    weighted_f1 = float(np.sum(weights * f1s))

    out: dict[str, float] = {
        "Balanced_Accuracy": macro_r,
        "Macro_Precision": macro_p,
        "Macro_Recall": macro_r,
        "Macro_F1": macro_f1,
        "Micro_Precision": micro,
        "Micro_Recall": micro,
        "Micro_F1": micro,
        "Weighted_Precision": weighted_p,
        "Weighted_Recall": weighted_r,
        "Weighted_F1": weighted_f1,
    }
    for k in range(cm_f.shape[0]):
        out[f"Precision_class_{k}"] = float(precisions[k])
        out[f"Recall_class_{k}"] = float(recalls[k])
        out[f"F1_class_{k}"] = float(f1s[k])
        out[f"Support_class_{k}"] = float(row_sums[k])
    return out


class ConfusionMatrix(BaseMetric):
    """Confusion Matrix metric class for source counting.

    Inherits from ``BaseMetric`` to generate, store, and log a multi-class
    confusion matrix tracking predicted versus actual active speakers/sources.
    """

    is_differentiable = False
    higher_is_better = None
    full_state_update = True
    requires_reference = True

    def __init__(self, max_sources: int, stage: str, *args: Any, **kwargs: Any) -> None:
        """Initializes the ConfusionMatrix metric.

        Args:
            max_sources (int): The maximum number of sources expected.
            stage (str): The execution stage (e.g., ``'val'``, ``'test'``) for logging.
            *args: Variable length arguments passed to ``BaseMetric``.
            **kwargs: Arbitrary keyword arguments passed to ``BaseMetric``.
        """
        super().__init__(*args, requires_numpy=False, **kwargs)
        self.num_classes = max_sources + 1
        self.conf_matrix_metric = MulticlassConfusionMatrix(
            num_classes=self.num_classes
        )
        self.stage = stage
        self.enabled: bool = True
        self.has_updates: bool = False
        self._last_conf_matrix: torch.Tensor | None = None
        self._logged_since_update: bool = False

    def _expand_num_classes(self, new_num_classes: int) -> None:
        """Dynamically expands the internal confusion matrix when higher source counts appear.

        Args:
            new_num_classes (int): Required number of classes (`max_observed + 1`).
        """
        if new_num_classes <= self.num_classes:
            return
        old_confmat = self.conf_matrix_metric.confmat.detach().clone()
        old_c = old_confmat.shape[0]
        new_metric = MulticlassConfusionMatrix(num_classes=new_num_classes).to(
            old_confmat.device
        )
        new_metric.confmat[:old_c, :old_c] = old_confmat
        self.conf_matrix_metric = new_metric
        self.num_classes = new_num_classes

    def update(
        self,
        preds: list[torch.Tensor] | torch.Tensor,
        targets: list[torch.Tensor] | torch.Tensor,
        meta: dict,
        dataloader_idx: int,
    ) -> None:
        """Updates the ConfusionMatrix metric state with new batch data.

        Args:
            preds: List of prediction tensors or a single prediction tensor.
            targets: List of ground truth target tensors or a single target tensor.
            meta (dict): Dictionary with scenario metadata.
            dataloader_idx (int): Current dataloader index.
        """
        if not self.enabled:
            return
        if self.requires_reference and targets is None:
            return

        if isinstance(preds, list):
            if not preds:
                return
            pred_list = [
                torch.argmax(p, dim=-1).reshape(-1) if p.ndim >= 2 else p.reshape(-1)
                for p in preds
            ]
            pred_counts = torch.cat(pred_list).long().cpu()
        else:
            pred_counts = (
                torch.argmax(preds, dim=-1) if preds.ndim >= 2 else preds
            ).reshape(-1).long().cpu()

        if isinstance(targets, list):
            if not targets:
                return
            true_counts = torch.cat([t.reshape(-1) for t in targets]).long().cpu()
        else:
            true_counts = targets.reshape(-1).long().cpu()

        if pred_counts.numel() == 0 or true_counts.numel() == 0:
            return

        max_observed = int(
            max(pred_counts.max().item(), true_counts.max().item())
        )
        if max_observed >= self.num_classes:
            self._expand_num_classes(max_observed + 1)

        self.conf_matrix_metric.update(pred_counts, true_counts)
        self.has_updates = True
        self._logged_since_update = False

    def compute(self) -> dict[str, Any]:
        """Computes the confusion matrix, logs a W&B image, and returns P/R/F1 metrics.

        Returns:
            dict[str, Any]: Scalar tensor dictionary containing Macro/Micro/Weighted
                Precision, Recall, F1, ``Balanced_Accuracy``, and per-class metrics
                derived from the integer confusion matrix counts.
        """
        if not self.enabled or not self.has_updates:
            return {}

        conf_matrix = self.conf_matrix_metric.compute()
        self._last_conf_matrix = conf_matrix.detach().cpu().to(torch.int64)
        if not self._logged_since_update:
            fig, ax = self.conf_matrix_metric.plot(val=conf_matrix)

            # Add titles and labels for clarity
            ax.set_title(f"Confusion Matrix ({self.stage})")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")

            # Log plot to wandb
            if wandb.run:
                wandb.log({f"{self.stage}/ConfusionMatrix": wandb.Image(fig)})

            plt.close(fig)  # Close the figure to free memory
            self._logged_since_update = True

        cls_metrics = compute_classification_metrics_from_cm(self._last_conf_matrix)
        return {
            k: torch.tensor(v, dtype=torch.float32) for k, v in cls_metrics.items()
        }

    def get_confusion_matrix(self) -> torch.Tensor | None:
        """Returns the integer confusion matrix counts tensor of shape ``(C, C)``.

        Returns:
            torch.Tensor | None: Raw integer confusion matrix on CPU, or ``None`` if
                the metric is disabled or has not been evaluated.
        """
        if not self.enabled:
            return None
        if self.has_updates:
            return self.conf_matrix_metric.compute().detach().cpu().to(torch.int64)
        return self._last_conf_matrix

    def get_dataframe(self) -> pd.DataFrame | None:
        """The confusion matrix is an aggregate metric and does not produce per-sample results.

        Returns:
            pd.DataFrame | None: Always returns ``None``.
        """
        return None

    def reset(self) -> None:
        """Resets the internal state of the metric."""
        self.conf_matrix_metric.reset()
        self.has_updates = False
        self._last_conf_matrix = None
        self._logged_since_update = False
