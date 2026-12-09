"""Unit and integration tests for stitched val/test frame-output persistence."""

from __future__ import annotations

import os
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)

from muse_toolbox.callbacks.save_results import SaveTestResultsCallback
from muse_toolbox.data.components.collate import raw_audio_collate_fn
from muse_toolbox.metrics.source_counting.eventF1 import (
    TolerantEventF1,
    recompute_exact_events_from_relative_df,
)
from muse_toolbox.models.source_counting.osc import OSCmodule
from muse_toolbox.utils.dsp import STFTtransform
from muse_toolbox.utils.frame_outputs import (
    FrameOutputBuffer,
    iter_recording_frame_outputs,
    load_frame_outputs,
)

log = logging.getLogger(__name__)


class _SyntheticChunkDataset(Dataset):
    """Deterministic multi-chunk dataset for testing stitched val/test evaluation."""

    def __init__(self, split: str, fs: int = 16000) -> None:
        """Initializes synthetic 2-recording sliding-window chunks.

        Args:
            split (str): Dataset split label.
            fs (int, optional): Audio sample rate in Hz. Defaults to ``16000``.
        """
        super().__init__()
        self.split = split
        self.fs = fs
        g = torch.Generator().manual_seed(123 if split != "test" else 456)

        # Two continuous recordings: 2.5 s each, 1.5 s window with 0.5 s overlap (1.0 s hop)
        self._items: list[dict[str, Any]] = []
        win_samples = int(1.5 * fs)
        hop_samples = int(1.0 * fs)
        hop_stft = 160

        for rec_idx in range(2):
            total_samples = int(2.5 * fs)
            audio = torch.randn(2, total_samples, generator=g) * 0.15
            total_frames = total_samples // hop_stft
            counts = torch.zeros(total_frames, dtype=torch.long)
            counts[total_frames // 3 : (2 * total_frames) // 3] = 1 + rec_idx
            counts[(2 * total_frames) // 3 :] = rec_idx

            starts = [0, hop_samples]
            for c_idx, s_samp in enumerate(starts):
                e_samp = total_samples if c_idx == len(starts) - 1 else s_samp + win_samples
                c_audio = audio[:, s_samp:e_samp]
                s_frame = s_samp // hop_stft
                n_frames = c_audio.shape[1] // hop_stft
                c_counts = counts[s_frame : s_frame + n_frames]
                rec_id = f"{split}_rec{rec_idx}"
                self._items.append(
                    {
                        "input": c_audio,
                        "mic_pos": torch.tensor(
                            [[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=torch.float32
                        ),
                        "meta": {
                            "recording_id": rec_id,
                            "scenario_id": f"{rec_id}_{s_samp}",
                            "start_sample": s_samp,
                            "hop_samples": hop_samples,
                            "is_last_chunk": c_idx == len(starts) - 1,
                            "num_mics": 2,
                            "source_count": c_counts,
                        },
                    }
                )

    def __len__(self) -> int:
        """Returns total number of chunks."""
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Returns chunk dictionary compatible with ``raw_audio_collate_fn``."""
        return self._items[idx]


class _CorruptWeightsOnEpochOneCallback(Callback):
    """Deliberately degrades model weights at epoch 1 so epoch 0 remains ``best``."""

    def on_train_epoch_start(self, trainer: Trainer, pl_module: Any) -> None:
        """Corrupts classifier bias at the start of epoch 1."""
        if trainer.current_epoch == 1:
            with torch.no_grad():
                for name, param in pl_module.named_parameters():
                    if "out_proj" in name or "classifier" in name or param.ndim == 1:
                        param.fill_(-25.0)
                # Force extreme prediction of class 4 (rare/absent) to spike val/loss
                last_param = list(pl_module.parameters())[-1]
                if last_param.numel() >= 5:
                    last_param.zero_()
                    last_param[-1] = 50.0


def _build_tiny_osc_model() -> OSCmodule:
    """Constructs a lightweight ``OSCmodule`` via Hydra for fast CPU verification."""
    GlobalHydra.instance().clear()
    config_dir = str(PROJECT_ROOT / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="default",
            overrides=[
                "model.source_count_estimator.embed_dim=32",
                "model.source_count_estimator.n_heads=4",
                "model.source_count_estimator.ff_inner=64",
                "model.source_count_estimator.n_layers=1",
                "model.source_count_estimator.dropout=0.0",
                "model.lr_scheduler_config=null",
                "model.compute_complexity_metrics=False",
                "model.check_causality=False",
            ],
        )
    assert bool(cfg.validate) is True
    assert bool(cfg.callbacks.save_test_results.save_val_predictions) is True
    assert bool(cfg.callbacks.save_test_results.save_test_predictions) is True
    with torch.random.fork_rng():
        torch.manual_seed(42)
        return instantiate(cfg.model)


def test_frame_output_buffer_roundtrip_and_iter(tmp_path: Path) -> None:
    """Verifies CSR buffering, float16 clamping, atomic write, and recording iteration."""
    buf = FrameOutputBuffer(dtype="float16")
    assert not buf.has_data

    g = torch.Generator().manual_seed(7)
    logits_a0 = torch.randn(40, 5, generator=g) * 3.0
    logits_a1 = torch.randn(25, 5, generator=g) * 3.0
    targets_a0 = torch.randint(0, 5, (40,), generator=g)
    targets_a1 = torch.randint(0, 5, (25,), generator=g)

    logits_b0 = torch.randn(30, 5, generator=g) * 3.0
    targets_b0 = torch.randint(0, 5, (30,), generator=g)

    buf.update(
        [logits_a0, logits_b0],
        [targets_a0, targets_b0],
        {
            "recording_id": ["EN2002a_Array1", "EN2002b_Array1"],
            "is_last_chunk": [False, True],
            "num_mics": [8, 4],
        },
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        buf.update(
            [logits_a1.to(torch.bfloat16)],
            [targets_a1],
            {
                "recording_id": ["EN2002a_Array1"],
                "is_last_chunk": [True],
                "num_mics": [8],
            },
        )
    assert buf.has_data

    npz_path = tmp_path / "predictions" / "test_frame_outputs.npz"
    info = buf.save_npz(
        npz_path, dataset_name="ami", split="test", frame_shift_s=0.01, compress=True
    )
    assert npz_path.exists()
    assert info["num_recordings"] == 2
    assert info["total_frames"] == 95
    assert info["num_classes"] == 5

    loaded = load_frame_outputs(npz_path, as_probs=True, temperature=1.25)
    assert loaded["logits"].shape == (95, 5)
    assert loaded["logits"].dtype == np.float16
    assert loaded["preds"].shape == (95,)
    assert loaded["targets"] is not None and loaded["targets"].shape == (95,)
    assert loaded["probs"].shape == (95, 5)
    assert np.allclose(loaded["probs"].sum(axis=-1), 1.0, atol=1e-5)
    assert loaded["recording_ids"] == ["EN2002a_Array1", "EN2002b_Array1"]
    assert loaded["num_mics"].tolist() == [8, 4]
    assert loaded["num_frames"].tolist() == [65, 30]

    recs = list(iter_recording_frame_outputs(loaded, as_probs=True))
    assert len(recs) == 2
    assert recs[0]["recording_id"] == "EN2002a_Array1"
    assert recs[0]["num_frames"] == 65
    assert np.array_equal(
        recs[0]["targets"], torch.cat([targets_a0, targets_a1]).numpy()
    )
    assert np.array_equal(
        recs[0]["preds"],
        torch.cat([logits_a0, logits_a1]).to(torch.float16).argmax(dim=-1).numpy(),
    )
    assert recs[1]["recording_id"] == "EN2002b_Array1"
    assert recs[1]["num_frames"] == 30
    assert np.array_equal(recs[1]["targets"], targets_b0.numpy())


def test_post_fit_best_ckpt_val_and_test_frame_outputs(tmp_path: Path) -> None:
    """Verifies fit skips val writes while post-fit validate/test persist best-ckpt outputs."""
    run_dir = tmp_path / "run_01"
    ckpt_dir = run_dir / "checkpoints"

    train_dl = DataLoader(
        _SyntheticChunkDataset("train"),
        batch_size=2,
        shuffle=False,
        collate_fn=raw_audio_collate_fn,
    )
    val_dl = DataLoader(
        _SyntheticChunkDataset("val"),
        batch_size=2,
        shuffle=False,
        collate_fn=raw_audio_collate_fn,
    )
    test_dl = DataLoader(
        _SyntheticChunkDataset("test"),
        batch_size=1,
        shuffle=False,
        collate_fn=raw_audio_collate_fn,
    )

    model = _build_tiny_osc_model()
    model.val_dataset_name = "ami_syn"
    model.configure_test_datasets(["ami_syn"], dataset_max_sources=[4])

    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        filename="{epoch:02d}-{val_loss:.3f}",
    )
    early_cb = EarlyStopping(monitor="val/loss", patience=5, mode="min")
    save_cb = SaveTestResultsCallback(run_dir=str(run_dir))

    trainer = Trainer(
        default_root_dir=str(run_dir),
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=1,
        callbacks=[ckpt_cb, early_cb, _CorruptWeightsOnEpochOneCallback(), save_cb],
    )

    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # 1. During trainer.fit(), val/ must NOT be written on every epoch
    assert not (run_dir / "val").exists()
    assert ckpt_cb.best_model_score is not None
    best_val_loss = float(ckpt_cb.best_model_score.item())
    assert "epoch=00" in Path(ckpt_cb.best_model_path).name

    # 2. Post-training best-checkpoint validation writes val/results/* and val/predictions/*
    _ = trainer.validate(model, dataloaders=val_dl, ckpt_path="best")
    val_summary_csv = run_dir / "val" / "results" / "val_metrics_summary.csv"
    val_cm_npy = run_dir / "val" / "results" / "val_confusion_matrix.npy"
    val_npz = run_dir / "val" / "predictions" / "val_frame_outputs.npz"
    assert val_summary_csv.exists()
    assert val_cm_npy.exists()
    assert val_npz.exists()

    val_summary = pd.read_csv(val_summary_csv)
    assert "ami_syn" in list(val_summary["dataset"])
    val_row = val_summary[val_summary["dataset"] == "overall_pooled"].iloc[0]
    assert abs(float(val_row["loss"]) - best_val_loss) < 1e-5

    val_data = load_frame_outputs(val_npz, as_probs=True)
    assert val_data["targets"] is not None
    recomp_val_acc = float((val_data["preds"] == val_data["targets"]).mean())
    recomp_val_mae = float(np.abs(val_data["preds"] - val_data["targets"]).mean())
    recomp_val_ce = float(
        torch.nn.functional.cross_entropy(
            torch.from_numpy(val_data["logits"].astype(np.float32)),
            torch.from_numpy(val_data["targets"]),
        ).item()
    )
    assert abs(recomp_val_acc - float(val_row["Accuracy"])) < 1e-5
    assert abs(recomp_val_mae - float(val_row["MAE"])) < 1e-5
    assert abs(recomp_val_ce - best_val_loss) < 1e-3
    assert int(np.load(val_cm_npy).sum()) == len(val_data["targets"])

    # 3. Testing with best checkpoint writes test/results/* and test/predictions/*
    _ = trainer.test(model, dataloaders=[test_dl], ckpt_path="best")
    test_summary_csv = run_dir / "test" / "results" / "test_metrics_summary.csv"
    test_cm_npy = run_dir / "test" / "results" / "test_confusion_matrix.npy"
    test_npz = run_dir / "test" / "predictions" / "test_frame_outputs.npz"
    assert test_summary_csv.exists()
    assert test_cm_npy.exists()
    assert test_npz.exists()

    test_row = pd.read_csv(test_summary_csv).query("dataset == 'overall_pooled'").iloc[0]
    assert "F1score_exact_overall" in test_row
    assert (run_dir / "test" / "results" / "test_events.csv").exists()
    test_data = load_frame_outputs(test_npz, as_probs=True)
    assert test_data["targets"] is not None
    assert abs(float((test_data["preds"] == test_data["targets"]).mean()) - float(test_row["Accuracy"])) < 1e-5
    assert int(np.load(test_cm_npy).sum()) == len(test_data["targets"])

    # 4. Backfill safety: overwrite_existing_results=False preserves archived CSVs untouched
    sentinel_bytes = test_summary_csv.read_bytes()
    test_cm_npy.unlink()
    (run_dir / "test" / "results" / "test_confusion_matrix.csv").unlink()
    test_npz.unlink()

    backfill_cb = SaveTestResultsCallback(
        run_dir=str(run_dir),
        overwrite_existing_results=False,
        overwrite_existing_predictions=True,
    )
    backfill_trainer = Trainer(
        default_root_dir=str(run_dir),
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        callbacks=[backfill_cb],
    )
    _ = backfill_trainer.test(
        model, dataloaders=[test_dl], ckpt_path=ckpt_cb.best_model_path
    )
    assert test_summary_csv.read_bytes() == sentinel_bytes
    assert test_cm_npy.exists()
    assert test_npz.exists()


def test_exact_vs_relative_step_matching_and_offline_reconstruction(
    tmp_path: Path,
) -> None:
    """Verifies exact-step vs relative act/deact matching and offline CSV reconstruction."""
    from unittest.mock import MagicMock

    transform = STFTtransform(
        sampling_frequency=16000,
        frame_length=0.025,
        frame_shift=0.010,
        remove_DC=True,
        remove_Nyquist=True,
    )

    def _seq_to_logits(seq: torch.Tensor) -> torch.Tensor:
        lg = torch.full((seq.numel(), 5), -10.0)
        lg[torch.arange(seq.numel()), seq] = 10.0
        return lg

    # Case A: Systematic baseline count offset (GT: 1->2 at frame 20, Pred: 0->1 at frame 22)
    true_a = torch.cat(
        [torch.ones(20, dtype=torch.long), torch.full((30,), 2, dtype=torch.long)]
    )
    pred_a = torch.cat(
        [torch.zeros(22, dtype=torch.long), torch.ones(28, dtype=torch.long)]
    )
    ev_a = TolerantEventF1(
        transform=transform,
        tolerance_time=1.0,
        past_tolerance_time=0.0,
        causal_mode=True,
        compute_exact_step_metrics=True,
    )
    ev_a.update([_seq_to_logits(pred_a)], [true_a], {"recording_id": ["recA"]}, 0)
    res_a = ev_a.compute()
    assert abs(float(res_a["F1score_overall"].item()) - 1.0) < 1e-5
    assert abs(float(res_a["delay_mean_overall"].item()) - 0.02) < 1e-5
    assert float(res_a["F1score_exact_overall"].item()) == 0.0
    ex_df_a = ev_a.get_exact_events_dataframe()
    assert ex_df_a is not None
    assert set(ex_df_a["status"]) == {"FP", "FN"}

    # Case B: Mixed exact and mismatched transitions across two recordings + offline re-match
    true_b1 = torch.cat(
        [
            torch.zeros(10, dtype=torch.long),
            torch.ones(20, dtype=torch.long),
            torch.full((20,), 2, dtype=torch.long),
            torch.zeros(20, dtype=torch.long),
        ]
    )
    pred_b1 = torch.cat(
        [
            torch.zeros(12, dtype=torch.long),
            torch.ones(16, dtype=torch.long),
            torch.full((22,), 2, dtype=torch.long),
            torch.ones(10, dtype=torch.long),
            torch.zeros(10, dtype=torch.long),
        ]
    )
    true_b2 = true_a
    pred_b2 = pred_a

    ev_b = TolerantEventF1(
        transform=transform,
        tolerance_time=1.0,
        past_tolerance_time=1.0,
        causal_mode=False,
        compute_exact_step_metrics=True,
    )
    ev_b.update(
        [_seq_to_logits(pred_b1), _seq_to_logits(pred_b2)],
        [true_b1, true_b2],
        {"recording_id": ["recB1", "recB2"], "num_mics": [8, 8]},
        0,
    )
    res_b = ev_b.compute()
    rel_df = ev_b.get_events_dataframe()
    ex_df = ev_b.get_exact_events_dataframe()
    assert rel_df is not None and ex_df is not None

    # Exact reconstruction from relative CSV matches direct TolerantEventF1 1:1
    off_metrics, off_ex_df = recompute_exact_events_from_relative_df(
        rel_df,
        past_tolerance_frames=100,
        future_tolerance_frames=100,
        frame_shift_s=0.01,
    )
    for key, off_val in off_metrics.items():
        direct_val = float(res_b[key].item())
        assert abs(off_val - direct_val) < 1e-6, (
            f"Mismatch on {key}: offline={off_val} vs direct={direct_val}"
        )
    assert len(off_ex_df) == len(ex_df)
    assert off_ex_df["status"].value_counts().to_dict() == ex_df["status"].value_counts().to_dict()

    # SaveTestResultsCallback writes both test_events.csv and test_events_exact.csv
    osc = _build_tiny_osc_model()
    osc.log_dict = MagicMock()  # type: ignore[method-assign]
    osc.configure_test_datasets(["syn_ev"], dataset_max_sources=[4])
    for target_col in (osc.test_metric_collections["syn_ev"], osc.metric_collections["test"]):
        target_col.update(
            [_seq_to_logits(pred_b1), _seq_to_logits(pred_b2)],
            [true_b1, true_b2],
            {"recording_id": ["recB1", "recB2"], "scenario_id": ["sc1", "sc2"], "num_mics": [8, 8]},
            0,
        )
    res_dir = tmp_path / "results_exact"
    cb = SaveTestResultsCallback(save_dir=str(res_dir))
    tr_mock = MagicMock()
    tr_mock.validating = False
    tr_mock.training = False
    tr_mock.callback_metrics = {"test/loss": torch.tensor(0.25)}
    cb.on_test_epoch_end(tr_mock, osc)

    assert (res_dir / "test_events.csv").is_file()
    assert (res_dir / "test_events_exact.csv").is_file()
    sum_df = pd.read_csv(res_dir / "test_metrics_summary.csv")
    assert "F1score_overall" in sum_df.columns
    assert "F1score_exact_overall" in sum_df.columns
    assert "delay_abs_std_overall" in sum_df.columns
    assert "delay_abs_std_exact_overall" in sum_df.columns
    tp_dir_abs = torch.tensor(
        rel_df.loc[rel_df["status"] == "TP", "delay_s"].astype(float).abs().to_numpy(),
        dtype=torch.float32,
    )
    assert abs(
        float(res_b["delay_abs_std_overall"].item())
        - float(tp_dir_abs.std(unbiased=False).item())
    ) < 1e-6

    # Verify backfill_exact_events_for_run upgrades a legacy run dir to match a new run 1:1
    import sys
    from omegaconf import OmegaConf

    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from extract_eval_outputs import backfill_exact_events_for_run

    legacy_run = tmp_path / "legacy_run"
    (legacy_run / "logging" / ".hydra").mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create(
            {
                "model": {
                    "source_count_estimator": {"causal": False},
                    "metrics_test": {
                        "TolerantEventF1": {
                            "tolerance_time": 1.0,
                            "past_tolerance_time": 0.0,
                        }
                    },
                },
                "transform": {"frame_shift": 0.01},
            }
        ),
        legacy_run / "logging" / ".hydra" / "config.yaml",
    )
    leg_test_res = legacy_run / "test" / "results"
    leg_test_res.mkdir(parents=True)
    (leg_test_res / "test_events.csv").write_text(
        (res_dir / "test_events.csv").read_text(encoding="utf-8"), encoding="utf-8"
    )
    drop_cols = [
        c for c in sum_df.columns if "exact_" in c or "delay_abs_std_" in c
    ]
    sum_df.drop(columns=drop_cols).to_csv(
        leg_test_res / "test_metrics_summary.csv", index=False
    )
    nm_df = pd.read_csv(res_dir / "test_metrics_by_num_mics.csv")
    nm_df.drop(columns=[c for c in drop_cols if c in nm_df.columns]).to_csv(
        leg_test_res / "test_metrics_by_num_mics.csv", index=False
    )

    rep = backfill_exact_events_for_run(legacy_run, splits=["test"], overwrite_results=False)
    assert rep["test"]["wrote_exact_csv"] is True
    assert rep["test"]["updated_summary_csv"] is True
    assert rep["test"]["updated_num_mics_csv"] is True
    assert (leg_test_res / "test_events_exact.csv").is_file()

    backfilled_sum = pd.read_csv(leg_test_res / "test_metrics_summary.csv")
    backfilled_nm = pd.read_csv(leg_test_res / "test_metrics_by_num_mics.csv")
    assert set(backfilled_sum.columns) == set(sum_df.columns)
    assert set(backfilled_nm.columns) == set(nm_df.columns)
    for col in drop_cols:
        assert abs(float(backfilled_sum[col].iloc[0]) - float(sum_df[col].iloc[0])) < 1e-6
        assert abs(float(backfilled_nm[col].iloc[0]) - float(nm_df[col].iloc[0])) < 1e-6

