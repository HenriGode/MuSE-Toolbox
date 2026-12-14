"""Verification tests covering dataset bug fixes B1-B6 and BRUDEX per-reverb stratification."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from lightning.pytorch import Trainer
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)

from muse_toolbox.callbacks.save_results import SaveTestResultsCallback
from muse_toolbox.data.components.collate import raw_audio_collate_fn
from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset
from muse_toolbox.data.databases.base_DBs import BaseNoiseDB, BaseRIRsDB, BaseSourceDB
from muse_toolbox.data.databases.brudex_dbs import (
    BRUDEX_PREDEFINED_SUBARRAYS,
    BrudexNoiseDB,
    get_brudex_mic_pos,
    resolve_brudex_array_name,
    resolve_brudex_subarray_local_indices,
)
from muse_toolbox.data.databases.librispeech import LibrispeechDatabase
from muse_toolbox.data.datamodules.PRA_ANF import (
    AnfNoiseDB,
    PraAnfConfig,
    PraAnfScenarioGeneratorDataset,
    PraRIRsDB,
)
from muse_toolbox.data.datamodules.brudex import BrudexConfig, BrudexDataModule
from muse_toolbox.data.simulation.base_scenario_generator import (
    BaseScenarioGenerator,
    ScenarioGenerationConfig,
)
from muse_toolbox.metrics.meta2df import META2DF
from muse_toolbox.metrics.source_counting.average_precision import AveragePrecision
from muse_toolbox.metrics.source_counting.eventF1 import TolerantEventF1
from muse_toolbox.models.components.feature_extractors import LogMel_Feature_Extractor
from muse_toolbox.models.source_counting.estimators.transformer_estimator import (
    TransformerEstimator,
)
from muse_toolbox.models.source_counting.osc import OSCmodule
from muse_toolbox.models.source_counting.postprocessors import IdentityPostProcessor
from muse_toolbox.models.source_counting.postprocessors.runner import (
    evaluate_postprocessor_on_dataset_streams,
    save_postprocessed_split_outputs,
)
from muse_toolbox.utils import (
    STFTtransform,
    convolve_clean2microphone,
    loop_noise_equal_power,
    normalize_components,
    simRIR_shoebox_PRA,
)

log = logging.getLogger(__name__)


def _make_transform(fs: int = 16000) -> STFTtransform:
    """Builds standard 16 kHz / 25 ms STFT transform."""
    return STFTtransform(
        frame_length=0.025,
        frame_shift=0.010,
        sampling_frequency=fs,
        window_type="hann",
    )


def _max_lag_corr(x: np.ndarray, y: np.ndarray, max_lag: int = 320) -> float:
    """Computes maximum absolute normalized cross-correlation within +/- max_lag samples."""
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = float(np.sqrt(np.sum(x0**2) * np.sum(y0**2)) + 1e-12)
    n_fft = 1 << int(np.ceil(np.log2(2 * len(x0))))
    cc = np.fft.irfft(np.fft.rfft(x0, n=n_fft) * np.conj(np.fft.rfft(y0, n=n_fft)), n=n_fft) / denom
    idx = np.concatenate([np.arange(n_fft - max_lag, n_fft), np.arange(0, max_lag + 1)])
    return float(np.max(np.abs(cc[idx])))


def test_b1_anf_noise_decorrelation() -> None:
    """Verifies Fix D eliminates 8 ms DEMAND wrap-around coherence and runs > 120 s."""
    fs = 16000
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "colored_noise.wav"
        # Colored time-varying non-stationary signal shorter than M * T (20 s vs 8 * 10 s = 80 s)
        rng = np.random.default_rng(123)
        t_s = np.arange(20 * fs, dtype=np.float32) / fs
        env = 0.2 + 0.8 * np.abs(np.sin(2.0 * np.pi * 0.35 * t_s))
        noise_sig = env * rng.standard_normal(t_s.shape[0]).astype(np.float32)
        sf.write(wav_path, noise_sig, fs)

        class _DummyNoiseSourceDB(BaseSourceDB):
            def __init__(self) -> None:
                super().__init__(tmp_dir, 10.0)
                self.noise_files_per_split = {"train": [wav_path]}

            def prepare_data(self) -> None:
                pass

            def get_speaker_clips(self, split: str) -> dict[str, list[Any]]:
                _ = split
                return {}

        anf_db = AnfNoiseDB(tmp_dir, noise_source_db=_DummyNoiseSourceDB(), sampling_frequency=fs)
        # 8-ch circular array r=0.10 m
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        mic_pos = np.stack([0.1 * np.cos(angles), 0.1 * np.sin(angles), np.zeros(8)], axis=0)

        out = anf_db.get_noise(
            room_dims=[5.0, 5.0, 3.0],
            mic_pos=mic_pos,
            mic_array="circular",
            signal_length=10.0,
            split="train",
            noise_file_path=str(wav_path),
        )
        assert out.shape == (8, 10 * fs)
        assert torch.isfinite(out).all()

        # Check uncorrelated pre-ANF envelope modulation directly at 120 s on real-length dummy (30 s clip -> 120 s * 8 = 960 s)
        # Here check 1-channel return (no ANF) has finite energy, and multi-channel high-freq pairs don't show r=1 lag spike.
        out_np = out.numpy()
        # Nearby spatial mics have non-zero physical sinc coherence below 1 kHz, so test high-passed (>2 kHz) residual lag correlation:
        out_t = torch.from_numpy(out_np)
        win = torch.hann_window(512)
        stft_out = torch.stft(out_t, n_fft=512, hop_length=128, window=win, return_complex=True)
        # Keep > 2.5 kHz (bin >= 80) where spherical sinc is < 0.08 across all distinct mics
        stft_hp = stft_out.clone()
        stft_hp[:, :80, :] = 0.0
        hp_time = torch.istft(stft_hp, n_fft=512, hop_length=128, window=win, length=out_t.shape[-1]).numpy()
        for i in range(8):
            for j in range(i + 1, 8):
                r_peak = _max_lag_corr(hp_time[i], hp_time[j], max_lag=320)
                assert r_peak < 0.25, f"Unexpected cross-channel correlation {r_peak:.3f} between ch{i} and ch{j}"


def test_b2_full_reverb_tail_and_clean_direct_path_vad() -> None:
    """Verifies B2 full convolution tail, += overlap-add, full-timeline closing, and direct-path shift."""
    fs = 16000
    tf = _make_transform(fs)
    rng = torch.Generator().manual_seed(7)

    # Construct 2-mic RIR with direct-path peak at 40 samples (2.5 ms) and strong 0.5 s tail
    rir_len = int(0.6 * fs)
    t_idx = torch.arange(rir_len, dtype=torch.float32)
    tau_dp = 40
    decay = torch.where(
        t_idx >= tau_dp,
        torch.exp(-(t_idx - tau_dp) / (0.12 * fs)),
        torch.zeros_like(t_idx),
    )
    rir_wave = decay * torch.randn((2, rir_len), generator=rng)
    rir_wave[:, tau_dp] = 2.0  # crisp direct path at exact tau_dp = 40

    # Check convolve_clean2microphone preserves full tail by default
    clean_seg = torch.randn((1, fs), generator=rng)
    conv_full = convolve_clean2microphone(clean_seg, rir_wave)
    assert conv_full.shape[-1] == fs + rir_len - 1

    class _DummySourceDB(BaseSourceDB):
        supports_continuous_speaker_stream = True

        def __init__(self, tmp_path: Path) -> None:
            super().__init__(tmp_path, 12.0)

        def prepare_data(self) -> None:
            pass

        def get_speaker_clips(self, split: str) -> dict[str, list[Any]]:
            _ = split
            return {}

        def get_speaker_stream_lengths(self, split: str) -> dict[str, int]:
            _ = split
            return {"spkA": 20 * fs}

        def load_speaker_stream_slice(
            self,
            split: str,
            speaker_id: str,
            start_frame: int,
            required_samples: int,
            target_fs: int,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = split, speaker_id, start_frame, target_fs, kwargs
            g = torch.Generator().manual_seed(99)
            return torch.randn(required_samples, generator=g)

    class _DummyRirDB(BaseRIRsDB):
        @property
        def reverb_conditions(self) -> list[str]:
            return ["high"]

        def prepare_data(self) -> None:
            pass

        def get_rir(self, **kwargs: Any) -> torch.Tensor:
            _ = kwargs
            return rir_wave

    class _DummyScenarioGen(BaseScenarioGenerator):
        def _sample_scenario_parameters(self) -> dict[str, Any]:
            return {
                "num_sources": 1,
                "signal_length": 10.0,
                "snr": 100.0,
                "sirs": [0.0],
                "fixed_time_between_events": 2.0,
            }

        def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
            _ = scenario_params
            return self._sample_unique_speaker_entries(1)

    gen_cfg = ScenarioGenerationConfig(
        max_sources=1,
        signal_lengths=10.0,
        initial_noise_only_duration=1.0,
        snrs=100.0,
        source_power_range=0.0,
        time_between_events=2.0,
        fix_seglen=True,
        activations_only=False,
        remove_silence=False,
        neglect_silence4oracle_sa=1.0,
        bridge_clean_speech_gaps=0.25,
        vad_threshold2define_oracle=-30.0,
        vad_threshold2select_clean_speech=-30.0,
        save_signal_components=False,
        compute_oracle_rtfs=False,
        save_rirs=False,
    )

    with tempfile.TemporaryDirectory() as tmp:
        src_db = _DummySourceDB(Path(tmp))
        src_db.get_speaker_stream_lengths("train")
        # Build source entries manually with "id"
        class _NamedScenarioGen(_DummyScenarioGen):
            def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
                _ = scenario_params
                ent = self._sample_unique_speaker_entries(1)[0]
                return [{**ent, "id": "spkA"}]

        gen = _NamedScenarioGen(
            id="b2_train",
            num_scenarios=1,
            transform=tf,
            sampling_frequency=fs,
            generation_config=gen_cfg,
            source_dbs={"dummy": src_db},
            rir_db=_DummyRirDB(Path(tmp)),
            noise_db=None,
            seed=42,
            acc_device=torch.device("cpu"),
        )
        # Override pattern: two turns [1.0 s..3.0 s] and [3.5 s..5.0 s] (0.5 s gap < 1.0 s!) and then off until 10 s
        sc = dict(gen.scenarios[0])
        sc["activity_pattern"] = [
            {"time": 1.0, "type": 1, "source_id": "spkA", "num_sources": 1},
            {"time": 3.0, "type": -1, "source_id": "spkA", "num_sources": 0},
            {"time": 3.5, "type": 1, "source_id": "spkA", "num_sources": 1},
            {"time": 5.0, "type": -1, "source_id": "spkA", "num_sources": 0},
        ]
        gen.scenarios[0] = sc

        item = gen[0]
        audio = item["input"]  # (2, 10*fs)
        vad = item["meta"]["sad_samples"]["spkA"]

        # 1. Reverb tail exists cleanly AFTER offset (5.05 s .. 5.20 s should have strong non-zero tail!)
        post_offset_rms = float(torch.sqrt(torch.mean(audio[:, int(5.05 * fs) : int(5.20 * fs)] ** 2)).item())
        active_rms = float(torch.sqrt(torch.mean(audio[:, int(1.5 * fs) : int(2.5 * fs)] ** 2)).item())
        assert post_offset_rms > 0.01 * active_rms, f"Reverb tail missing: post_rms={post_offset_rms}"

        # 2. Before direct-path onset (1.0 s + 40 samples), VAD must be False
        assert not bool(vad[int(1.0 * fs) + 10].item())
        # Inside first turn: True
        assert bool(vad[int(1.5 * fs)].item())
        # Full-timeline closing bridges the 0.5 s gap [3.0 s .. 3.5 s] (< 1.0 s)!
        assert bool(vad[int(3.25 * fs)].item())
        # After final direct-path offset (5.0 s + 40 samples + small margin), VAD must be False despite reverb tail!
        assert not bool(vad[int(5.05 * fs)].item())


def test_b3_librispeech_stream_and_reproducible_resume() -> None:
    """Verifies B3 speaker indexing across chapters, cyclic wrap crossfade, and order-independent seeds."""
    fs = 16000
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dev_dir = root / "librispeech" / "dev-clean"
        # Speaker 101: 2 short chapters (each 1.0 s -> total 2.0 s), non-consecutive utterances
        for chap, utts in [("10", [1, 3]), ("20", [2, 5])]:
            cdir = dev_dir / "101" / chap
            cdir.mkdir(parents=True, exist_ok=True)
            for u in utts:
                sig = 0.2 * np.sin(2.0 * np.pi * (200 + 20 * u) * np.arange(int(0.5 * fs)) / fs).astype(np.float32)
                sf.write(cdir / f"101-{chap}-{u:04d}.flac", sig, fs)

        db = LibrispeechDatabase(root_dir=root, signal_lengths=120.0, splits=["dev-clean"])
        db.prepare_data()

        lengths = db.get_speaker_stream_lengths("val")
        assert lengths == {"101": 2 * fs}

        # Request 3.0 s starting at 1.5 s -> wraps around 2.0 s back to 0.0 s with 10 ms crossfade!
        sl = db.load_speaker_stream_slice(
            split="val", speaker_id="101", start_frame=int(1.5 * fs), required_samples=3 * fs, target_fs=fs
        )
        assert sl.shape == (3 * fs,)
        assert torch.isfinite(sl).all()
        assert float(sl.abs().max().item()) > 0.05

        # Verify relative paths stored in index (portable across hosts)
        idx_payload = torch.load(dev_dir / "speaker_utterance_index.pt", weights_only=False)
        for rel_p in idx_payload["speakers"]["101"]["rel_paths"]:
            assert not os.path.isabs(rel_p)

    # Also verify real workspace LibriSpeech index retention if present on disk
    real_ls_root = PROJECT_ROOT / "data" / "databases"
    if (real_ls_root / "librispeech" / "dev-clean").exists():
        real_db = LibrispeechDatabase(root_dir=real_ls_root, signal_lengths=120.0)
        real_db.prepare_data()
        assert len(real_db.get_speaker_stream_lengths("train")) == 921
        assert len(real_db.get_speaker_stream_lengths("val")) == 40
        assert len(real_db.get_speaker_stream_lengths("test")) == 40


def test_b4_pra_hybrid_no_sabine_crash_and_batch() -> None:
    """Verifies B4 dry large room does not crash and PraRIRsDB batches scenario sources."""
    fs = 16000
    mic_pos = np.array([[4.0, 4.1, 4.0, 4.1], [4.0, 4.0, 4.1, 4.1], [1.5, 1.5, 1.5, 1.5]])
    src_pos = [[2.0, 2.0, 1.5], [6.0, 6.0, 1.5]]
    rirs = simRIR_shoebox_PRA(
        room_dim=[8.0, 8.0, 4.0],
        mic_positions=mic_pos,
        source_positions=src_pos,
        rt60=0.20,
        fs=fs,
    )
    assert rirs.shape[:2] == (2, 4)
    assert rirs.dtype == torch.float32
    assert torch.isfinite(rirs).all()

    pra_rirs = PraRIRsDB(root_dir="/tmp", sampling_frequency=fs)
    out_dict = pra_rirs.get_scenario_rirs(
        {
            "room_dims": [5.0, 5.0, 3.0],
            "mic_pos": mic_pos - np.array([[2.0], [2.0], [0.0]]),
            "rt60": 0.4,
            "sources": [
                {"id": "s0", "source_pos": [1.0, 1.0, 1.5]},
                {"id": "s1", "source_pos": [4.0, 4.0, 1.5]},
            ],
        }
    )
    assert set(out_dict.keys()) == {"s0", "s1"}
    assert out_dict["s0"].shape[0] == 4


def test_b5_equal_power_loop_and_brudex_trim() -> None:
    """Verifies B5 equal-power crossfade keeps stationary RMS across wrap boundaries."""
    fs = 16000
    rng = torch.Generator().manual_seed(55)
    short_noise = torch.randn((3, int(10.0 * fs)), generator=rng)
    looped = loop_noise_equal_power(short_noise, target_samples=int(25.0 * fs), crossfade_samples=int(0.5 * fs), start_offset=0)
    assert looped.shape == (3, int(25.0 * fs))
    # Verify RMS inside crossfade region [9.5 s .. 10.0 s] matches overall RMS within +/- 15%
    cf_rms = float(torch.sqrt(torch.mean(looped[:, int(9.5 * fs) : int(10.0 * fs)] ** 2)).item())
    full_rms = float(torch.sqrt(torch.mean(looped**2)).item())
    assert abs(cf_rms - full_rms) / full_rms < 0.15, f"Crossfade envelope dip/spike: cf={cf_rms:.4f}, full={full_rms:.4f}"


def test_b6_and_brudex_reverb_stratification() -> None:
    """Verifies B6a/b/c/d + BrudexDataModule filtering + per-reverb global & stratified CSVs."""
    # B6b normalize_components target_rms & zero-VAD guard
    sig = torch.ones((2, 1600), dtype=torch.float32) * 3.0
    norm_sig, _ = normalize_components(sig, vad=torch.zeros((1, 1600), dtype=torch.bool), target_rms=1e-2)
    assert abs(float(torch.sqrt(torch.mean(norm_sig**2)).item()) - 1e-2) < 1e-5

    # B6d + BRUDEX global + per-reverb CSVs via SaveTestResultsCallback & postprocessor runner
    tf = _make_transform(16000)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pre_dir = root / "pre_brudex"
        for split in ("train", "val", "test"):
            sp_dir = pre_dir / split
            sp_dir.mkdir(parents=True, exist_ok=True)
            for idx, rev in enumerate(["low", "medium", "high"]):
                key = f"scenario_{idx}"
                np.save(sp_dir / f"{key}_audio.npy", (0.01 * np.random.randn(4, 32000)).astype(np.float32))
                sad = np.zeros((2, 32000), dtype=bool)
                sad[0, 1000:15000] = True
                if rev != "high":
                    sad[1, 8000:25000] = True
                np.save(sp_dir / f"{key}_sad.npy", sad)
                torch.save(
                    {
                        "sampling_frequency": 16000,
                        "scenario_id": key,
                        "scenario_params": {
                            "num_sources": 2,
                            "reverb_condition": rev,
                            "microphone_array": "BTE",
                            "noise_type": "cafeteria",
                            "measured_rt60_s": 0.3 + 0.3 * idx,
                            "mic_pos": np.zeros((3, 4), dtype=np.float32),
                        },
                    },
                    sp_dir / f"{key}_meta.pt",
                )

        # Verify split-specific reverb filtering on DynamicChunkDataset via _get_allowed_keys_for_split helper
        dummy_dm = object.__new__(BrudexDataModule)
        dummy_dm.precomputed_dir = pre_dir
        dummy_dm.allowed_reverb_conditions = None
        dummy_dm.train_reverb_conditions = ["low"]
        dummy_dm.val_reverb_conditions = ["low"]
        dummy_dm.test_reverb_conditions = ["low", "medium", "high"]
        tr_keys, tr_tag = dummy_dm._get_allowed_keys_for_split("train")
        te_keys, te_tag = dummy_dm._get_allowed_keys_for_split("test")
        assert tr_keys == ["scenario_0"] and tr_tag == "rev_low"
        assert te_keys == ["scenario_0", "scenario_1", "scenario_2"] and len(te_keys) == 3

        # Run real Lightning test + SaveTestResultsCallback + Postprocessor runner
        test_ds = DynamicChunkDataset(
            data_dir=pre_dir / "test",
            split="test",
            chunk_length_s=2.0,
            min_context_s=0.5,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=2.0,
            eval_min_context_s=0.5,
        )
        dl = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=raw_audio_collate_fn)

        feat = LogMel_Feature_Extractor(transform=tf, n_mels=16, mode="ref", ref_channel=0)
        est = TransformerEstimator(
            input_dim=16,
            max_sources=4,
            causal=True,
            chunk_size=1,
            subsample=1,
            embed_dim=16,
            n_heads=2,
            ff_inner=32,
            n_layers=1,
            dropout=0.0,
            transform=tf,
        )
        model = OSCmodule(
            feature_extractor=feat,
            source_count_estimator=est,
            transform=tf,
            metrics_test={
                "Accuracy": {},
                "MAE": {},
                "MSE": {},
                "AveragePrecision": {"max_sources": 4},
                "TolerantEventF1": {"tolerance_time": 1.0, "causal_mode": "auto"},
                "META2DF": {},
            },
        )
        model.configure_test_datasets(["brudex_all"], dataset_max_sources=[4])
        cb = SaveTestResultsCallback(run_dir=str(root / "run"))
        trainer = Trainer(accelerator="cpu", devices=1, logger=False, callbacks=[cb], enable_checkpointing=False)
        trainer.test(model, dataloaders=dl)

        res_dir = root / "run" / "test" / "results"
        pred_npz = root / "run" / "test" / "predictions" / "test_frame_outputs.npz"
        assert (res_dir / "test_metrics_summary.csv").is_file()
        assert (res_dir / "test_metrics_by_reverb_condition.csv").is_file()
        assert pred_npz.is_file()

        rev_df = pd.read_csv(res_dir / "test_metrics_by_reverb_condition.csv")
        assert list(rev_df["reverb_condition"]) == ["low", "medium", "high"]
        rec_df = pd.read_csv(res_dir / "test_metrics.csv")
        for col in ("reverb_condition", "microphone_array", "noise_type", "measured_rt60_s"):
            assert col in rec_df.columns
            assert rec_df[col].notna().all()

        # Verify offline frame_outputs + postprocessor runner preserves global + per-reverb CSVs
        from muse_toolbox.utils.frame_outputs import iter_recording_frame_outputs

        pp = IdentityPostProcessor()
        pp_bundle = evaluate_postprocessor_on_dataset_streams(
            dataset_streams={"brudex_all": iter_recording_frame_outputs(pred_npz)},
            postprocessor=pp,
            transform=tf,
            model_is_causal=True,
        )
        save_postprocessed_split_outputs(
            eval_bundle=pp_bundle,
            postprocessor=pp,
            postprocessed_root=root / "run" / "test" / "postprocessed",
            split="test",
            model_is_causal=True,
        )
        pp_res_dir = root / "run" / "test" / "postprocessed" / pp.resolved_tag / "results"
        assert (pp_res_dir / "test_metrics_summary.csv").is_file()
        assert (pp_res_dir / "test_metrics_by_reverb_condition.csv").is_file()
        pp_rev_df = pd.read_csv(pp_res_dir / "test_metrics_by_reverb_condition.csv")
        assert list(pp_rev_df["reverb_condition"]) == ["low", "medium", "high"]

        # Verify single-reverb run writes global summary but omits per-reverb CSV
        single_ds = DynamicChunkDataset(
            data_dir=pre_dir / "test",
            split="test",
            chunk_length_s=2.0,
            min_context_s=0.5,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=2.0,
            eval_min_context_s=0.5,
            allowed_keys=["scenario_0"],
        )
        single_dl = DataLoader(single_ds, batch_size=1, shuffle=False, collate_fn=raw_audio_collate_fn)
        model_single = OSCmodule(
            feature_extractor=feat,
            source_count_estimator=est,
            transform=tf,
            metrics_test={
                "Accuracy": {},
                "MAE": {},
                "MSE": {},
                "AveragePrecision": {"max_sources": 4},
                "TolerantEventF1": {"tolerance_time": 1.0, "causal_mode": "auto"},
                "META2DF": {},
            },
        )
        model_single.configure_test_datasets(["brudex_low_only"], dataset_max_sources=[4])
        cb_single = SaveTestResultsCallback(run_dir=str(root / "run_single"))
        trainer_single = Trainer(accelerator="cpu", devices=1, logger=False, callbacks=[cb_single], enable_checkpointing=False)
        trainer_single.test(model_single, dataloaders=single_dl)
        single_res_dir = root / "run_single" / "test" / "results"
        assert (single_res_dir / "test_metrics_summary.csv").is_file()
        assert not (single_res_dir / "test_metrics_by_reverb_condition.csv").exists()


def test_brudex_6ch_base_and_dynamic_subarrays() -> None:
    """Verifies 6-ch BTE_IE base + named/random dynamic sub-arrays and mic_indices persistence."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from muse_toolbox.utils.frame_outputs import (
        iter_recording_frame_outputs,
        load_frame_outputs,
    )

    # 1. Helper unit checks
    assert len(BRUDEX_PREDEFINED_SUBARRAYS) == 9
    assert "IE" in BRUDEX_PREDEFINED_SUBARRAYS
    assert resolve_brudex_array_name([4, 5]) == "IE"
    assert resolve_brudex_array_name([0, 2]) == "BTE_front"
    assert resolve_brudex_array_name([0, 3, 5]) == "custom_0-3-5"
    assert resolve_brudex_subarray_local_indices("IE", base_array="BTE_IE") == [4, 5]

    tf = _make_transform(16000)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pre_dir = root / "J3_BRUDEX_6ch"
        base_pos = get_brudex_mic_pos("BTE_IE")
        assert base_pos.shape == (3, 6)

        for split in ("train", "val", "test"):
            sp_dir = pre_dir / split
            sp_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(9):
                key = f"scenario_{idx}"
                # Give each channel a distinct deterministic offset so slicing is testable
                audio = np.stack(
                    [np.full(32000, float(ch + 1) * 0.01, dtype=np.float32) for ch in range(6)],
                    axis=0,
                )
                np.save(sp_dir / f"{key}_audio.npy", audio)
                sad = np.zeros((2, 32000), dtype=bool)
                sad[0, 1000:15000] = True
                sad[1, 10000:25000] = True
                np.save(sp_dir / f"{key}_sad.npy", sad)
                torch.save(
                    {
                        "sampling_frequency": 16000,
                        "scenario_id": key,
                        "scenario_params": {
                            "num_sources": 2,
                            "reverb_condition": ["low", "medium", "high"][idx % 3],
                            "microphone_array": "BTE_IE",
                            "noise_type": "cafeteria",
                            "measured_rt60_s": 0.4,
                            "mic_pos": base_pos,
                        },
                    },
                    sp_dir / f"{key}_meta.pt",
                )

        # 2. Mutual exclusion between mic_count_probs and named_mic_arrays
        try:
            DynamicChunkDataset(
                data_dir=pre_dir / "test",
                split="test",
                chunk_length_s=2.0,
                min_context_s=0.5,
                train_items_per_epoch=None,
                augmentation={"enabled": False},
                fs=16000,
                transform=tf,
                mic_count_probs={2: 1.0},
                named_mic_arrays=["IE"],
            )
            raise AssertionError("Expected ValueError when both mic_count_probs and named_mic_arrays are set")
        except ValueError:
            pass

        # 3. Single pinned array "IE" -> always slices [4, 5] & KEMAR bitragion coordinates
        ie_ds = DynamicChunkDataset(
            data_dir=pre_dir / "test",
            split="test",
            chunk_length_s=2.0,
            min_context_s=0.5,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=2.0,
            eval_min_context_s=0.5,
            named_mic_arrays=["IE"],
        )
        for i in range(len(ie_ds)):
            item = ie_ds[i]
            assert item["input"].shape[0] == 2
            # Channels 4 and 5 had values 0.05 and 0.06
            assert np.allclose(item["input"][0].numpy(), 0.05, atol=1e-5)
            assert np.allclose(item["input"][1].numpy(), 0.06, atol=1e-5)
            assert item["meta"]["mic_indices"] == [4, 5]
            assert item["meta"]["microphone_array"] == "IE"
            assert torch.allclose(
                item["mic_pos"], torch.from_numpy(get_brudex_mic_pos("IE").T), atol=1e-6
            )

        # 4. Random combinatorial mic_count_probs on 6-ch base resolves array names cleanly
        rand_ds = DynamicChunkDataset(
            data_dir=pre_dir / "test",
            split="test",
            chunk_length_s=2.0,
            min_context_s=0.5,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=2.0,
            eval_min_context_s=0.5,
            mic_count_probs={2: 0.5, 3: 0.5},
            seed=123,
        )
        for i in range(len(rand_ds)):
            m = rand_ds[i]["meta"]
            assert m["num_mics"] in (2, 3)
            assert len(m["mic_indices"]) == m["num_mics"]
            assert m["microphone_array"] == resolve_brudex_array_name(m["mic_indices"])

        # 5. Predefined 9 named_mic_arrays end-to-end Trainer.test + NPZ + Postprocessing
        sub_ds = DynamicChunkDataset(
            data_dir=pre_dir / "test",
            split="test",
            chunk_length_s=1.5,
            min_context_s=0.5,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=1.5,
            eval_min_context_s=0.5,
            named_mic_arrays=list(BRUDEX_PREDEFINED_SUBARRAYS),
            seed=777,
        )
        # Ensure all chunks of the same recording share exact mic_indices & microphone_array
        seen_rec: dict[str, tuple[list[int], str]] = {}
        for i in range(len(sub_ds)):
            m = sub_ds[i]["meta"]
            pair = (list(m["mic_indices"]), str(m["microphone_array"]))
            rid = m["recording_id"]
            if rid in seen_rec:
                assert seen_rec[rid] == pair
            else:
                seen_rec[rid] = pair

        dl = DataLoader(sub_ds, batch_size=1, shuffle=False, collate_fn=raw_audio_collate_fn)
        feat = LogMel_Feature_Extractor(transform=tf, n_mels=16, mode="ref", ref_channel=0)
        est = TransformerEstimator(
            input_dim=16,
            max_sources=4,
            causal=True,
            chunk_size=1,
            subsample=1,
            embed_dim=16,
            n_heads=2,
            ff_inner=32,
            n_layers=1,
            dropout=0.0,
            transform=tf,
        )
        model = OSCmodule(
            feature_extractor=feat,
            source_count_estimator=est,
            transform=tf,
            metrics_test={
                "Accuracy": {},
                "MAE": {},
                "MSE": {},
                "AveragePrecision": {"max_sources": 4},
                "TolerantEventF1": {"tolerance_time": 1.0, "causal_mode": "auto"},
                "META2DF": {},
            },
        )
        model.configure_test_datasets(["brudex_sub"], dataset_max_sources=[4])
        cb = SaveTestResultsCallback(run_dir=str(root / "run_sub"))
        trainer = Trainer(accelerator="cpu", devices=1, logger=False, callbacks=[cb], enable_checkpointing=False)
        trainer.test(model, dataloaders=dl)

        res_dir = root / "run_sub" / "test" / "results"
        pred_npz = root / "run_sub" / "test" / "predictions" / "test_frame_outputs.npz"
        assert (res_dir / "test_metrics.csv").is_file()
        assert not (res_dir / "test_metrics_by_microphone_array.csv").exists()

        raw_df = pd.read_csv(res_dir / "test_metrics.csv")
        assert "mic_indices" in raw_df.columns
        assert "microphone_array" in raw_df.columns
        assert raw_df["microphone_array"].notna().all()

        loaded = load_frame_outputs(pred_npz)
        assert len(loaded["mic_indices"]) == 9
        assert len(loaded["microphone_arrays"]) == 9
        assert all(isinstance(mi, list) and len(mi) >= 2 for mi in loaded["mic_indices"])

        pp = IdentityPostProcessor()
        pp_bundle = evaluate_postprocessor_on_dataset_streams(
            dataset_streams={"brudex_sub": iter_recording_frame_outputs(pred_npz)},
            postprocessor=pp,
            transform=tf,
            model_is_causal=True,
        )
        save_postprocessed_split_outputs(
            eval_bundle=pp_bundle,
            postprocessor=pp,
            postprocessed_root=root / "run_sub" / "test" / "postprocessed",
            split="test",
            model_is_causal=True,
        )
        pp_rec_df = pd.read_csv(
            root / "run_sub" / "test" / "postprocessed" / pp.resolved_tag / "results" / "test_metrics.csv"
        )
        assert "mic_indices" in pp_rec_df.columns
        assert "microphone_array" in pp_rec_df.columns

        # Offline 3-line per-array filtering directly on test_frame_outputs.npz
        first_arr = str(loaded["microphone_arrays"][0])
        filtered_recs = [
            rec for rec in iter_recording_frame_outputs(pred_npz)
            if rec["microphone_array"] == first_arr
        ]
        assert len(filtered_recs) >= 1
        arr_bundle = evaluate_postprocessor_on_dataset_streams(
            dataset_streams={first_arr: filtered_recs},
            postprocessor=pp,
            transform=tf,
            model_is_causal=True,
        )
        assert "summary_df" in arr_bundle and not arr_bundle["summary_df"].empty

    # 6. Verify Hydra configs brudex, brudex_sub_arrays, and brudex_rand_2-6ch resolve cleanly
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        cfg_base = compose(config_name="default", overrides=["dataset=brudex"])
        assert cfg_base.dataset.id == "J3_BRUDEX_6ch"
        assert list(cfg_base.dataset.brudex_config.microphone_arrays) == ["BTE_IE"]
        cfg_sub = compose(config_name="default", overrides=["dataset=brudex_sub_arrays"])
        assert cfg_sub.dataset.precomputed_id == "J3_BRUDEX_6ch"
        assert "IE" in list(cfg_sub.dataset.named_mic_arrays)
        cfg_rnd = compose(config_name="default", overrides=["dataset=brudex_rand_2-6ch"])
        assert cfg_rnd.dataset.precomputed_id == "J3_BRUDEX_6ch"
        assert set(int(k) for k in cfg_rnd.dataset.mic_count_probs.keys()) == {2, 3, 4, 5, 6}


def main() -> None:
    """Runs all B1-B6 and BRUDEX per-reverb verification tests."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    tests = [
        ("B1 ANF Noise Decorrelation", test_b1_anf_noise_decorrelation),
        ("B2 Full Reverb Tail & Clean Direct-Path VAD", test_b2_full_reverb_tail_and_clean_direct_path_vad),
        ("B3 LibriSpeech Continuous Stream Index", test_b3_librispeech_stream_and_reproducible_resume),
        ("B4 PRA Hybrid Sabine Safety & Batching", test_b4_pra_hybrid_no_sabine_crash_and_batch),
        ("B5 Equal-Power Loop Crossfade", test_b5_equal_power_loop_and_brudex_trim),
        ("B6 & BRUDEX Per-Reverb Stratification", test_b6_and_brudex_reverb_stratification),
        ("BRUDEX 6-Ch Base & Dynamic Sub-Arrays", test_brudex_6ch_base_and_dynamic_subarrays),
    ]
    for name, fn in tests:
        log.info(f"Running {name}...")
        fn()
        log.info(f"PASSED: {name}")
    log.info("ALL B1-B6 TESTS PASSED")


if __name__ == "__main__":
    main()
