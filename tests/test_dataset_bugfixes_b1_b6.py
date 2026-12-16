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
    """Verifies B5 equal-power crossfade preserves RMS and eliminates offset wrap clicks."""
    fs = 16000
    rng = torch.Generator().manual_seed(55)
    short_noise = torch.randn((3, int(10.0 * fs)), generator=rng)
    looped = loop_noise_equal_power(short_noise, target_samples=int(25.0 * fs), crossfade_samples=int(0.5 * fs), start_offset=0)
    assert looped.shape == (3, int(25.0 * fs))
    # Verify RMS inside crossfade region matches overall RMS within +/- 15%
    cf_rms = float(torch.sqrt(torch.mean(looped[:, int(9.0 * fs) : int(9.5 * fs)] ** 2)).item())
    full_rms = float(torch.sqrt(torch.mean(looped**2)).item())
    assert abs(cf_rms - full_rms) / full_rms < 0.15, f"Crossfade envelope dip/spike: cf={cf_rms:.4f}, full={full_rms:.4f}"

    # Verify smooth closed-ring looping across non-zero start offsets (catches roll-before-crossfade bug)
    ramp = torch.linspace(-1.0, 1.0, 4 * fs, dtype=torch.float32).unsqueeze(0)
    for off in (0, 1, 777, 2 * fs, 4 * fs - 1, None):
        ramp_loop = loop_noise_equal_power(
            ramp, target_samples=12 * fs, crossfade_samples=int(0.25 * fs), start_offset=off
        )
        max_jump = float(torch.diff(ramp_loop, dim=-1).abs().max().item())
        assert max_jump < 5e-3, f"Hard splice click detected at start_offset={off}: max_jump={max_jump:.4f}"

    # Verify non-wrapping slice when src_len >= target_samples and start_offset=None
    ramp_short = loop_noise_equal_power(
        ramp, target_samples=2 * fs, crossfade_samples=int(0.25 * fs), start_offset=None
    )
    assert float(torch.diff(ramp_short, dim=-1).abs().max().item()) < 5e-3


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
    from hydra.utils import instantiate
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


def test_post_audit_edge_cases_and_interactions() -> None:
    """Verifies noise-only mixing, SIR ID lookup, 1-ch sub-arrays, array geometry, DEMAND sorting, and config hygiene."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from muse_toolbox.data.databases.demand import DemandDatabase
    from muse_toolbox.data.simulation.microphone_array import MicrophoneArray
    from muse_toolbox.pipelines.source_counting_pipeline import resolve_test_datamodules

    tf = _make_transform(16000)

    # 1. Zero-source (noise-only) scenario & ID-keyed SIR mapping
    class _MixDummyGen(BaseScenarioGenerator):
        def _sample_scenario_parameters(self) -> dict[str, Any]:
            return {}

        def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
            return []

        def _construct_dataset(self) -> list[dict[str, Any]]:
            return []

    mix_gen = _MixDummyGen(
        id="edge_test",
        num_scenarios=0,
        transform=tf,
        sampling_frequency=16000,
        generation_config=ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=1.0,
            initial_noise_only_duration=0.1,
            snrs=10.0,
            source_power_range=10.0,
            time_between_events=0.2,
            fix_seglen=False,
            activations_only=False,
            remove_silence=False,
            neglect_silence4oracle_sa=0.2,
            bridge_clean_speech_gaps=0.1,
            vad_threshold2define_oracle=-30,
            vad_threshold2select_clean_speech=-30,
        ),
        source_dbs={},
        rir_db=None,
        noise_db=None,
        seed=123,
        acc_device=torch.device("cpu"),
    )
    noise_2ch = torch.randn((2, 16000), dtype=torch.float32) * 0.05
    noisy_only, cnt_only, vad_only, comp_only = mix_gen._mix_and_finalize_scenario(
        full_source_signals={},
        noise=noise_2ch,
        scenario_params={"signal_length": 1.0, "snr": 10.0, "sirs": [], "sources": []},
        precomputed_vads={},
    )
    assert noisy_only.shape == (2, 16000)
    assert torch.all(cnt_only == 0)
    assert "noise" in vad_only and "noise" in comp_only

    # Only s1 present when sirs=[-6.0, +6.0] -> s1 must receive +6.0 dB (not -6.0 dB)
    sig_s1 = torch.ones((2, 16000), dtype=torch.float32) * 0.01
    vad_s1 = torch.ones(16000, dtype=torch.bool)
    _, _, _, comp_s1 = mix_gen._mix_and_finalize_scenario(
        full_source_signals={"s1": sig_s1},
        noise=noise_2ch,
        scenario_params={
            "signal_length": 1.0,
            "snr": 10.0,
            "sirs": [-6.0, 6.0],
            "sources": [{"id": "s0"}, {"id": "s1"}],
        },
        precomputed_vads={"s1": vad_s1},
    )
    rms_s1 = float(torch.sqrt(torch.mean(comp_s1["s1"] ** 2)).item())
    expected_rms_s1 = 0.01 * (10.0 ** (6.0 / 20.0))
    assert abs(rms_s1 - expected_rms_s1) < 1e-4, f"SIR mismatch: got {rms_s1}, expected {expected_rms_s1}"

    # 2. single_channel_expansion=True respects named_mic_arrays=["IE"] (channels [4, 5])
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_pos = get_brudex_mic_pos("BTE_IE")
        for split in ("train", "val", "test"):
            sp_dir = root / split
            sp_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(2):
                key = f"sc_{idx}"
                audio = np.stack(
                    [np.full(24000, float(ch + 1) * 0.01, dtype=np.float32) for ch in range(6)],
                    axis=0,
                )
                np.save(sp_dir / f"{key}_audio.npy", audio)
                sad = np.zeros((1, 24000), dtype=bool)
                sad[0, 1000:12000] = True
                np.save(sp_dir / f"{key}_sad.npy", sad)
                torch.save(
                    {
                        "sampling_frequency": 16000,
                        "scenario_id": key,
                        "scenario_params": {
                            "num_sources": 1,
                            "reverb_condition": "low",
                            "microphone_array": "BTE_IE",
                            "noise_type": "babble",
                            "mic_pos": base_pos,
                        },
                    },
                    sp_dir / f"{key}_meta.pt",
                )
        for sp_name in ("train", "val", "test"):
            ds_1ch = DynamicChunkDataset(
                data_dir=root / sp_name,
                split=sp_name,
                chunk_length_s=1.0,
                min_context_s=0.2,
                train_items_per_epoch=4,
                augmentation={"enabled": False},
                fs=16000,
                transform=tf,
                eval_chunk_length_s=1.0,
                eval_min_context_s=0.2,
                named_mic_arrays=["IE"],
                single_channel_expansion=True,
                seed=77,
            )
            seen_chs: set[int] = set()
            seen_rec_ids: set[str] = set()
            for j in range(len(ds_1ch)):
                item = ds_1ch[j]
                assert item["input"].shape[0] == 1
                m = item["meta"]
                assert m["microphone_array"] == "IE"
                assert len(m["mic_indices"]) == 1
                assert m["mic_indices"][0] in (4, 5)
                seen_chs.add(int(m["mic_indices"][0]))
                seen_rec_ids.add(str(m["recording_id"]))
            if sp_name == "test":
                assert seen_chs == {4, 5}
                assert seen_rec_ids == {"sc_0_ch4", "sc_0_ch5", "sc_1_ch4", "sc_1_ch5"}

    # 3. Array geometries (circular AMI-matched + 20x20 cm square) & safe placement/source clearance
    random.seed(11)
    np.random.seed(11)
    circ = MicrophoneArray(num_mics=8, geometry="circle", distribution="regular", radius=0.10)
    circ_radii = np.linalg.norm(circ.local_locations, axis=0)
    assert np.allclose(circ_radii, 0.10, atol=1e-6)
    sq = MicrophoneArray(
        num_mics=8, geometry="square_area", distribution="random", max_distance=0.20, min_distance=0.02
    )
    assert np.all(np.abs(sq.local_locations[:2]) <= 0.10 + 1e-6)
    assert np.allclose(sq.local_locations[2], 0.0)
    # Inverted z wall-clearance (1.5 m on 2.5 m ceiling, fix_height=None) clamps safely inside room
    placed_sq = sq.place(
        [4.0, 4.0, 2.5], min_dist_from_walls=1.5, restrict_rot_2_xy_plane=False, fix_height=None
    )
    assert placed_sq.shape == (3, 8)
    assert np.all(placed_sq >= 0.0) and np.all(placed_sq <= np.array([[4.0], [4.0], [2.5]]))

    # Verify PraAnfScenarioGeneratorDataset enforces per-microphone min clearance
    with tempfile.TemporaryDirectory() as td:
        gen_pra = object.__new__(PraAnfScenarioGeneratorDataset)
        gen_pra.pra_anf_config = PraAnfConfig(
            room_dims=[[5.0, 5.0], [5.0, 5.0], [2.5, 2.5]],
            rt60s=0.3,
            microphone_arrays=[
                {
                    "num_mics": 2,
                    "geometry": "line",
                    "distribution": "regular",
                    "max_distance": 1.6,
                    "min_distance": 0.1,
                    "rotation": "fixed",
                    "restrict_rot_2_xy_plane": True,
                    "fix_height": 1.25,
                }
            ],
            mic_array_min_distance=0.5,
            mic_array_position=[[2.5], [2.5], [1.25]],
            sources_min_distance=0.5,
            min_doa_between_sources=0.0,
            fix_source_heights=1.25,
        )
        gen_pra.config = ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=2.0,
            initial_noise_only_duration=0.2,
            snrs=10.0,
            source_power_range=4.0,
            time_between_events=0.5,
            fix_seglen=False,
            activations_only=False,
            remove_silence=False,
            neglect_silence4oracle_sa=0.2,
            bridge_clean_speech_gaps=0.1,
            vad_threshold2define_oracle=-30,
            vad_threshold2select_clean_speech=-30,
        )
        gen_pra.available_speaker_keys = ["s0", "s1", "s2", "s3"]
        gen_pra.id = "pra_val"
        gen_pra.noise_db = AnfNoiseDB(
            root_dir=td,
            noise_source_db=type("_D", (), {"noise_files_per_split": {"val": [Path(td) / "n.wav"]}})(),
            sampling_frequency=16000,
        )
        sp = gen_pra._sample_scenario_parameters()
        m_pos = np.asarray(sp["mic_pos"])
        for s_pos in sp["source_positions"]:
            d_mics = np.linalg.norm(m_pos - np.asarray(s_pos)[:, None], axis=0)
            assert float(np.min(d_mics)) >= 0.5 - 1e-6

    # 4. Deterministic DEMAND file order & non-mutated config dicts + resolve_test_datamodules
    with tempfile.TemporaryDirectory() as td:
        dm_root = Path(td)
        env_dir = dm_root / "demand" / "Sr16k" / "TBUS"
        env_dir.mkdir(parents=True)
        for fname in ("ch09.wav", "ch01.wav", "ch03.wav"):
            sf.write(env_dir / fname, np.zeros(1600, dtype=np.float32), 16000)
        ddb = DemandDatabase(root_dir=dm_root, sampling_rate=16000, train_envs=["TBUS"])
        ddb.prepare_data()
        names = [p.name for p in ddb.noise_files_per_split["train"]]
        assert names == ["ch01.wav", "ch03.wav", "ch09.wav"]

        # Reusing raw dict across multiple PraAnfDataModule & BrudexDataModule instantiations must not fail
        from muse_toolbox.data.datamodules.PRA_ANF import PraAnfDataModule

        shared_speech_cfg = {"Librispeech": {"class": "LibrispeechDatabase"}}
        shared_noise_cfg = {"Demand": {"class": "DemandDatabase"}}
        for _ in range(2):
            _ = PraAnfDataModule(
                id="test_nonmut_p",
                data_dir=dm_root,
                batch_size=2,
                num_workers=0,
                num_scenarios=[0, 0, 0],
                transform=tf,
                sampling_frequency=16000,
                generation_config=gen_pra.config,
                pra_anf_config=PraAnfConfig(),
                clean_speech_databases=shared_speech_cfg,
                noise_databases=shared_noise_cfg,
                seed=7,
                reset=False,
                acc_device=torch.device("cpu"),
                chunk_length_s=2.0,
                min_context_s=0.5,
                train_items_per_epoch=1,
                augmentation={"enabled": False},
            )
            _ = BrudexDataModule(
                id="test_nonmut_b",
                data_dir=dm_root,
                transform=tf,
                batch_size=2,
                num_workers=0,
                num_scenarios=[0, 0, 0],
                sampling_frequency=16000,
                generation_config=gen_pra.config,
                brudex_config=BrudexConfig(
                    reverb_conditions=["low"],
                    microphone_arrays=["BTE_IE"],
                    noise_types=(["babble"], ["babble"], ["cafeteria"]),
                    doas=([-90], [-90], [0]),
                ),
                clean_speech_databases=shared_speech_cfg,
                seed=7,
                reset=False,
                acc_device=torch.device("cpu"),
                chunk_length_s=2.0,
                min_context_s=0.5,
                train_items_per_epoch=1,
                augmentation={"enabled": False},
            )
            assert shared_speech_cfg["Librispeech"]["class"] == "LibrispeechDatabase"
            assert shared_noise_cfg["Demand"]["class"] == "DemandDatabase"

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose(
            config_name="default",
            overrides=["dataset=ami", "test_datasets=[brudex_sub_arrays]"],
        )
        resolved = resolve_test_datamodules(cfg, primary_datamodule=None, single_channel_expansion=True)
        assert len(resolved) == 1
        assert getattr(resolved[0][1], "include_sad_tensors", True) is False


def test_phase1_configs_gaussian_sir_and_brudex_3d_coords() -> None:
    """Verifies Phase 1 dataset configs, Cornell-style Gaussian SIR, and exact 3D BRUDEX coords."""
    import random as py_random
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from muse_toolbox.data.databases.brudex_dbs import (
        BRUDEX_CHANNEL_COORDS_M,
        get_brudex_mic_pos,
    )
    from muse_toolbox.data.datamodules.PRA_ANF import (
        PraAnfConfig,
        PraAnfScenarioGeneratorDataset,
    )
    from muse_toolbox.data.simulation.base_scenario_generator import (
        ScenarioGenerationConfig,
    )
    from muse_toolbox.utils import STFTtransform

    # 1. Exact 3D BRUDEX coordinates (KEMAR 45 BM + Oldenburg BTE shells + IE + E1..E36)
    coords = get_brudex_mic_pos("BTE_IE")
    assert coords.shape == (3, 6)
    # In-ear (H5, H6): z = 0, y = 0, x = +-71.5 mm (143 mm bitragion breadth)
    assert np.allclose(coords[:, 4], [-0.0715, 0.0, 0.0], atol=1e-6)
    assert np.allclose(coords[:, 5], [0.0715, 0.0, 0.0], atol=1e-6)
    # BTE front (H1, H3): aligned with ear canal y=0, elevated +25.0 mm above inter-aural axis
    assert np.allclose(coords[:, 0], [-0.0800, 0.0, 0.0250], atol=1e-6)
    assert np.allclose(coords[:, 2], [0.0800, 0.0, 0.0250], atol=1e-6)
    # BTE rear (H2, H4): 15.2 mm posterior, 4.7 mm below front (+20.3 mm above inter-aural axis)
    assert np.allclose(coords[:, 1], [-0.0800, -0.0152, 0.0203], atol=1e-6)
    assert np.allclose(coords[:, 3], [0.0800, -0.0152, 0.0203], atol=1e-6)
    bte_fr_dist = float(np.linalg.norm(coords[:, 0] - coords[:, 1]))
    assert 0.0155 < bte_fr_dist < 0.0163, f"Unexpected BTE front-rear 3D spacing: {bte_fr_dist}"
    assert np.allclose(BRUDEX_CHANNEL_COORDS_M[2, 6:], 0.0, atol=1e-6)

    # 2. Clamped zero-centered Gaussian SIR sampling + uniform legacy fallback
    gen = object.__new__(PraAnfScenarioGeneratorDataset)
    gen.config = ScenarioGenerationConfig(
        max_sources=4,
        signal_lengths=60.0,
        initial_noise_only_duration={"min": 0.5, "max": 3.0},
        snrs={"min": 5.0, "max": 25.0},
        source_power_range=20.0,
        sir_std=4.0,
        sir_zero_mean=True,
        time_between_events={"min": 0.05, "max": 10.0},
        fix_seglen=False,
        activations_only=False,
        remove_silence=False,
        neglect_silence4oracle_sa=0.25,
        bridge_clean_speech_gaps=0.25,
        vad_threshold2define_oracle=-30.0,
        vad_threshold2select_clean_speech=-30.0,
    )
    assert gen._sample_source_sirs(0) == []
    assert gen._sample_source_sirs(1) == [0.0]

    py_random.seed(1234)
    all_sirs: list[float] = []
    pairwise_diffs: list[float] = []
    for _ in range(2000):
        sirs = gen._sample_source_sirs(4)
        assert len(sirs) == 4
        assert all(-10.0 <= s <= 10.0 for s in sirs)
        if max(abs(s) for s in sirs) < 9.999:
            assert abs(sum(sirs) / 4.0) < 1e-9
        all_sirs.extend(sirs)
        pairwise_diffs.append(sirs[0] - sirs[1])
    assert 2.8 < float(np.std(all_sirs)) < 4.2
    assert 4.8 < float(np.std(pairwise_diffs)) < 6.2

    # Uniform legacy fallback when sir_std is None
    gen.config.sir_std = None
    gen.config.source_power_range = 10.0
    unif = [v for _ in range(500) for v in gen._sample_source_sirs(4)]
    assert all(-5.0 <= v <= 5.0 for v in unif)

    # Validation guard on invalid sir_std
    gen.config.sir_std = 0.0
    try:
        gen._sample_source_sirs(2)
        raise AssertionError("Expected ValueError for sir_std=0.0")
    except ValueError:
        pass

    # 3. Full Hydra composition check for all 8 dataset configs + legacy Cornell baselines
    expected_datasets = (
        "pra_anf_circ_8ch",
        "pra_anf_rand_10ch",
        "pra_anf_rand_2-10ch",
        "brudex",
        "brudex_rand_2-6ch",
        "brudex_sub_arrays",
        "ami_8ch",
        "ami",
    )
    for ds_name in expected_datasets:
        GlobalHydra.instance().clear()
        with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"), version_base=None
        ):
            cfg = compose(config_name="default", overrides=[f"dataset={ds_name}"])
        assert cfg.dataset.chunk_length_s == 7.0
        assert cfg.dataset.min_context_s == 2.0
        assert cfg.dataset.eval_chunk_length_s == 7.0
        assert cfg.dataset.eval_min_context_s == 2.0
        if ds_name == "ami_8ch":
            assert cfg.dataset.only_8ch_circular is True
            assert cfg.dataset.id == "ami"
        elif ds_name == "ami":
            assert cfg.dataset.only_8ch_circular is False
        elif ds_name.startswith("pra_anf") or ds_name.startswith("brudex"):
            assert list(cfg.dataset.num_scenarios) == [4200, 300, 300]
            gc = cfg.dataset.generation_config
            assert float(gc.signal_lengths) == 120.0
            assert float(gc.snrs.min) == 5.0 and float(gc.snrs.max) == 25.0
            assert float(gc.source_power_range) == 20.0
            assert float(gc.sir_std) == 4.0
            assert bool(gc.sir_zero_mean) is True
            assert bool(gc.remove_silence) is True
            assert float(gc.clean_speech_collar_s) == 0.05
            assert float(gc.clean_speech_crossfade_s) == 0.01
            assert str(gc.activity_mode) == "conversational"
            assert float(gc.episode_duration.min) == 15.0
            assert float(gc.episode_duration.max) == 30.0
            assert float(gc.turn_duration_median.min) == 2.5
            assert float(gc.turn_duration_median.max) == 15.0
            assert float(gc.neglect_silence4oracle_sa) == 0.25
            inst_gc = instantiate(gc)
            assert str(inst_gc.activity_mode) == "conversational"

    # Verify Rand10 3D room placement with new bounds & 15 deg min DOA succeeds reliably
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "configs"), version_base=None
    ):
        cfg_r10 = compose(config_name="default", overrides=["dataset=pra_anf_rand_10ch"])
    pra_cfg = PraAnfConfig(
        room_dims=[dict(d) for d in cfg_r10.dataset.pra_anf_config.room_dims],
        rt60s=dict(cfg_r10.dataset.pra_anf_config.rt60s),
        microphone_arrays=[dict(m) for m in cfg_r10.dataset.pra_anf_config.microphone_arrays],
        mic_array_min_distance=float(cfg_r10.dataset.pra_anf_config.mic_array_min_distance),
        sources_min_distance=float(cfg_r10.dataset.pra_anf_config.sources_min_distance),
        min_doa_between_sources=float(cfg_r10.dataset.pra_anf_config.min_doa_between_sources),
        mic_array_position=None,
        fix_source_heights=dict(cfg_r10.dataset.pra_anf_config.fix_source_heights),
    )

    class _DummyNoiseSourceDB:
        noise_files_per_split = {"train": ["dummy.wav"]}

    class _DummyNoiseDB:
        noise_source_db = _DummyNoiseSourceDB()

    gen_r10 = object.__new__(PraAnfScenarioGeneratorDataset)
    gen_r10.id = "pra_r10_train"
    gen_r10.pra_anf_config = pra_cfg
    gen_r10.noise_db = _DummyNoiseDB()
    gen_r10.transform = STFTtransform(frame_length=0.025, frame_shift=0.010, sampling_frequency=16000)
    gen_r10.available_speaker_keys = ["s1", "s2", "s3", "s4"]
    gen_r10.config = ScenarioGenerationConfig(
        max_sources=4,
        signal_lengths=60.0,
        initial_noise_only_duration={"min": 0.5, "max": 3.0},
        snrs={"min": 5.0, "max": 25.0},
        source_power_range=20.0,
        sir_std=4.0,
        sir_zero_mean=True,
        time_between_events={"min": 0.05, "max": 10.0},
        fix_seglen=False,
        activations_only=False,
        remove_silence=False,
        neglect_silence4oracle_sa=0.25,
        bridge_clean_speech_gaps=0.25,
        vad_threshold2define_oracle=-30.0,
        vad_threshold2select_clean_speech=-30.0,
    )
    py_random.seed(42)
    np.random.seed(42)
    z_mics: list[float] = []
    z_srcs: list[float] = []
    for _ in range(25):
        p = gen_r10._sample_scenario_parameters()
        mic_pos = np.asarray(p["mic_pos"], dtype=np.float64)
        room = np.asarray(p["room_dims"], dtype=np.float64)
        assert mic_pos.shape == (3, 10)
        assert np.all(mic_pos[0] >= 0.5 - 1e-6) and np.all(mic_pos[0] <= room[0] - 0.5 + 1e-6)
        assert np.all(mic_pos[1] >= 0.5 - 1e-6) and np.all(mic_pos[1] <= room[1] - 0.5 + 1e-6)
        assert np.allclose(mic_pos[2], mic_pos[2, 0], atol=1e-6)
        assert 0.70 - 1e-6 <= mic_pos[2, 0] <= 2.20 + 1e-6
        z_mics.append(float(mic_pos[2, 0]))
        for sp in p["source_positions"]:
            assert 1.10 - 1e-6 <= sp[2] <= 1.80 + 1e-6
            z_srcs.append(float(sp[2]))
            assert float(np.min(np.linalg.norm(mic_pos - np.asarray(sp)[:, None], axis=0))) >= 0.5 - 1e-6
    assert max(z_mics) - min(z_mics) > 0.5
    assert max(z_srcs) - min(z_srcs) > 0.3

    # Verify legacy non-causal & causal Cornell baseline experiment bases still pin their chunking
    from omegaconf import OmegaConf

    nc_base = OmegaConf.load(
        PROJECT_ROOT / "experiments/source_counting/journal3_transformer/cornells_baselines/_base.yaml"
    )
    assert float(nc_base.dataset.chunk_length_s) == 5.0
    assert float(nc_base.dataset.min_context_s) == 2.5
    assert float(nc_base.dataset.eval_chunk_length_s) == 3.0
    assert float(nc_base.dataset.eval_min_context_s) == 1.5
    c_base = OmegaConf.load(
        PROJECT_ROOT / "experiments/source_counting/journal3_transformer/cornells_baselines_causalized/_base.yaml"
    )
    assert float(c_base.dataset.chunk_length_s) == 7.0
    assert float(c_base.dataset.min_context_s) == 2.0
    assert float(c_base.dataset.eval_chunk_length_s) == 7.0
    assert float(c_base.dataset.eval_min_context_s) == 2.0


def test_stratified_reverb_and_eval_mic_quotas() -> None:
    """Verifies stratified BRUDEX reverbs and deterministic +-1 eval mic/sub-array quotas."""
    from collections import Counter
    from muse_toolbox.data.databases.brudex_dbs import BRUDEX_PREDEFINED_SUBARRAYS, get_brudex_mic_pos
    from muse_toolbox.data.datamodules.brudex import BrudexConfig, BrudexScenarioGeneratorDataset
    from muse_toolbox.data.simulation.base_scenario_generator import ScenarioGenerationConfig
    from muse_toolbox.utils import STFTtransform

    tf = STFTtransform(frame_length=0.025, frame_shift=0.010, sampling_frequency=16000)

    # 1. BrudexScenarioGeneratorDataset deterministic stratified reverb & noise schedule
    def _make_brudex_sched_gen(split_id: str, n_scen: int, noises: tuple[list[str], list[str], list[str]], seed: int = 777) -> BrudexScenarioGeneratorDataset:
        gen = object.__new__(BrudexScenarioGeneratorDataset)
        gen.id = split_id
        gen.num_scenarios = n_scen
        gen.seed = seed
        gen.transform = tf
        gen.sampling_frequency = 16000
        gen.rir_db = object()
        gen.available_speaker_keys = ["s1", "s2", "s3", "s4"]
        gen.config = ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=60.0,
            initial_noise_only_duration={"min": 0.5, "max": 3.0},
            snrs={"min": 5.0, "max": 25.0},
            source_power_range=20.0,
            sir_std=4.0,
            sir_zero_mean=True,
            time_between_events={"min": 0.05, "max": 10.0},
            fix_seglen=False,
            activations_only=False,
            remove_silence=False,
            neglect_silence4oracle_sa=0.25,
            bridge_clean_speech_gaps=0.25,
            vad_threshold2define_oracle=-30.0,
            vad_threshold2select_clean_speech=-30.0,
        )
        gen.brudex_config = BrudexConfig(
            reverb_conditions=["low", "medium", "high"],
            microphone_arrays=["BTE_IE"],
            noise_types=noises,
            doas=([-90, 90, 0, 180], [-90, 90, 0, 180], [0, 30, -60, 120]),
        )
        gen.train_reverb_conditions = ["low", "medium", "high"]
        gen.val_reverb_conditions = ["low", "medium", "high"]
        gen.test_reverb_conditions = ["low", "medium", "high"]
        gen.train_noise_types, gen.val_noise_types, gen.test_noise_types = noises
        gen.train_doas, gen.val_doas, gen.test_doas = gen.brudex_config.doas
        return gen

    noises_spec = (["babble", "white"], ["babble"], ["cafeteria"])
    g1 = _make_brudex_sched_gen("J3_BRUDEX_6ch_train", 60, noises_spec, seed=777)
    s1 = g1._build_stratified_condition_schedule()
    s1_repeat = g1._build_stratified_condition_schedule()
    assert s1 == s1_repeat and len(s1) == 60
    assert Counter(r for r, _, _ in s1) == {"low": 20, "medium": 20, "high": 20}
    assert Counter((r, nt) for r, _, nt in s1) == {
        ("low", "babble"): 10,
        ("low", "white"): 10,
        ("medium", "babble"): 10,
        ("medium", "white"): 10,
        ("high", "babble"): 10,
        ("high", "white"): 10,
    }
    assert len({r for r, _, _ in s1[:20]}) > 1  # Shuffled across scenario indices

    g_odd = _make_brudex_sched_gen("J3_BRUDEX_6ch_test", 23, noises_spec, seed=777)
    s_odd = g_odd._build_stratified_condition_schedule()
    rev_counts_odd = Counter(r for r, _, _ in s_odd)
    assert sum(rev_counts_odd.values()) == 23
    assert max(rev_counts_odd.values()) - min(rev_counts_odd.values()) <= 1

    # Helper to instantiate a fast DynamicChunkDataset mock on disk via memmap-backed minimal files
    # To create 600 recordings in < 0.2 s, write 1 tiny audio/sad template & copy metadata?
    # Note: _init_mmaps loads files cleanly for 1-chunk recordings in ~0.2 s when files exist.
    def _build_eval_ds(
        root: Path,
        split: str,
        reverbs: list[str],
        n_mics: int,
        mic_count_probs: dict[int, float] | None = None,
        named_mic_arrays: list[str] | None = None,
        single_channel_expansion: bool = False,
        seed: int = 777,
        n_chunks_per_rec: int = 1,
    ) -> DynamicChunkDataset:
        sp_dir = root / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        n_samp = 1600 if n_chunks_per_rec == 1 else 3200
        aud = np.zeros((n_mics, n_samp), dtype=np.float32)
        sad = np.zeros((1, n_samp), dtype=bool)
        mic_pos = (
            get_brudex_mic_pos("BTE_IE")
            if n_mics == 6
            else np.zeros((3, n_mics), dtype=np.float32)
        )
        for idx, rev in enumerate(reverbs):
            key = f"sc_{idx:04d}"
            np.save(sp_dir / f"{key}_audio.npy", aud)
            np.save(sp_dir / f"{key}_sad.npy", sad)
            sp_dict: dict[str, Any] = {
                "num_sources": 1,
                "mic_pos": mic_pos,
            }
            if rev:
                sp_dict["reverb_condition"] = rev
                sp_dict["microphone_array"] = "BTE_IE"
            torch.save(
                {
                    "meeting_id": key,
                    "array_id": "Array1",
                    "sampling_frequency": 16000,
                    "scenario_params": sp_dict,
                },
                sp_dir / f"{key}_meta.pt",
            )
        return DynamicChunkDataset(
            data_dir=sp_dir,
            split=split,
            chunk_length_s=0.1,
            min_context_s=0.0,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=0.1,
            eval_min_context_s=0.0,
            mic_count_probs=mic_count_probs,
            named_mic_arrays=named_mic_arrays,
            single_channel_expansion=single_channel_expansion,
            seed=seed,
        )

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)

        # 2. Rand2-10 test stratification on 600 scenarios (M in {2..10})
        probs_2_10 = {m: 1.0 / 9.0 for m in range(2, 11)}
        ds_r210 = _build_eval_ds(
            tmp_root / "rand2_10",
            split="test",
            reverbs=[""] * 600,
            n_mics=10,
            mic_count_probs=probs_2_10,
            n_chunks_per_rec=2,
        )
        ds_r210_rep = DynamicChunkDataset(
            data_dir=tmp_root / "rand2_10" / "test",
            split="test",
            chunk_length_s=0.1,
            min_context_s=0.0,
            train_items_per_epoch=None,
            augmentation={"enabled": False},
            fs=16000,
            transform=tf,
            eval_chunk_length_s=0.1,
            eval_min_context_s=0.0,
            mic_count_probs=probs_2_10,
            seed=777,
        )
        assert ds_r210._eval_mic_assignments == ds_r210_rep._eval_mic_assignments
        m_counts_r210 = Counter(
            len(idxs) for idxs, _ in ds_r210._eval_mic_assignments.values()
        )
        assert set(m_counts_r210.keys()) == set(range(2, 11))
        assert sum(m_counts_r210.values()) == 600
        assert max(m_counts_r210.values()) - min(m_counts_r210.values()) <= 1
        assert min(m_counts_r210.values()) == 66 and max(m_counts_r210.values()) == 67
        # Multiple chunks of the same recording share exact mic_indices
        for chunk_idx in range(0, 20, 2):
            m0 = ds_r210[chunk_idx]["meta"]
            m1 = ds_r210[chunk_idx + 1]["meta"]
            assert m0["recording_id"] == m1["recording_id"]
            assert m0["mic_indices"] == m1["mic_indices"]
        # Specific M=2 subsets vary across recordings (not always [0, 1])
        m2_subsets = {
            tuple(idxs)
            for idxs, _ in ds_r210._eval_mic_assignments.values()
            if len(idxs) == 2
        }
        assert len(m2_subsets) > 5

        # 3. BRUDEX2-6 exact 600 scenarios -> 40 per (reverb, M) cell & 120 per M
        revs_600 = [r for r, _, _ in _make_brudex_sched_gen("J3_BRUDEX_6ch_val", 600, noises_spec)._build_stratified_condition_schedule()]
        probs_2_6 = {m: 0.2 for m in range(2, 7)}
        ds_b26 = _build_eval_ds(
            tmp_root / "brudex2_6",
            split="val",
            reverbs=revs_600,
            n_mics=6,
            mic_count_probs=probs_2_6,
        )
        global_b26 = Counter(len(idxs) for idxs, _ in ds_b26._eval_mic_assignments.values())
        assert global_b26 == {2: 120, 3: 120, 4: 120, 5: 120, 6: 120}
        cells_b26 = Counter(
            (revs_600[int(k.split("_")[1])], len(idxs))
            for k, (idxs, _) in ds_b26._eval_mic_assignments.items()
        )
        assert len(cells_b26) == 15
        assert all(cnt == 40 for cnt in cells_b26.values())

        # Non-divisible joint stress test across tricky counts N in (4, 14, 15, 16, 23, 37)
        for n_test in (4, 14, 15, 16, 23, 37):
            revs_n = [
                r
                for r, _, _ in _make_brudex_sched_gen(
                    "J3_BRUDEX_6ch_test", n_test, noises_spec, seed=100 + n_test
                )._build_stratified_condition_schedule()
            ]
            ds_n = _build_eval_ds(
                tmp_root / f"stress_{n_test}",
                split="test",
                reverbs=revs_n,
                n_mics=6,
                mic_count_probs=probs_2_6,
                seed=100 + n_test,
            )
            r_tot = Counter(revs_n)
            m_tot = Counter(len(idxs) for idxs, _ in ds_n._eval_mic_assignments.values())
            c_tot = Counter(
                (revs_n[int(k.split("_")[1])], len(idxs))
                for k, (idxs, _) in ds_n._eval_mic_assignments.items()
            )
            assert max(r_tot.values()) - min(r_tot.values()) <= 1
            m_vals = [m_tot.get(m, 0) for m in range(2, 7)]
            assert max(m_vals) - min(m_vals) <= 1, f"Global spread >1 at N={n_test}: {m_tot}"
            all_cells = [
                c_tot.get((rv, m), 0)
                for rv in ("low", "medium", "high")
                for m in range(2, 7)
            ]
            assert max(all_cells) - min(all_cells) <= 1, (
                f"Joint (reverb, M) spread >1 at N={n_test}: {c_tot}"
            )

        # 4. brudex_sub_arrays named_mic_arrays (9 arrays across 600 scenarios & 3 reverbs)
        ds_sub = _build_eval_ds(
            tmp_root / "brudex_sub",
            split="test",
            reverbs=revs_600,
            n_mics=6,
            named_mic_arrays=list(BRUDEX_PREDEFINED_SUBARRAYS),
        )
        sub_global = Counter(arr for _, arr in ds_sub._eval_mic_assignments.values())
        assert set(sub_global.keys()) == set(BRUDEX_PREDEFINED_SUBARRAYS)
        assert max(sub_global.values()) - min(sub_global.values()) <= 1
        assert min(sub_global.values()) == 66 and max(sub_global.values()) == 67
        sub_cells = Counter(
            (revs_600[int(k.split("_")[1])], arr)
            for k, (_, arr) in ds_sub._eval_mic_assignments.items()
        )
        assert len(sub_cells) == 27
        assert max(sub_cells.values()) - min(sub_cells.values()) <= 1

        # 5. Weighted (non-uniform) mic_count_probs obeys exact proportional rounding
        ds_weighted = _build_eval_ds(
            tmp_root / "weighted",
            split="test",
            reverbs=[""] * 100,
            n_mics=6,
            mic_count_probs={2: 0.5, 4: 0.3, 6: 0.2},
        )
        w_counts = Counter(len(idxs) for idxs, _ in ds_weighted._eval_mic_assignments.values())
        assert w_counts == {2: 50, 4: 30, 6: 20}


def test_p2_1a_close_short_gaps_and_collar_silence_compression() -> None:
    """Verifies O(N) edge-safe gap closing and collar-protected clean silence compression."""
    import math
    import soundfile as sf
    from muse_toolbox.data.databases.librispeech import LibrispeechDatabase
    from muse_toolbox.utils import close_short_gaps_1d, compress_clean_silences, vad_opt_fast_gen

    fs = 16000

    # 1. close_short_gaps_1d preserves active runs right at signal boundaries (zero edge erosion)
    raw_mask = torch.zeros(1000, dtype=torch.bool)
    raw_mask[:20] = True
    raw_mask[50:80] = True
    raw_mask[400:430] = True
    raw_mask[-15:] = True
    closed = close_short_gaps_1d(raw_mask, min_gap_samples=100)
    assert bool(torch.all(closed[:80]).item())
    assert not bool(torch.any(closed[80:400]).item())
    assert bool(torch.all(closed[-15:]).item())

    # vad_opt_fast_gen must also preserve edge energy without eroding boundaries
    edge_sig = torch.zeros((1, 1, fs), dtype=torch.float32)
    t_edge = torch.arange(fs, dtype=torch.float32) / fs
    tone = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t_edge)
    edge_sig[0, 0, :320] = tone[:320]
    edge_sig[0, 0, 500:900] = tone[500:900]
    edge_vad = vad_opt_fast_gen(edge_sig, fs=float(fs), thr=-30.0, min_on=0.25, mode="highpass")
    assert bool(edge_vad[0, 0, 200].item())
    assert bool(edge_vad[0, 0, 350].item())  # 180-sample gap bridged cleanly

    # 2. compress_clean_silences preserves micro-pauses, excises long dead air, respects ref_peak
    def _sine(dur_s: float, freq: float = 440.0, amp: float = 0.6) -> torch.Tensor:
        n = int(round(dur_s * fs))
        tt = torch.arange(n, dtype=torch.float32) / fs
        fade = min(int(0.01 * fs), n // 4)
        w = amp * torch.sin(2.0 * math.pi * freq * tt)
        if fade > 1:
            ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, fade)))
            w[:fade] *= ramp
            w[-fade:] *= 1.0 - ramp
        return w

    speech_demo = torch.cat(
        [
            torch.zeros(int(0.8 * fs)),      # leading dead air
            _sine(0.9, 440.0),               # burst 1
            torch.zeros(int(0.08 * fs)),     # 80 ms breath micro-pause (<= 2*50ms collar -> kept)
            _sine(0.9, 520.0),               # burst 2
            torch.zeros(int(1.20 * fs)),     # 1.2 s dead-air pause (> 2*50ms -> compressed)
            _sine(0.9, 660.0),               # burst 3
            torch.zeros(int(0.8 * fs)),      # trailing dead air
        ],
        dim=0,
    )
    comp = compress_clean_silences(
        speech_demo, fs=float(fs), thr_db=-30.0, collar_s=0.05, crossfade_s=0.01
    )
    assert int(round(2.7 * fs)) <= int(comp.numel()) <= int(round(3.2 * fs))
    # Under 0.25 s oracle gap closing, compressed speech must have zero internal dropouts
    pk = torch.quantile(torch.abs(comp), 0.999)
    comp_vad = (comp.pow(2) / (pk.pow(2) + 1e-16)) >= (10.0 ** (-30.0 / 10.0))
    oracle_comp = close_short_gaps_1d(comp_vad, int(round(0.25 * fs)))
    pad_m = torch.nn.functional.pad(oracle_comp.to(torch.int8), (1, 1), value=0)
    assert int(torch.sum((pad_m[1:] - pad_m[:-1]) == 1).item()) == 1

    # Pure quiet tail slice with external loud ref_peak must return empty (no noise boost)
    quiet_tail = 1e-3 * _sine(0.5, 440.0, amp=1.0)
    assert int(compress_clean_silences(quiet_tail, fs=float(fs), ref_peak=0.6).numel()) == 0

    # 3. LibrispeechDatabase.load_speaker_stream_slice(..., remove_silence=True) + intra_offset guard
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        utt_dir = root / "librispeech" / "dev-clean" / "84" / "121123"
        utt_dir.mkdir(parents=True)
        utt_audio = torch.cat(
            [
                _sine(1.0, 440.0),
                torch.zeros(int(1.5 * fs)),
                _sine(1.0, 660.0),
                1e-4 * _sine(1.5, 220.0, amp=1.0),  # trailing quiet room tone [3.5s .. 5.0s]
            ],
            dim=0,
        )
        sf.write(str(utt_dir / "84-121123-0000.flac"), utt_audio.numpy(), fs)
        db = LibrispeechDatabase(root_dir=root, signal_lengths=2.0, splits=["dev-clean"])
        db.prepare_data()

        # Starting inside trailing quiet room tone (4.2 s) must skip tail and wrap to active 440 Hz burst
        sliced = db.load_speaker_stream_slice(
            split="val",
            speaker_id="84",
            start_frame=int(4.2 * fs),
            required_samples=int(1.8 * fs),
            target_fs=fs,
            remove_silence=True,
            clean_speech_collar_s=0.05,
            clean_speech_crossfade_s=0.01,
        )
        assert sliced.shape == (int(1.8 * fs),)
        assert float(torch.sqrt(torch.mean(sliced[: int(0.5 * fs)] ** 2)).item()) > 0.1


def test_p2_1b_simplified_conversational_turn_generator() -> None:
    """Verifies simplified conversational scheduler schema, invariants, and low-transition tail."""
    import random as py_random
    from muse_toolbox.data.databases.base_DBs import BaseRIRsDB, BaseSourceDB
    from muse_toolbox.data.simulation.base_scenario_generator import (
        BaseScenarioGenerator,
        ScenarioGenerationConfig,
    )
    from muse_toolbox.utils import STFTtransform

    fs = 16000
    tf = STFTtransform(window_type="hann", frame_length=0.025, frame_shift=0.010, sampling_frequency=fs)

    class _MockSourceDB(BaseSourceDB):
        supports_continuous_speaker_stream = True

        def __init__(self, root_dir: Path) -> None:
            super().__init__(root_dir, 120.0)

        def prepare_data(self) -> None:
            pass

        def get_speaker_clips(self, split: str) -> dict[str, list[Any]]:
            _ = split
            return {}

        def get_speaker_stream_lengths(self, split: str) -> dict[str, int]:
            _ = split
            return {f"spk_{i}": 200 * fs for i in range(4)}

    class _ConvTestGen(BaseScenarioGenerator):
        def _sample_scenario_parameters(self) -> dict[str, Any]:
            return {"num_sources": 4, "signal_length": 120.0, "snr": 15.0, "sirs": [0.0] * 4}

        def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
            _ = scenario_params
            entries = self._sample_unique_speaker_entries(4)
            return [{**ent, "id": f"Spk_{i}"} for i, ent in enumerate(entries)]

    with tempfile.TemporaryDirectory() as tmp:
        src_db = _MockSourceDB(Path(tmp))
        conv_cfg = ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=120.0,
            initial_noise_only_duration={"min": 0.5, "max": 3.0},
            snrs={"min": 5.0, "max": 25.0},
            source_power_range=20.0,
            activity_mode="conversational",
        )
        gen_a = _ConvTestGen(
            id="conv_a_train",
            num_scenarios=120,
            transform=tf,
            sampling_frequency=fs,
            generation_config=conv_cfg,
            source_dbs={"mock": src_db},
            rir_db=None,
            noise_db=None,
            seed=777,
            acc_device=torch.device("cpu"),
        )
        gen_b = _ConvTestGen(
            id="conv_b_train",
            num_scenarios=5,
            transform=tf,
            sampling_frequency=fs,
            generation_config=conv_cfg,
            source_dbs={"mock": src_db},
            rir_db=None,
            noise_db=None,
            seed=777,
            acc_device=torch.device("cpu"),
        )

        # Exact deterministic seed reproducibility on pattern metadata & events
        for idx in range(5):
            assert gen_a.scenarios[idx]["initial_floors"] == gen_b.scenarios[idx]["initial_floors"]
            assert gen_a.scenarios[idx]["turn_duration_median_s"] == gen_b.scenarios[idx]["turn_duration_median_s"]
            ev_a = [(round(e["time"], 6), e["type"], e["source_id"]) for e in gen_a.scenarios[idx]["activity_pattern"]]
            ev_b = [(round(e["time"], 6), e["type"], e["source_id"]) for e in gen_b.scenarios[idx]["activity_pattern"]]
            assert ev_a == ev_b

        k_counts = np.zeros(5, dtype=np.int64)
        win_ev_rates: list[float] = []
        n_frames = 12000

        for sc in gen_a.scenarios:
            assert sc["activity_mode"] == "conversational"
            assert 1 <= int(sc["initial_floors"]) <= 4
            assert 2.5 - 1e-6 <= float(sc["turn_duration_median_s"]) <= 15.0 + 1e-6
            assert int(sc["num_episodes"]) >= 4

            ev_log = sc["activity_pattern"]
            by_spk: dict[str, list[float]] = {f"Spk_{i}": [] for i in range(4)}
            for ev in ev_log:
                assert {"time", "type", "source", "source_id", "num_sources", "active_sources"} <= set(ev.keys())
                by_spk[str(ev["source_id"])].append(float(ev["time"]))

            k_trace = np.zeros(n_frames, dtype=np.int16)
            for sid, ts in by_spk.items():
                ts.sort()
                if len(ts) % 2 != 0:
                    ts.append(120.0)
                intervals = [(ts[j], ts[j + 1]) for j in range(0, len(ts), 2)]
                for j, (t0, t1) in enumerate(intervals):
                    assert (t1 - t0) >= 0.25 - 1e-5, f"Turn too short in {sid}: {t1 - t0}"
                    if j + 1 < len(intervals):
                        assert (intervals[j + 1][0] - t1) >= 0.35 - 1e-5, "Same-speaker gap < 0.35s"
                    i0 = max(0, min(n_frames, int(round(t0 * 100))))
                    i1 = max(i0, min(n_frames, int(round(t1 * 100))))
                    k_trace[i0:i1] += 1

            k_clamped = np.minimum(k_trace, 4)
            for k in range(5):
                k_counts[k] += int(np.sum(k_clamped == k))
            for w0 in (0, 6000):
                kw = k_clamped[w0 : w0 + 6000]
                win_ev_rates.append(float(np.sum(kw[1:] != kw[:-1])))

        shares = 100.0 * k_counts / max(1, int(k_counts.sum()))
        ev_arr = np.asarray(win_ev_rates, dtype=np.float64)
        med_ev = float(np.median(ev_arr))
        pct_lt20 = 100.0 * float(np.mean(ev_arr < 20.0))

        assert shares[0] >= 3.0 and shares[1] >= 25.0 and shares[2] >= 22.0
        assert shares[3] >= 12.0 and shares[4] >= 3.5
        assert 18.0 <= med_ev <= 40.0, f"Unexpected median event rate: {med_ev}"
        assert pct_lt20 >= 15.0, f"Low-transition tail <20/min too sparse: {pct_lt20:.1f}%"

        # Fallback to random_walk and strict validation of invalid activity_mode
        rw_cfg = ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=20.0,
            initial_noise_only_duration={"min": 0.5, "max": 1.0},
            snrs={"min": 5.0, "max": 25.0},
            source_power_range=20.0,
            activity_mode="random_walk",
        )
        gen_rw = _ConvTestGen(
            id="rw_train",
            num_scenarios=2,
            transform=tf,
            sampling_frequency=fs,
            generation_config=rw_cfg,
            source_dbs={"mock": src_db},
            rir_db=None,
            noise_db=None,
            seed=7,
            acc_device=torch.device("cpu"),
        )
        assert gen_rw.scenarios[0]["activity_mode"] == "random_walk"

        bad_cfg = ScenarioGenerationConfig(
            max_sources=4,
            signal_lengths=20.0,
            initial_noise_only_duration=0.5,
            snrs=15.0,
            source_power_range=0.0,
            activity_mode="invalid_mode",
        )
        try:
            _ConvTestGen(
                id="bad_train",
                num_scenarios=1,
                transform=tf,
                sampling_frequency=fs,
                generation_config=bad_cfg,
                source_dbs={"mock": src_db},
                rir_db=None,
                noise_db=None,
                seed=7,
                acc_device=torch.device("cpu"),
            )
            raise AssertionError("Expected ValueError for invalid activity_mode")
        except ValueError:
            pass
    _ = py_random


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
        ("Post-Audit Edge Cases & Interactions", test_post_audit_edge_cases_and_interactions),
        ("Phase 1 Configs, Gaussian SIR & BRUDEX 3D Coords", test_phase1_configs_gaussian_sir_and_brudex_3d_coords),
        ("Stratified Reverb & Eval Mic/Sub-Array Quotas", test_stratified_reverb_and_eval_mic_quotas),
        ("P2-1a Clean Silence Compression & Gap Closing", test_p2_1a_close_short_gaps_and_collar_silence_compression),
        ("P2-1b Simplified Conversational Turn Generator", test_p2_1b_simplified_conversational_turn_generator),
    ]
    for name, fn in tests:
        log.info(f"Running {name}...")
        fn()
        log.info(f"PASSED: {name}")
    log.info("ALL B1-B6 TESTS PASSED")


if __name__ == "__main__":
    main()
