# Data (`data/`)

Stores raw acoustic corpora and standardized precomputed memory-mapped datasets. Both `data/databases/` and `data/datasets/` are gitignored.

## Structure

- **`databases/`** *(Read-Only Raw Inputs)*:
  Original speech, noise, RIR, and meeting corpora (`ami/`, `brudex/`, `demand/`, `librispeech/`, `mynoiseDB/`).
- **`datasets/<id>/`** *(Precomputed Memory-Mapped Splits)*:
  Generated automatically by each DataModule's `prepare_data()` into `{train,val,test}/` subdirectories containing:
  - `*_audio.npy`: Multi-channel waveform array `(M, num_samples)`, memory-mapped via `DynamicChunkDataset`.
  - `*_sad.npy`: Sample-level boolean speaker activity matrix `(num_speakers, num_samples)`.
  - `*_meta.pt`: Recording/scenario metadata (`sampling_frequency`, `mic_pos`, `label_parser_config`, etc.).
  - `single_speaker_index_<fs>Hz_chunk<N>_hop<H>.npy` *(AMI only)*: Chunk-specific lookup index of solo-speech training windows for dynamic multi-speaker mixing augmentation.

## Notes

1. **Never commit audio, `.npy`, or `.pt` files** to Git.
2. Derived variable-channel configurations (such as `pra_anf_rand_3-8ch.yaml`) set `precomputed_id` to reuse a parent dataset folder (`J3_PRAANF_rand_8ch_20cm_SIR10dB`) with zero extra disk storage.
3. For large precomputed datasets, symlinking `data/datasets/<id>` to another volume with free space is fully supported.
