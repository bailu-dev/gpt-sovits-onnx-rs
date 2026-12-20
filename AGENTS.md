# GPT-SoVITS ONNX RS

This project runs voice cloning and streaming speech synthesis locally on
desktop and Android CPUs. Rust runs inference and emits PCM chunks. Python
exports, optimizes and validates the ONNX bundles.

## Design and architecture

Start at `TTSModel` in `src/lib.rs`. Keep synthesis behavior in the library so
the CLI and Android JNI examples in `examples/` share the same implementation.

1. **Prepare the voice.** Load the bundle once and reuse the active reference
   across requests. Process the reference transcript as one utterance. Reuse
   serialized features only with matching models, audio, transcript and
   pronunciation settings. V2Pro and V5 use separate reference formats.
2. **Prepare the text.** `src/preprocessor/` segments synthesis text, normalizes
   each language and produces phoneme IDs, BERT features and pauses. Keep one
   BERT row per phoneme and preserve pauses across language boundaries.
3. **Generate semantic tokens.** Both families share the text-to-semantic
   decoder in `src/lib.rs`. Prefill produces the first token. Subsequent steps
   reuse the attention cache for that sequence (`src/t2s_cache.rs`). Keep
   sampling and stop conditions consistent across full and streaming synthesis.
4. **Render audio.** Choose the path by model family and graph capabilities.

| Model | Audio path | Playback |
| --- | --- | --- |
| V2Pro Quality and Mobile | VITS at 32 kHz in `src/vocoder.rs` | Whole utterances with ordinary graphs, adaptive blocks with streaming graphs in `src/token_stream.rs`. |
| V5 Turbo Quality | V2Pro Quality frontend and GPT, then diffusion and a 48 kHz vocoder in `src/v5.rs` | Standard mode waits for each segment's tokens. Incremental mode starts from a token prefix with the same acoustic bundle. |

Detect optional graph features from their inputs, as `Vocoder::load` does for
streaming and cached conditioning. Keep tensor names, shapes, types and external
weight files consistent across exporters, validators and Rust loaders.
See `scripts/README.md` for bundle layouts. Update `Readme.md` and `README.en.md`
together when public APIs, presets or setup steps change.

## Optimization

1. **Establish a baseline.** Use release builds on the target device. Match
   prompts, reference, seed, sampling, pauses, bundle, threads and block size
   across runs except for the variable under test. Separate model loading,
   reference preparation and warm synthesis. Record warmups and repetitions.
2. **Locate the bottleneck.** Measure text processing, prefill, per-token
   decoding and audio rendering separately. For decoder changes, inspect
   cache growth and tensor copies. For V2Pro streaming, reuse sentence
   conditioning across blocks and reset it on sentence changes or cancellation.
3. **Tune for the target CPU.** Decoding and rendering compete for cores.
   Compare decoder thread counts while streaming. Set ONNX Runtime options
   through `configure_onnx_sessions` before the first session (see
   `src/onnx_builder.rs`). With `shared-ort-pool`, the host sizes the global pool.
4. **Check audio quality.** Smaller opening blocks can reduce startup latency
   while increasing repeated work. Check short replies and long passages for
   playback gaps, missing or repeated samples at joins and clipped endings.
   For quantization changes, compare pronunciation and speaker similarity
   against the original bundle using the same prompts and voice.

Use `examples/gpt_sovits_demo.rs` for individual requests and
`examples/v5_bench.rs` for matched V2Pro and V5 runs. Report time to first
audio (TTFA) from text submission to the first nonempty PCM callback. Measure
audible speech onset separately when relevant. Compute aggregate real-time
factor (RTF) as total synthesis time divided by total generated audio duration.
Report simulated underruns alongside latency and peak memory when relevant.
See `doc/t2s_cpu.md` and `doc/v5_streaming.md` for comparison methods.

## Validation

Choose checks for the changed path and run them from the repository root.

- **Rust and text processing** — `cargo test --release --lib --test mixed_language_scenarios --test preprocess_parity`.
  Set `GSV_TEST_BUNDLE` for model-backed mixed-language tests. For Python
  parity, point `PYTHON_PREPROCESS_JSON` at the output of
  `scripts/preprocess_parity.py` and run
  `cargo test --release --test preprocess_parity -- --ignored`.
- **V2Pro** — Set `GSV_TEST_BUNDLE` to a streaming Mobile bundle and run
  `cargo test --release --lib -- --ignored semantic_tests:: token_stream::`.
  Check exported graphs in the export environment with
  `scripts/export/validate_bundle.sh --bundle-dir "$GSV_TEST_BUNDLE" --expect-v2pro --expect-streaming`.
- **V5** — Set `V5_FRONTEND` and `V5_ACOUSTIC` to the V2Pro Quality and V5
  Turbo Quality directories. Run
  `cargo test --release --lib v5::tests::runtime_roundtrip -- --ignored`.
- **Android** — Use `build_for_android.sh` and the device steps in
  `README.en.md`. Report cross-compilation and on-device inference separately.

## Test and benchmark files

- **Track in Git** — Test code and reusable input fixtures such as
  `resource/preprocess_corpus.json`.
- **Keep local** — Save all new audio samples and generated test or benchmark
  results under `target/` or `scripts/reports/`. This includes recordings,
  raw measurements, transcripts and standalone reports.

## Git checks

Confirm that new audio and generated results stay local at both steps.

1. Before committing, review the staged changes with `git diff --cached`.
2. Before pushing, review each outgoing commit with
   `git log --name-status '@{upstream}..HEAD'`. If pushing to another branch,
   use its remote-tracking ref in place of `@{upstream}`.
