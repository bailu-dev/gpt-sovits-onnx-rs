# V5 Turbo Quality export and Mac CPU experiments · 18 December 2026

[Export V5 Turbo Quality](#reproduce) to add 48 kHz synthesis to an existing V2Pro Quality installation. The exporter prepares five acoustic graphs for the Rust runtime. [Standard](v5_rust.md) and [incremental](v5_streaming.md) playback share those files.

The experiments below explain how we chose the two-step Fast sampler. On an M4 Pro, it reduced aggregate RTF from 0.605 to 0.291 on four Mandarin prompts. This test used the Rust frontend and GPT with a Python sampling loop on ONNX Runtime CPU.

For end-to-end Rust timings on Mac and Android, see the [V2Pro and V5 comparison](v5_comparison.md).

## Portable CPU profiles

On the [original four prompts](benchmarks/v5-mandarin.txt), each profile generated 42.48 seconds of speech across three measured passes. The first prompt now uses the name 小雨. The measurements use the original wording. We rotated execution order and verified identical GPT tokens across all passes. The prior benchmark at 0.569 used a different run. Use the paired baseline below to calculate speedup.

| Profile | Acoustic prompt | Euler evaluation times | DiT RTF | Vocoder RTF | Acoustic RTF | Total RTF | Mean per utterance |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `dit_int8` baseline | 5.0 s | 0, 0.25, 0.5, 0.75 | 0.372 | 0.119 | 0.508 | 0.605 | 0.857 |
| `four_step` | 1.2 s | 0, 0.25, 0.5, 0.75 | 0.185 | 0.063 | 0.264 | 0.361 | 0.432 |
| `three_step` | 1.6 s | 0, 0.25, 0.75 | 0.146 | 0.067 | 0.228 | 0.328 | 0.398 |
| `fast` | 2.4 s | 0, 0.5 | 0.116 | 0.063 | 0.193 | **0.291** | 0.366 |

The 2.08× speedup combines a different sampling schedule, shorter conditioning and selective quantization. All three new profiles reuse the same exported INT8 DiT, its four-entry time table and the mixed-precision vocoder. The host advances the state by the distance to the next time or to 1 on the last step. The three-step schedule has a longer middle interval. Full reference audio still supplies HuBERT tokens, speaker conditioning and GPT context. Only the aligned features and mel sent to diffusion are shortened. This also changes the initial noise tensor and chunk boundaries.

| Generated duration | Baseline RTF | Fast RTF | Fast wall time |
| ---: | ---: | ---: | ---: |
| 0.52 s | 1.593 | 0.590 | 307 ms |
| 1.84 s | 0.736 | 0.325 | 599 ms |
| 3.56 s | 0.570 | 0.280 | 996 ms |
| 8.24 s | 0.528 | 0.270 | 2,221 ms |

The 0.3 target applies to total synthesis time divided by total audio time. Short replies have more prompt processing per second of generated audio. Fast generated every sample faster than playback.

### Portable vocoder

The five active Python Fast graphs total **414.80 MiB**. The exporter writes standard ONNX opset 20 graphs and checks the operator domains. The only execution provider requested is ONNX Runtime CPU. The Rust implementation on Mac and Android uses the same time indices, step sizes, reference slicing and rolling tail for standard Fast synthesis. The Python benchmark takes a precomputed spectrogram. The Rust reference graph accepts audio directly, bringing its five graphs to 415.06 MiB.

The new 24.29 MiB vocoder uses standard QuantizeLinear and DequantizeLinear nodes around 54 convolutions in residual blocks 0–8. The input and output convolutions, transposed convolutions and last six residual blocks run in FP32. This follows the [ONNX Runtime static quantization guidance for CNNs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) and the existing [Mobile VITS calibration approach](../scripts/optimize_aio.py). Calibration uses the first 128 mel frames from each of three bundled clips, `reference.wav`, `english.wav` and `mandarin.wav`. The activation ranges are static with unsigned 8-bit activations and channel-wise signed 8-bit weights.

In a separate test with the same four-step, 500-frame DiT mel inputs, quantizing all ordinary convolutions introduced audible hiss and reduced mean speaker cosine from 0.759 to 0.701. Quantizing the first nine residual blocks yielded 0.772. The last two high-rate stages were especially sensitive.

### Additional prompts and audio checks

After selecting the profiles, we tested [ten additional sentences](benchmarks/v5-heldout.txt) with a warm-up and one measured pass per profile. They include five short replies and two utterances spanning a chunk boundary. Total audio was 30.28 seconds per profile.

| Profile | Acoustic RTF | Total RTF | Mean per utterance | Speaker cosine | ASR edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.580 | 0.684 | 0.842 | 0.758 | 0 / 146 |
| Three steps | 0.252 | 0.359 | 0.384 | 0.773 | 0 / 146 |
| Fast | 0.232 | **0.336** | 0.351 | 0.798 | 0 / 146 |

Fast took 0.343–0.429 RTF on the five short replies. Across all 14 distinct prompts, averaging repeats within each prompt and dividing summed elapsed time by 44.44 seconds of audio gives 0.322 for Fast and 0.659 for the baseline. The original four prompts had two ASR character edits out of 68 for both Fast and the baseline, with identical substitutions. Their mean speaker cosines were 0.780 and 0.759 respectively. These checks use the same ASR and speaker encoder described below. The limited speaker and language coverage leaves pronunciation, naturalness and voice consistency on other material open for evaluation.

A standalone repeat loaded only the five Fast acoustic graphs and ran the ten additional sentences twice after warm-up. Aggregate RTF was **0.292** over 60.56 seconds of audio (0.102 text and GPT, 0.190 acoustic). Mean per-utterance RTF was 0.336. All ten PCM waveforms matched the paired run exactly. The repeat took place at a different time with background applications running, so the time difference cannot be attributed to graph loading alone.

[Timing rows](benchmarks/v5-fast-mac.csv) · [Transcripts, peaks and speaker scores](benchmarks/v5-fast-quality.csv)

## Original four-step baseline

**Dynamic INT8 diffusion reached 0.569 aggregate RTF** on an Apple M4 Pro CPU. The four-step diffusion transformer (DiT) took 0.345 seconds per second of audio and the FP32 vocoder took 0.110. The complete path ran faster than playback on the 1.84, 3.56 and 8.24 second samples. The shortest reply took 795 ms to generate 520 ms of audio.

| Stage, aggregate RTF | FP32 DiT | INT8 DiT |
| --- | ---: | ---: |
| Text, GPT and pipe transfer | 0.093 | 0.097 |
| V5 target features | 0.011 | 0.012 |
| DiT including Euler updates | 0.735 | 0.345 |
| Other sampler work including conditioning | 0.005 | 0.005 |
| 48 kHz vocoder | 0.114 | 0.110 |
| **V5 acoustic subtotal** | **0.864** | **0.472** |
| **Text to final PCM** | **0.957** | **0.569** |

DiT was 2.13× faster with dynamic INT8 and still accounted for 61% of total synthesis time. The small differences in GPT and vocoder time reflect run variability. Both paths used the same GPT and vocoder weights.

| Audio | Chunks | FP32 DiT RTF | INT8 DiT RTF | FP32 total RTF | INT8 total RTF | INT8 wall time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.52 s | 1 | 2.661 | 1.198 | 2.983 | 1.529 | 795 ms |
| 1.84 s | 1 | 0.929 | 0.427 | 1.157 | 0.659 | 1,212 ms |
| 3.56 s | 1 | 0.625 | 0.299 | 0.839 | 0.513 | 1,825 ms |
| 8.24 s | 2 | 0.617 | 0.293 | 0.836 | 0.513 | 4,224 ms |

Aggregate RTF divides total synthesis time by 42.48 s of generated audio per variant. Giving each utterance equal weight raises mean RTF to 1.453 FP32 and 0.803 INT8. These are four Mandarin prompts with a single speaker and seed. Background applications remained active on the Mac.

A [separate repeat](benchmarks/v5-mac-repeat.csv) with freshly exported models and one measured pass per prompt produced identical audio samples. Aggregate RTF rose to 1.197 FP32 and 0.656 INT8. The INT8 path had enough margin for real-time throughput in both runs. FP32 was sensitive to system load.

### Short replies

With 500 reference frames and 52 generated frames, all four DiT evaluations process 552 frames each. The reference supplies 91% of the sequence. As a separate experiment we kept full GPT context and speaker extraction and cropped the aligned acoustic prompt to its most recent 250 or 160 frames. Each shorter setting had five measured runs of 好呀！ with identical semantic tokens. Changing the input length also changes the seeded noise tensor.

| Acoustic prompt | INT8 acoustic RTF | INT8 total RTF | Mean wall time | ASR output |
| --- | ---: | ---: | ---: | --- |
| 5.0 s (default) | 1.365 | 1.529 | 795 ms | 嗨呀！ |
| 2.5 s | 0.886 | 1.057 | 550 ms | 好呀。 |
| 1.6 s | 0.630 | 0.789 | 410 ms | 係呀。 |

At 1.6 s all five INT8 trials beat playback (0.759–0.845 RTF). The transcription varied across settings, and two syllables give a weak speaker comparison. Keep 500 frames as the baseline for broader voice and pronunciation tests.

## Export and validation

The [upstream sampler](https://github.com/bilibili/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py) sets four Euler steps, CFG 0, noise temperature 0.875 and a 1,000-frame context. The benchmark uses 500 reference frames, up to 500 target frames per chunk and a 32-frame rolling tail. The [official weights](https://huggingface.co/lj1995/GPT-SoVITS/tree/8f8857563c040d542de108a2c18b0425abd6c9c5/gsv-v5-pretrained) load with strict state dictionaries.

| Graph | MiB | Work |
| --- | ---: | --- |
| `reference_audio.onnx` | 2.45 | Rust reference path from mono 32 kHz samples to speaker features and mel |
| `reference.onnx` | 2.19 | Reference spectrogram to speaker conditioning |
| `features.onnx` | 171.24 | Semantic tokens and phones to 100 Hz features |
| `condition.onnx` | 20.49 | Static text and mel conditioning once per chunk |
| `dit.onnx` | 724.17 | One FP32 velocity prediction |
| `dit_int8.onnx` | 196.59 | Alternative velocity graph with dynamic INT8 projections |
| `vocoder.onnx` | 55.08 | 100-bin mel to 48 kHz mono PCM |
| `vocoder_int8.onnx` | 24.29 | Mixed-precision alternative with 54 INT8 convolutions |

With the FP32 vocoder, the five active graphs occupy 973.17 MiB with FP32 or 445.59 MiB with INT8 on disk. These sizes cover V5 acoustic weights only. Resident memory also depends on the frontend, runtime weight packing and intermediate tensors.

The [exporter](../scripts/export_v5_turbo.py) combines Q/K/V projections in each of the 22 blocks (width 1,024, 16 heads), preserves upstream rotary embedding order and stores adaptive normalization parameters for the four fixed timesteps. This replaces roughly 536 MiB of FP32 block and output projection weights with a small lookup table. INT8 applies per-channel dynamic quantization to 90 constant-weight matrix multiplications. The 44 attention score and value multiplications remain FP32. All eight files passed the ONNX checker and a fresh export reproduced them byte for byte. The Rust runtime round-trip test passed on the five deployment files. With seed 42, 14 standard and nine incremental Mac WAVs matched the original Rust recordings byte for byte.

With identical Rust token IDs and noise, the FP32 export matched upstream PyTorch across all four prompts. The largest absolute normalized mel error was 7.19e-6 or less. The largest waveform RMS error was 4.73e-6 or less. The 8.24 s case exercises the rolling boundary. The feature graph also matched PyTorch within 2e-6 absolute error for 15 combinations of 1, 2 and 8 tokens with 1, 3, 4, 6 and 22 phones.

With default conditioning, Qwen3-ASR-0.6B Q8_0 produced identical FP32 and INT8 transcripts. Both substituted a homophone for the name in the first question and transcribed 好呀 as 嗨呀, with two edits across 68 reference characters. Mean speaker cosine against the bundled reference recording was 0.762 FP32 and 0.759 INT8, using 16 kHz audio, 80-bin Kaldi features and the Quality speaker encoder. The 3.56 s example fell from 0.822 to 0.793. This small check supports further INT8 testing. Perceptual equivalence remains open.

## Reproduce

Start in the repository root on macOS with Git, Rust, CMake, FFmpeg and `uv`. Steps 1–3 prepare the V5 Turbo Quality files. Step 4 checks them against the upstream implementation.

### 1. Prepare the V5 source and checkpoints

This uses the V5 upstream revision and its two acoustic checkpoints. The tested environment used Python 3.10, PyTorch 2.12.1, ONNX 1.22.0 and ONNX Runtime 1.23.2 on an M4 Pro with 64 GB of memory running macOS 27.3.

```bash
./scripts/export/01_clone.sh --upstream-ref 6d51ffceafbf240145619af4c92408a6e54b7924
./scripts/export/03_setup_env.sh --env-manager uv --source HF --skip-env
uvx --from huggingface_hub hf download lj1995/GPT-SoVITS \
  --revision 8f8857563c040d542de108a2c18b0425abd6c9c5 \
  --include 'gsv-v5-pretrained/s2Gv5turbo.pth' 'gsv-v5-pretrained/vocoder.pth' \
  --local-dir gpt-sovits-upstream/GPT_SoVITS/pretrained_models
```

### 2. Reuse the V2Pro Quality frontend

If you already have `models/gpt-sovits/V2Pro-quality/`, continue to step 3. Otherwise, download the bundle used by the Rust demo and tests.

```bash
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --revision d621b72302baff6869b2b90696f663e63d199d96 \
  --include 'V2Pro-quality/**' --local-dir models/gpt-sovits
```

### 3. Export V5 Turbo Quality

```bash
export PYTHONPATH="$PWD:$PWD/gpt-sovits-upstream:$PWD/gpt-sovits-upstream/GPT_SoVITS:$PWD/scripts"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PYTHON=gpt-sovits-upstream/.venv/bin/python
"$PYTHON" scripts/export_v5_turbo.py
```

The default export includes the INT8 diffusion transformer and the mixed-precision vocoder. You can now [run the Rust demo](v5_rust.md#run-on-mac) using the two model directories.

| Directory | Contents | Used by |
|---|---|---|
| `models/gpt-sovits/V2Pro-quality/` | Shared frontend and GPT | Rust `--model-path` |
| `models/gpt-sovits/V5Turbo-quality/` | Five [acoustic graphs](v5_rust.md#runtime-integration), 415.06 MiB | Rust `--v5-fast` |
| `target/v5-turbo/graphs/` | All eight graphs, including FP32 | Python benchmark and verification |

### 4. Verify the export

Run these optional checks in the same shell as step 3.

```bash
cargo build --release --example v5_inputs --example v5_bench --example gpt_sovits_demo
cargo test --release --lib v5::tests::runtime_roundtrip -- --ignored
"$PYTHON" scripts/benchmark_v5_turbo.py --verify --profiles dit dit_int8 fast --runs 1
```

For custom directories, the exporter accepts `--quality-dir` for the five deployment graphs and `--output` for the complete validation set. Set `V5_ACOUSTIC` and `V5_FRONTEND` for the Rust test. The Python benchmark uses `--model` for the validation set and `--bundle` for V2Pro Quality.

The verification run compares FP32 ONNX with upstream PyTorch on four prompts and also synthesizes both quantized profiles. The latest check measured maximum mel absolute error of 7.19e-6 or less and waveform RMS error of 4.73e-6 or less. The Rust test checks cached references, cancellation, stream lengths and deterministic replay.

### Repeat the optimization experiments

```bash
"$PYTHON" scripts/benchmark_v5_turbo.py --verify --int8 --runs 3
"$PYTHON" scripts/benchmark_v5_turbo.py --profiles dit_int8 fast three_step four_step \
  --runs 3 --output target/v5-turbo/paired
"$PYTHON" scripts/benchmark_v5_turbo.py --profiles dit_int8 fast three_step \
  --corpus doc/benchmarks/v5-heldout.txt --runs 1 --output target/v5-turbo/heldout
"$PYTHON" scripts/benchmark_v5_turbo.py --profiles fast --corpus doc/benchmarks/v5-heldout.txt \
  --runs 2 --output target/v5-turbo/standalone
```

The [Rust worker](../examples/v5_inputs.rs) uses the Quality bundle for reference tokens, phones and the shared GPT stage. It passes semantic IDs and phones to V5 over a persistent pipe. V5 computes its own speaker features. The [benchmark](../scripts/benchmark_v5_turbo.py) fixes batch size 1, speed 1, GPT temperature 0.6 and seed 42. Each line represents one frontend segment. The default build uses two GPT decoder threads. V5 uses eight intra-op threads, one inter-op thread, CPU execution and disabled intra-op spinning.

Each profile has one warm-up per prompt, followed by the requested number of measured passes in rotating order. Use `--profiles fast` to load only the five Fast graphs. Timing starts at text submission and ends when the vocoder returns the entire waveform. Model loading, reference setup, verification and WAV writing occur outside the measured region. The `sampler` column includes `dit`. The `acoustic` column includes features, sampler and vocoder.

WAVs, timings and FP32 verification errors go to `target/v5-turbo/benchmark/`. To reproduce a short-prompt trial, use the last corpus line as a separate file and pass `--corpus <file> --reference-frames 160 --runs 5 --output target/v5-turbo/short160`. Repeat with 250 and a separate output directory.

[Mandarin prompts](benchmarks/v5-mandarin.txt) · [Raw timings](benchmarks/v5-mac.csv) · [Audio checks](benchmarks/v5-quality.csv)
