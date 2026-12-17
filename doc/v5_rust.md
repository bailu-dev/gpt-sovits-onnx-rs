# V5 Turbo Quality in Rust

V5 Turbo generates 48 kHz speech on the CPU. The [quick start](../README.en.md#v5-turbo) creates a WAV file. For an app that plays speech as it arrives, use the [incremental streaming API](../README.en.md#v5-turbo-api).

## Runtime integration

Load two directories. V2Pro Quality handles the text and generates speech tokens. V5 Turbo Quality converts those tokens into audio.

| Directory | CLI argument | Files used by V5 |
|---|---|---|
| `V2Pro-quality/` | `--model-path` | `bert.onnx`, `g2pW.onnx`, `g2p_en/`, `ssl.onnx`, `t2s_encoder.onnx`, `t2s_fs_decoder.onnx`, `t2s_s_decoder.onnx`, `t2s_shared.data` |
| `V5Turbo-quality/` | `--v5-fast` | `reference_audio.onnx`, `features.onnx`, `condition.onnx`, `dit_int8.onnx`, `vocoder_int8.onnx` |

The [official GPT configuration](https://github.com/bilibili/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/config.py#L23-L32) selects `s1v3.ckpt` for both models. Their [frontend defaults](https://github.com/bilibili/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L324-L356) also share Chinese RoBERTa and HuBERT. Our runtime reuses the V2Pro Quality ONNX files listed above.

**Keep reference caches separate.** Both models accept the same WAV and transcript. V2Pro prepares speaker features with `sv.onnx` and VITS. V5 uses its own `reference_audio.onnx` to compute speaker features and a mel spectrogram from mono 32 kHz input. Its reference sessions are released after preparation.

Use `TTSModel::from_v5_fast(frontend, acoustic)` followed by `process_reference_sync` or `restore_reference`. The [Quality export](v5_turbo.md#reproduce) adds 415.06 MiB. The Fast sampler runs on ONNX Runtime CPU with two Euler steps at 0 and 0.5, temperature 0.875 and a mixed-precision vocoder.

| Playback | CLI | Rust method | Acoustic reference |
|---|---|---|---|
| Standard | `--v5-fast DIR` | `synthesize_sync` for one waveform or `synthesize_v5_chunks_sync` for callbacks | Up to 2.4 s |
| Incremental | `--v5-fast DIR --stream` | `synthesize_v5_stream_sync` with `V5StreamOptions::default()` | Up to 1.0 s by default |

[Compare both modes](v5_streaming.md) · [Compare V5 with V2Pro](v5_comparison.md)

### Run on Mac

From the repository root with the two directories prepared, run the following commands.

```bash
FRONTEND=models/gpt-sovits/V2Pro-quality
FAST=models/gpt-sovits/V5Turbo-quality
cargo build --release --example gpt_sovits_demo --example v5_bench
target/release/examples/gpt_sovits_demo --model-path "$FRONTEND" --v5-fast "$FAST" \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --temperature 0.6 --seed 42 --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v5.wav
/usr/bin/time -l target/release/examples/v5_bench "$FRONTEND" "$FAST" \
  doc/audio/bailu-09.wav target/v5-rs/mac1
```

### Run on Android

With the Android NDK selected and an arm64 device connected, stage the files below. The native demo writes a 48 kHz WAV on the device. The command uses incremental playback. Omit `--stream` for standard playback.

```bash
FRONTEND=models/gpt-sovits/V2Pro-quality
FAST=models/gpt-sovits/V5Turbo-quality
rustup target add aarch64-linux-android
./build_for_android.sh
R=$(adb shell 'mktemp -d /data/local/tmp/v5bench.XXXXXXXX' | tr -d '\r')
adb shell "mkdir $R/frontend $R/fast"
adb push "$FRONTEND"/{bert.onnx,g2pW.onnx,g2p_en,ssl.onnx,t2s_encoder.onnx,t2s_fs_decoder.onnx,t2s_s_decoder.onnx,t2s_shared.data} "$R/frontend/"
adb push "$FAST"/{reference_audio,features,condition,dit_int8,vocoder_int8}.onnx "$R/fast/"
adb push target/android/gpt_sovits_demo target/android/v5_bench target/android/lib/{libc++_shared,libonnxruntime}.so doc/audio/bailu-09.wav "$R/"
adb shell "cd $R && chmod 700 gpt_sovits_demo v5_bench"
adb shell "cd $R && LD_LIBRARY_PATH=$R ./gpt_sovits_demo \
  --ort-library ./libonnxruntime.so --model-path frontend --v5-fast fast --stream \
  --ref-audio bailu-09.wav --ref-text '$(cat doc/audio/bailu-09.txt)' \
  --temperature 0.6 --seed 42 --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v5.wav"
adb pull "$R/v5.wav" target/android/v5.wav
```

### Reproduce the standard Android benchmark

Use the same device directory and shell session for the benchmark.

```bash
adb shell "cd $R && LD_LIBRARY_PATH=$R ./v5_bench frontend fast bailu-09.wav phone1"
mkdir -p target/v5-rs
adb pull "$R/phone1" target/v5-rs/phone1
```

The [benchmark](../examples/v5_bench.rs) embeds [four original prompts](benchmarks/v5-mandarin.txt) and [ten additional prompts](benchmarks/v5-heldout.txt). Each process synthesizes one separate warm-up and all 14 requests in that order. Repeat each command with a second output directory for two passes. Both systems used release builds, V2Pro Quality frontend files, automatic language detection, seed 42, GPT temperature 0.6, top-k 4, top-p 0.9 and repetition penalty 1.35. The M4 Pro (64 GB, macOS 27.3) used eight acoustic threads and two token decoder threads. The S25 Ultra (SM-S9380, Android 17) used an arm64 native executable with four shared intra-op threads and one inter-op thread. Both disabled spinning. Android thermal status was 0 at the run boundaries.

## Initial standard-mode measurements

These results come from the original standard-only run. Use the [paired comparison](v5_comparison.md#matched-mac-and-s25-runs) for side-by-side measurements with incremental V5 and V2Pro.

**The M4 Pro reached 0.289 RTF and the S25 Ultra reached 0.837 RTF** across 14 Mandarin prompts in two fresh processes per device. This 18 December 2026 test used the native Rust frontend, GPT and V5 sampler with ONNX Runtime CPU. The main limitation for conversation is time to first audio (TTFA). The S25 took 2.01 seconds at the median and about 5.1 seconds on the long prompts.

### Listen

[Reference voice · Bailu-09](audio/bailu-09.wav) · [Reference transcript](audio/bailu-09.txt)

The links play the first measured pass. Each WAV is mono, 48 kHz, converted from float to 16-bit PCM for playback. The long sample includes a diffusion boundary. The last two rows cover both recognition differences.

| Input | Mac M4 Pro | S25 Ultra |
| --- | --- | --- |
| 等雨停下来以后，我们沿着河边走到灯塔。 | [3.56 s](audio/v5/mac-1.wav) | [3.52 s](audio/v5/s25-1.wav) |
| 昨天晚上我沿着河边走了很久才发现远处那盏一直亮着的灯原来是桥旁边那间小店挂出来的灯笼。 | [8.24 s](audio/v5/mac-2.wav) | [8.32 s](audio/v5/s25-2.wav) |
| 白露，你听得到吗？ | [1.84 s](audio/v5/mac-0.wav) | [1.84 s](audio/v5/s25-0.wav) |
| 好呀！ | [0.52 s](audio/v5/mac-3.wav) | [0.52 s](audio/v5/s25-3.wav) |

### Latency and memory

| Metric | Mac M4 Pro | Galaxy S25 Ultra |
| --- | ---: | ---: |
| Aggregate RTF | **0.289** | **0.837** |
| Mean individual RTF | 0.350 | 1.000 |
| TTFA mean | 840 ms | 2,460 ms |
| TTFA median | 669 ms | 2,012 ms |
| TTFA P90 | 1,741 ms | 5,144 ms |
| Total synthesis / audio | 25.68 / 88.88 s | 74.57 / 89.12 s |
| Requests exceeding playback duration | 0 / 28 | 10 / 28 |
| Peak process RSS | 3,146 MiB | 2,384 MiB |
| Mean model loading | 1.39 s | 4.49 s |
| Mean reference preparation | 0.49 s | 1.97 s |

RTF divides total wall time by total generated audio duration. The individual mean gives each request the same weight. On the phone, longer clips account for most audio time and finish faster than playback. All ten slower requests were under two seconds of audio. The 0.52 s reply took 911 ms in the first S25 pass.

| Generated length | Requests per device | Mac mean TTFA / RTF | S25 mean TTFA / RTF |
| --- | ---: | ---: | ---: |
| Under 2 s | 14 | 451 ms / 0.397 | 1,275 ms / 1.116 |
| 2 to 6.4 s | 8 | 844 ms / 0.273 | 2,534 ms / 0.800 |
| Over 6.4 s | 6 | 1,741 ms / 0.261 | 5,125 ms / 0.763 |

TTFA starts at text submission and ends at the first nonempty PCM callback. V5 generates the segment’s GPT tokens and target features before running diffusion in blocks of up to 640 mel frames. A short segment returns the full waveform in one callback. Longer segments carry 32 frames of context into the next diffusion block. The vocoder withholds 16 frames at the boundary for right context and reuses left context when emitting the remainder. The first block of a long segment therefore contains 6.24 seconds of audio. Simulated playback starting at the first callback had zero underruns on the measured two-block inputs. Actual speaker output latency depends on the application.

The timed interval covers text processing through the final callback. Model loading, reference preparation, WAV writes and playback are separate. The benchmark sets the fragment pause to zero so that added silence contributes zero seconds to the denominator. The CLI uses the library’s default pause. Peak RSS covers the full process including setup. Mac uses the maximum resident set size from `/usr/bin/time -l` in bytes. Android uses `VmHWM` from `/proc/self/status` in KiB. Android end-of-run PSS was 2,287 MiB in both passes with zero reported swap.

[Per-request timings](benchmarks/v5-rust-timings.csv) · [Per-process memory and loading](benchmarks/v5-rust-memory.csv)

### Audio checks

| Metric | Mac | S25 |
| --- | ---: | ---: |
| ASR character error | 4 / 428 (0.93%) | 4 / 428 (0.93%) |
| Matching transcripts after normalization | 24 / 28 | 24 / 28 |
| Mean speaker cosine to reference | 0.7874 | 0.7908 |
| Maximum absolute sample | 0.5441 | 0.6565 |
| Samples at or above full scale | 0 | 0 |

All 56 outputs were finite. After resampling to 16 kHz, Qwen3-ASR-0.6B Q8_0 ran locally on the Mac without hints. After removing punctuation and spaces, the recognizer rendered 白露 as the homophone 白鹭 and 好呀 as 嗨呀 on both passes of both devices. The first discrepancy may reflect transcription ambiguity. The V2Pro speaker encoder compared 80-bin Kaldi features against Bailu-09. These checks cover one voice and language. They give limited evidence about perceived naturalness, and the small cosine difference cannot establish a preference between devices.

Each device repeated its own PCM exactly for the same seed. Durations differed slightly across devices. The Rust sampler uses seeded Box–Muller Gaussian noise, so a matching PyTorch seed can produce a different waveform. The [original Python experiment](v5_turbo.md) used the same Fast schedule.

[Transcripts, speaker scores and peak amplitudes](benchmarks/v5-rust-quality.csv)
