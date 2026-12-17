# Incremental V5 Turbo Quality on CPU

**Incremental streaming cut the average wait for the first audio from 828 to 271 ms on the M4 Pro and from 2,615 to 1,131 ms on the Galaxy S25 Ultra.** Long sentences benefited most. Standard mode scored higher on [voice similarity](#listening-and-quality).

Both modes use the [V5 Turbo Quality export](v5_turbo.md#reproduce). The [Rust demo](v5_rust.md#run-on-mac) uses standard mode with `--v5-fast DIR`. Add `--stream` for incremental output.

[Compare V5 with V2Pro](v5_comparison.md) · [Try the benchmark](#reproduce)

## Paired measurements · 18 December 2026

| Device | Mode | Mean TTFA | Median | P90 | Aggregate RTF ↓ | Requests with simulated gaps |
|---|---|---:|---:|---:|---:|---:|
| M4 Pro | Standard | 828 ms | 664 ms | 1,735 ms | 0.2853 | 0/28 |
| M4 Pro | Incremental | **271 ms** | 268 ms | 292 ms | 0.3239 | 0/28 |
| S25 Ultra | Standard | 2,615 ms | 2,170 ms | 5,454 ms | 0.8923 | 0/28 |
| S25 Ultra | Incremental | **1,131 ms** | 1,150 ms | 1,334 ms | 0.8978 | 1/28 |

TTFA runs from text submission through the first nonempty 48 kHz PCM callback. It includes text processing. The model and reference were warm. Aggregate RTF divides total synthesis time by total generated duration, excluding file writes and added silence. These baselines were rerun alongside incremental mode. Each device generated exactly the same number of samples in both modes on each prompt.

Mac TTFA dropped 67.3% at a 13.5% increase in RTF. S25 TTFA dropped 56.8% at a 0.6% increase in RTF. Short requests were relatively expensive on Android. **11 of 28** S25 requests exceeded 1 RTF in each mode. The unweighted mean of individual S25 RTFs was 1.076 for standard and 1.022 for incremental.

| Generated duration | Requests per mode | Mac mean TTFA, standard → incremental | S25 mean TTFA, standard → incremental |
|---|---:|---:|---:|
| Up to 2 s | 14 | 441 → 257 ms | 1,378 → 1,043 ms |
| Over 2 s and under 6.4 s | 8 | 833 → 274 ms | 2,684 → 1,173 ms |
| 6.4 s and longer | 6 | 1,723 → 299 ms | 5,409 → 1,277 ms |

Playback simulation starts at the first callback and consumes each chunk at 48 kHz. On the second S25 pass, the 7.64 s final prompt had three gaps totaling 110 ms despite an RTF of 0.874. Delaying playback by 120 ms would have covered this trace, bringing mean S25 startup to about 1.25 s before audio hardware latency. The table reports callback timing. Actual speaker latency and sustained thermal behavior remain unmeasured.

## Listening and quality

Compare the [reference voice](audio/bailu-09.wav) with the first measured pass. These WAVs concatenate the generated samples, so playback preserves the joins and omits scheduling gaps.

| Sentence | Mac standard | Mac incremental | S25 standard | S25 incremental |
|---|---|---|---|---|
| 等雨停下来以后，我们沿着河边走到灯塔。 | [Listen](audio/v5/mac-1.wav) | [Listen](audio/v5/stream-mac-original-1.wav) | [Listen](audio/v5/s25-1.wav) | [Listen](audio/v5/stream-s25-original-1.wav) |
| 昨天晚上我沿着河边走了很久… | [Listen](audio/v5/mac-2.wav) | [Listen](audio/v5/stream-mac-original-2.wav) | [Listen](audio/v5/s25-2.wav) | [Listen](audio/v5/stream-s25-original-2.wav) |

| Device | Mode | Character edits ↓ | Mean speaker cosine ↑ |
|---|---|---:|---:|
| M4 Pro | Standard | 2/214 (0.93%) | 0.7874 |
| M4 Pro | Incremental | 4/214 (1.87%) | 0.7602 |
| S25 Ultra | Standard | 2/214 (0.93%) | 0.7908 |
| S25 Ultra | Incremental | 2/214 (0.93%) | 0.7654 |

The recognizer transcribed 白露 as the homophone 白鹭 in all four groups. It read 好呀 as 嗨呀 in three groups and 係啊 in Mac incremental. It also read the first character of 好，我知道了 as 嘿 only in [Mac incremental](audio/v5/stream-mac-extra-2.wav). Compare [S25 incremental](audio/v5/stream-s25-extra-2.wav). These are transcription differences on a small one-voice Mandarin set. Perceived naturalness and voice fidelity need listening checks.

The two passes were sample-identical within each device and mode, so quality counts each prompt once. Qwen3-ASR-0.6B Q8_0 transcribed the 16 kHz resampled audio locally without hints. Character scoring removes punctuation and spaces. V2Pro `sv.onnx` compared 80-bin Kaldi filterbank embeddings against Bailu-09. All samples were finite and below full scale. Across 49 Mac and 31 S25 incremental joins the largest sample step at a join was 0.93× and 0.91× the local 99th percentile respectively (±20 ms). This checks for abrupt waveform steps. Prosody can still change across blocks.

## Reference length and first block

These exploratory settings each had one pass of 14 prompts. The longer reference isolates the cost of streaming with the original 240-frame acoustic prompt.

| Device | First tokens | Acoustic reference | Mean TTFA | RTF | Edits | Speaker cosine | Simulated gaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 Pro | 12 | 2.4 s | 350 ms | 0.434 | 2 | 0.7826 | 0 |
| S25 Ultra | 24 | 2.4 s | 1,390 ms | 1.209 | 2 | 0.7829 | 24 totaling 4.98 s |
| S25 Ultra pilot | 16 | 1.0 s | 901 ms | 0.869 | 3 | 0.7633 | 9 totaling 0.99 s |

For voice fidelity on Mac, **12 tokens and 240 frames** recovered most of the speaker score while still reaching first audio in 350 ms. On Android the same reference length exhausted the playback buffer on eight prompts. The earlier 16 → 20 token pilot emitted 480 ms initially and ran dry on nine prompts. The selected Android schedule starts with 24 → 20 tokens and emits 800 ms initially.

## Implementation

The [Rust runtime](../src/v5.rs) overlaps cached GPT decoding with a single acoustic worker and a queue holding one pending block. It uses the existing V2Pro frontend, V5 graphs, two-step sampler and ONNX Runtime CPU provider.

- Each nonfinal block waits for five extra 25 Hz semantic tokens. The bidirectional feature encoder recomputes the available prefix. The diffusion transformer processes the acoustic prompt, new frames and lookahead. Only committed frames advance the audio.
- The incremental defaults use the most recent 100 aligned reference frames. GPT and speaker conditioning retain the original reference input. Subsequent blocks carry 32 frames of generated features and mel in the prompt.
- The vocoder retains 32 mel frames and delays the last 16 frames by one block, then flushes them at the end. Multi-block requests initially deliver 320 ms on desktop or 800 ms on Android. The second block uses at most 20 tokens. Later blocks grow by 25% up to 96 tokens.
- Use `TTSModel::synthesize_v5_stream_sync` with `V5StreamOptions::default()`. The PCM callback runs on the render worker and can return `false` to stop synthesis. Set `first_tokens` from 8 to 96 and `reference_frames` from 32 to 240. The CLI exposes the first setting via `--block-tokens`.

## Reproduce

Use the [V5 setup and Android staging instructions](v5_rust.md#run-on-android). Adjust the local model directories as needed.

```bash
FRONTEND=models/gpt-sovits/V2Pro-quality
FAST=models/gpt-sovits/V5Turbo-quality
cargo build --release --example gpt_sovits_demo --example v5_bench
target/release/examples/gpt_sovits_demo --model-path "$FRONTEND" --v5-fast "$FAST" --stream \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --seed 42 --temperature 0.6 --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v5-stream.wav
target/release/examples/v5_bench "$FRONTEND" "$FAST" doc/audio/bailu-09.wav target/v5-stream/macs1 12 100
target/release/examples/v5_bench "$FRONTEND" "$FAST" doc/audio/bailu-09.wav target/v5-stream/macbase1
# Android after staging
adb shell "cd $R && LD_LIBRARY_PATH=$R ./v5_bench frontend fast bailu-09.wav phones1 24 100"
adb shell "cd $R && LD_LIBRARY_PATH=$R ./v5_bench frontend fast bailu-09.wav phonebase1"
```

Each device ran incremental, standard, standard, incremental in fresh processes with a separate warm-up. For pass two, reverse the command order and change the output suffix to 2. The [benchmark](../examples/v5_bench.rs) embeds [four original](benchmarks/v5-mandarin.txt) and [ten additional prompts](benchmarks/v5-heldout.txt). Both used the V2Pro Quality frontend, seed 42, temperature 0.6, top-k 4, top-p 0.9 and repetition penalty 1.35. M4 Pro (64 GB, macOS 27.3) used eight acoustic threads and two GPT decode threads. S25 Ultra (SM-S9380, Android 17) used arm64 with four shared intra-op threads and one inter-op thread. Spinning was disabled. Android reported thermal status 0 at run boundaries.

[112 paired observations](benchmarks/v5-streaming.csv) · [42 exploratory observations](benchmarks/v5-streaming-controls.csv). Times are milliseconds. Item numbers start at zero. Each row includes callback arrival times and corresponding PCM sample counts.
