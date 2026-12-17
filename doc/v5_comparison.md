# V5 Turbo Quality and V2Pro on CPU

**V2Pro Mobile delivered the earliest audio on both devices.** On the S25 Ultra it started in 304 ms on average and used 211 MiB less peak RAM than incremental V5. Standard V5 led the speaker similarity check on the harder Mac prompts. The small differences in transcription scores depend on the text and recognizer.

**Quality** is the current V5 Turbo export. The five graphs in `V5Turbo-quality/` use the [Fast two-step sampler](v5_turbo.md#reproduce) and share the `V2Pro-quality/` frontend and GPT. Both V5 playback modes use these same weights. Standard waits for all semantic tokens in each segment. [Incremental](v5_streaming.md) starts rendering during GPT decoding and shortens the acoustic prompt from 240 to 100 frames. The CLI selects V5 with `--v5-fast <directory>` and enables incremental playback with `--stream`.

## Matched Mac and S25 runs

Each row covers two passes of the same [four original](benchmarks/v5-mandarin.txt) and [ten additional](benchmarks/v5-heldout.txt) Mandarin prompts on 18 December 2026. The two model families ran in separate sessions with identical text, sampling parameters, reference and timing rules. The [25-prompt V2Pro tests](perf_record.md) use different text and pause settings.

| Device | Preset and mode | Mean TTFA | Aggregate RTF ↓ | Peak RSS | ASR edits ↓ | Speaker cosine ↑ |
|---|---|---:|---:|---:|---:|---:|
| M4 Pro | V2Pro Mobile | 141 ms | 0.111 | 2,944 MiB | 4/214 | 0.7825 |
| M4 Pro | V2Pro Quality | 163 ms | 0.151 | 3,383 MiB | 3/214 | 0.7892 |
| M4 Pro | V5 Quality incremental | 271 ms | 0.324 | 2,957 MiB | 4/214 | 0.7602 |
| M4 Pro | V5 Quality standard | 828 ms | 0.285 | 3,115 MiB | 2/214 | 0.7874 |
| S25 Ultra | V2Pro Mobile | 304 ms | 0.288 | 2,173 MiB | 5/214 | 0.7867 |
| S25 Ultra | V2Pro Quality | 600 ms | 0.542 | 2,614 MiB | 3/214 | 0.7948 |
| S25 Ultra | V5 Quality incremental | 1,131 ms | 0.898 | 2,384 MiB | 2/214 | 0.7654 |
| S25 Ultra | V5 Quality standard | 2,615 ms | 0.892 | 2,387 MiB | 2/214 | 0.7908 |

V2Pro Quality and both V5 modes produced identical durations per prompt on each device. Simulated playback started with the first callback. One incremental V5 request on the S25 had three gaps totaling 110 ms. All other requests played continuously in simulation.

| Files on disk | Output | Size |
|---|---:|---:|
| V2Pro Mobile | 32 kHz | 1,187 MiB |
| V2Pro Quality | 32 kHz | 1,246 MiB |
| V5 Turbo Quality with just the required V2Pro frontend and GPT files | 48 kHz | 1,343 MiB |
| Additional acoustic graphs alongside an installed V2Pro Quality bundle | 48 kHz | 415 MiB |

[All 224 observations](benchmarks/v5-comparison.csv) include timing and process peak RSS. Quality measurements use the first pass only. Run names begin with `mac` or `phone` and end with the pass number. The middle part identifies V2Pro `mobile` or `quality`, V5 incremental `s` or V5 standard `base`.

## Harder Mac examples

One warm pass of [nine prompts](benchmarks/v5-complex.txt) tested polyphonic words, dates and prices, switching languages, dialogue, a tongue twister and long narration.

| Preset and mode | Mean TTFA | Median TTFA | Aggregate RTF ↓ | ASR edits ↓ | Speaker cosine ↑ |
|---|---:|---:|---:|---:|---:|
| V2Pro Mobile | 152 ms | 147 ms | 0.097 | 6/250 | 0.8311 |
| V2Pro Quality | 217 ms | 172 ms | 0.136 | 5/250 | 0.8466 |
| V5 Quality incremental | 334 ms | 308 ms | 0.319 | 5/250 | 0.8387 |
| V5 Quality standard | 1,095 ms | 904 ms | 0.271 | 4/250 | 0.8580 |

**Listen for the first spoken word** in “雨停了。巷子里只剩下屋檐滴水的声音。” Mobile starts directly with the line. The three modes sharing the Quality GPT start with audible breaths, so the first word arrives later than the first PCM callback.

[Reference](audio/bailu-09.wav) · [V2Pro Mobile](audio/v5/rain-mobile.wav) · [V2Pro Quality](audio/v5/rain-quality.wav) · [V5 incremental](audio/v5/rain-stream.wav) · [V5 standard](audio/v5/rain-fast.wav)

- On the unpunctuated train sentence, V2Pro Quality and both V5 modes generated 13.8 s. First PCM arrived at 195 ms for V2Pro Quality, 542 ms for incremental V5 and 2,395 ms for standard V5.
- All four preserved the order date, time and prices. Standard V5 produced 1.2 seconds of audio at 498 ms and the next chunk at 2,276 ms, leaving a simulated 578 ms gap. The three streaming configurations had zero simulated gaps on these nine prompts.
- The ASR column covers six Mandarin lines. The order, mixed English and tongue twister were scored separately in the [36 detailed observations](benchmarks/v5-complex.csv) because written forms can differ from spoken forms. Four edits common to every mode were homophones in context, three 她 → 他 and one 得 → 的. Speaker cosine covers all nine recordings. These checks use one voice and one seed.

## Reproduce

Start with the [Quality export](v5_turbo.md#reproduce) and both V2Pro bundles. The benchmark accepts a dash for the acoustic directory to select the V2Pro bundle’s own streaming decoder.

```bash
cargo build --release --example v5_bench
bench=target/release/examples/v5_bench
root=models/gpt-sovits
ref=doc/audio/bailu-09.wav
out=target/v5-comparison
"$bench" "$root/V2Pro-mobile" - "$ref" "$out/mobile" --complex
"$bench" "$root/V2Pro-quality" - "$ref" "$out/quality" --complex
"$bench" "$root/V2Pro-quality" "$root/V5Turbo-quality" "$ref" "$out/stream" 12 100 --complex
"$bench" "$root/V2Pro-quality" "$root/V5Turbo-quality" "$ref" "$out/fast" --complex
```

Omit `--complex` for the 14-prompt set. Use 24 initial tokens on Android. Each process runs a separate warm-up. V2Pro starts with eight tokens. Its VITS graph draws internal noise with `RandomNormalLike`, so fresh runs can vary even with a fixed GPT seed. The [device setup](v5_rust.md#run-on-android) and [sampling settings](v5_streaming.md#reproduce) match the V5 benchmarks. TTFA measures submission through first nonempty PCM. RTF divides total synthesis time by total audio duration with added pauses set to zero. Timings in the CSVs use milliseconds and prompt indices start at zero. Qwen3-ASR-0.6B Q8_0 transcribed the audio at 16 kHz, with punctuation and spacing removed for scoring. The V2Pro speaker encoder compared each clip against Bailu-09.
