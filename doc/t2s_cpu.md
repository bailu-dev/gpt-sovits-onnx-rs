# GPT-SoVITS CPU experiments · 18 December 2026

**Use the incremental FP32 bundle for streaming with the updated Rust runtime.**
The [export command](../scripts/README.md#增量流式推理) combines compact T2S with sentence-level SoVITS conditioning. The standalone compact bundle retains the previous VITS interface.

## Integrated streaming results

The Rust renderer prepares 20 text and speaker tensors during semantic decoding. It reuses the ONNX Runtime outputs by reference until the sentence ends. When the render queue is busy, the first block fills the cache. The cache belongs to the active synthesis worker and is released on cancellation. Semantic states, latent noise, flow and crossfades still follow the growing prefix.

We compared the incremental bundle with compact FP32 using four passes of the same eight Bailu inputs per bundle. The run order was compact then incremental, reversed twice, then compact first again. Both use the optimized prefill and shared weights. These are fresh controls for the integrated runtime.

| Metric | Compact FP32 | Incremental FP32 |
| --- | ---: | ---: |
| Median warm TTFA | 151.4 ms | 146.9 ms |
| P90 warm TTFA | 168.0 ms | 163.4 ms |
| Total synthesis time for 125.2 s | 17.67 s | 16.47 s |
| Aggregate RTF | 0.1411 | 0.1316 |
| Adaptive PCM callbacks | 188 | 153 |
| Minimum simulated playback headroom | 249 ms | 174 ms |
| Simulated underruns | 0 | 0 |

First PCM arrived earlier in 25 of 32 pairs and synthesis finished earlier in 29. The 6.8% total time reduction includes the changed adaptive block schedule. A preliminary version that deferred all conditioning to the first render measured 152.7 ms TTFA against its own 147.5 ms control. Overlapping conditioning with the initial GPT steps recovered that latency.

The first two passes also included the original windowed bundle. In those 16 matched requests per variant, windowed, compact and incremental median TTFA were 156.0, 148.6 and 144.3 ms respectively. The full incremental bundle occupies 2,946 MiB, about 292 MiB smaller than windowed. The 55 MiB conditioning graph contains weights moved from the former 169 MiB VITS decoder.

The quality and compact export routes produced byte-identical incremental bundles. The 18 semantic inputs from two seeds matched compact FP32. All 65 fixed-noise PCM checks matched exactly across 2,402,560 samples. Rust logs recorded 36 conditioning calls for 36 measured sentences. Additional tests covered early cancellation, reference restore and switching, plus compatibility with the shared thread pool at compile time. Measurements cover M4 Pro CPU synthesis through the PCM callback.

To repeat the waveform check, use `--dump-qnn-inputs` as described in the [windowed study](windowed_vits_cpu.md#reproduction), then pass the compact and incremental `vits.onnx` paths to `scripts/check_windowed_vits.py`. The checker loads `vits_condition.onnx` beside the incremental decoder.

## Measured effect of the compact export

The [exporter](../scripts/optimize_t2s_cpu.py) takes a windowed v2Pro bundle and creates a new bundle. Both use the [existing shared KV cache](../src/t2s_cache.rs). Text models, voice, sampling settings and the waveform generator stay fixed.

| Metric | Windowed FP32 | Compact FP32 |
| --- | ---: | ---: |
| Median GPT prefill time per request | 37.42 ms | 30.42 ms |
| Median warm TTFA | 153.85 ms | 146.58 ms |
| P90 warm TTFA | 181.25 ms | 170.16 ms |
| Synthesis time for 125.2 s of speech | 17.53 s | 16.98 s |
| Aggregate real-time factor | 0.1400 | 0.1356 |
| Median peak process RSS | 4,969 MiB | 4,962 MiB |
| Full bundle on disk | 3,237.95 MiB | 2,945.96 MiB |

First audio arrived earlier in 31 of 32 matched requests. The 3.1% synthesis time reduction includes variation in desktop load and adaptive block scheduling. Peak RSS was similar because the two sessions still process their own weights.

**Prefill.** The [PyTorch mask](../patch/GPT_SoVITS/AR/models/t2s_model_onnx.py#L129) always leaves the diagonal visible. With finite input scores, each attention row has at least one finite entry. The exporter checks that mask structure and removes the 24 IsNaN and Where pairs that handle fully masked rows after softmax. It retains the original mask and FP32 arithmetic. This optimization assumes finite scores. The original fallback also handled NaNs from other sources.

**Size.** The exporter matches FP32 matrix shapes and SHA-256 hashes in both orientations. It writes common bytes once using [ONNX external data](https://onnx.ai/onnx/repo-docs/ExternalData.html). Constant transposes restore the step graph's orientation. Both decoder files use the adjacent `t2s_shared.data` file. The prefill and step files plus that sidecar total 312.6 MiB, down from 604.6 MiB.

**Verification.** Across 18 sentence segments from two seeds, all phones, semantic tokens and speaker conditioning matched. Five synthetic tests with (text, prompt) lengths (1, 1), (12, 170), (52, 170), (140, 170) and (400, 300) produced identical finite logits and 48 KV tensors each in CPU ONNX Runtime. The final export matched the benchmarked T2S files byte for byte. Normal VITS noise still varies across runs.

## Separate experiments

Each comparison below uses the windowed baseline from the same group of runs. The eight inputs include two sentences in the last request, so the per-request prefill metric sums both calls. The RTF divides total synthesis time by total rendered duration. A lower value means faster synthesis.

| Variant | Requests | Median prefill | Median TTFA | RTF | Exact sequences out of 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windowed control for prefill simplification | 32 | 36.7 ms | 152.2 ms | 0.1337 | 18 |
| Simplified prefill alone | 32 | 30.5 ms | 145.8 ms | 0.1327 | 18 |
| Windowed control for weight sharing | 16 | 37.1 ms | 150.4 ms | 0.1347 | 18 |
| Shared weights alone | 16 | 36.9 ms | 151.5 ms | 0.1354 | 18 |
| Windowed control for quantization | 16 | 36.6 ms | 153.2 ms | 0.1327 | 18 |
| INT8 prefill | 16 | 43.1 ms | 162.6 ms | 0.1359 | 9 |
| INT8 step | 16 | 36.5 ms | 139.7 ms | 0.1248 | 10 |
| INT8 prefill and step | 16 | 41.7 ms | 144.5 ms | 0.1263 | 6 |
| INT4 step | 16 | 36.0 ms | 132.4 ms | 0.1252 | 0 |

The [dynamic INT8](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) variants quantize 96 constant-weight transformer projections per selected stage with per-channel signed weights. The [INT4 step](../scripts/step_decoder.py) uses 32-element blocks. The output head stays FP32. The [previous mixed experiment](perf_record.md) also changed text graphs. Here the text graphs stayed fixed.

Two additional passes per variant ran semantic generation alone with the demo's `--dump-qnn-inputs` mode. With the first utterance reserved for warmup, total step-loop time divided by actual decoder calls, including the stopping step, was 3.15 ms for FP32 (1,430 calls), 2.06 ms for INT8 (1,442) and 1.89 ms for INT4 (1,452). The corresponding step graphs occupy 300.5, 85.2 and 57.5 MiB. This measures decoding speed including sampling and cache handling. Memory bandwidth was inferred from weight size. Different token sequences changed audio durations, and listening quality remains unmeasured.

## Incremental SoVITS

- **Text and speaker features.** A Python ONNX Runtime prototype split out 20 tensors determined entirely by the sentence and speaker, including text attention keys and values and flow conditioning. On 41 windows from nine segments the median total time for the encoder and flow fell from 504 to 407 ms, including about 22 ms to initialize the cache once per sentence across all nine sentences. This is a 19% reduction for that portion of VITS. The integrated results above measure this cache in the full Rust streaming pipeline.
- **Semantic history.** With six lookahead tokens excluded, extending the semantic prefix changed earlier encoder means in all 32 extensions. Reusing the previous semantic states would change the model output.
- **Progressive flow cropping.** The current graph already keeps up to 32 left frames. Trimming that history to 24, 16 and 8 frames after successive coupling blocks gave a median isolated time of 501 ms. In 16 streaming requests per variant, TTFA moved from 155.0 to 154.6 ms and RTF from 0.1453 to 0.1416. Across 65 fixed-noise PCM checks the maximum absolute difference was 1.37 × 10⁻⁶. The small timing effect makes text and speaker caching the stronger next experiment.

The isolated test uses 14 initial tokens, then extends by 20 at a time with a final tail. It fixes noise per comparison, uses eight threads with spinning disabled and alternates order. Each of three passes averages three timed runs after a warmup. Both prototypes produced exactly the same latent tails as the baseline on these 41 windows.

## Method and reproduction

Apple M4 Pro, release Rust build at `9017559`, CPU ONNX Runtime, two decoder threads and eight for other sessions. The [Bailu corpus and settings](perf_record.md) use reference 09, seed 42, temperature 0.6, top-k 4, top-p 0.9, repetition penalty 1.35 and eight initial tokens. Each process warms up once and runs eight requests. TTFA ends at the first nonempty PCM callback. The semantic check also uses seed 137. All streaming runs had zero simulated underruns.

Each group runs forward and then in reverse order. Group 1 includes windowed, simplified prefill, INT8 prefill, INT8 step, INT8 both and INT4 step. Group 2 includes shared, compact, windowed and simplified prefill. Group 3 includes windowed, cropped flow and compact. The primary comparison pairs the compact and windowed runs from groups 2 and 3. Current text preprocessing produces 31.30 seconds per FP32 pass, so comparisons use fresh controls.

See the [export commands](../scripts/README.md#压缩-t2s-流式包). For a single-input timing check run the following once per bundle, using the first call as warmup.

```bash
cargo run --release --example gpt_sovits_demo -- \
  --model-path models/gpt-sovits/v2pro-compact-stream --stream --block-tokens 8 \
  --decoder-threads 2 --ref-audio doc/audio/bailu-09.wav \
  --ref-text "$(cat doc/audio/bailu-09.txt)" --seed 42 --temperature 0.6 \
  --text '我会把这件事记下来，明天提醒你。' --run-count 5 --output target/compact.wav
```
