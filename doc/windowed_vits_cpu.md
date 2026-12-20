# GPT-SoVITS v2Pro CPU study · 16 December 2026

**For a resident M4 Pro voice service,** use the windowed generator with the expanded text models. For 123.60 seconds of output, synthesis fell from 20.71 to 18.51 seconds. The main benefit is sustained throughput. The first callback arrived about 8 ms earlier at the median. The change preserves the trained weights and the 320 ms first audio block.

## What changed in PyTorch

The [generator](../patch/GPT_SoVITS/module/models_onnx.py) has five upsampling stages with strides 10, 8, 2, 2 and 2. Each stage averages three residual branches with kernels 3, 7 and 11. Each branch applies three pairs of convolutions. This gives 90 residual convolutions and 640 waveform samples per latent frame. The design follows [HiFi-GAN's residual generator](https://github.com/jik876/hifi-gan/blob/master/models.py). [GPT-SoVITS streaming](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/module/models.py) uses context around each requested interval.

Previously the streaming graph already cropped the flow and the generator input. The Rust client still discarded previously emitted audio at the left edge and four of six lookahead tokens at the right edge. Two lookahead tokens feed the crossfade. Computing all those edge samples through every upsampling stage is expensive.

The new PyTorch forward path accepts a two-element tensor of left and right frame counts. It trims intermediate features **after the first and second stages** and slices to the requested PCM interval after the output convolution. The encoder, flow, conditioning, latent noise and crossfade keep their original inputs. The Rust runtime detects the optional `stream_trim_frames` input and keeps the existing path for older graphs.

For a kernel of width 11, the widest residual branch has a radius of 5 × (1 + 3 + 5 + 3) = 60 positions. Working backward from the final convolution's radius of 3, each stage requires a previous-stage margin of `ceil((margin + 60 + padding) / stride)`. The five output margins are 15, 55, 46, 32 and 3. At the first two boundaries only the excess beyond 15 and 55 positions is removed. The full interval remains available for an ordinary render.

## Size and structure

The baseline is the expanded v2Pro streaming bundle derived from the original Quality export. Values below are measured file sizes. The exported graph files include constants and copies of shared weights.

| Subsystem | Expanded ONNX size | When it runs |
| --- | ---: | --- |
| Mandarin BERT | 1,142.0 MiB | 22 encoder layers, 132 dense projections per Mandarin span |
| G2PW | 605.8 MiB | 12 layers, 72 dense projections per queried text context |
| English G2P | 15.8 MiB | Encoder and decoder for English pronunciation |
| SSL, speaker embedding, prompt encoder, VITS reference | 624.2 MiB | Reference preparation, reusable across requests |
| T2S prefill | 304.1 MiB | Once per sentence, initializes the attention cache |
| T2S step | 300.5 MiB | Once per autoregressive decoding step |
| Streaming VITS | 169.3 MiB | Semantic and text encoders, reverse flow, waveform generator |

The expanded ONNX files total 3,161.7 MiB. Including dictionaries, the bundle is 3.16 GiB, versus 2.19 GiB for the original Quality bundle. The windowed bundle is also 3.16 GiB. The generator contains 15,441,968 floating-point weights and biases, about 58.9 MiB. Its high sample rate makes its compute cost disproportionate to its size.

**Storage opportunity.** I compared FP32 two-dimensional initializers of at least 512 × 512 elements in the prefill and step files by SHA-256, checking both orientations. 98 of 99 large step matrices also occur in prefill, totaling 292.0 MiB. A shared external weight file with consistent matrix orientation could reduce distribution size. Session prepacking and memory use would need separate measurement.

## Compute cost

One MAC denotes one multiply-accumulate. These analytical estimates cover dense projections, excluding activation, normalization, cache traffic and attention score products.

- A 24-layer T2S transformer with width 512 and feed-forward width 2,048 uses 24 × (4 × 512² + 2 × 512 × 2,048) = 75.50 million projection MACs per token. The 1,025-way output head adds 0.525 million. A 250-position prefill uses about 18.9 billion projection MACs. At 25 semantic tokens per second the step projections and head cost about 1.90 billion MACs per second of speech. The FP32 layer projections alone span 288 MiB per step. Actual memory traffic depends on cache reuse.
- For the first 8-token preview plus 6 lookahead tokens, VITS sees 28 latent frames. The original five sets of residual branches consume 2.31, 4.62, 2.31, 1.16 and 0.58 billion MACs. Stage two alone accounts for 41% of the original generator work.

The [PyTorch profiler](../scripts/profile_windowed_vits.py) counts convolution MACs from actual tensor lengths and packed weight shapes. It times the generator alone with eight CPU threads, two warmups, ten timed calls per variant, alternating order, and identical synthetic inputs. The target is the expanded generator with deployed weights.

| Window | Frames in / left / right | Original GMAC | Windowed GMAC | Reduction | PyTorch median ms, original → windowed |
| --- | --- | ---: | ---: | ---: | ---: |
| First block | 28 / 0 / 8 | 11.402 | 9.192 | 19.4% | 34.69 → 31.26 |
| Middle block | 47 / 11 / 8 | 19.137 | 13.752 | 28.1% | 49.50 → 37.71 |
| Sentence tail | 23 / 11 / 0 | 9.367 | 6.193 | 33.9% | 31.29 → 24.67 |
| Entire short reply | 26 / 0 / 0 | 10.588 | 10.588 | 0% | 33.02 → 32.86 |

## End-to-end results

Apple M4 Pro, 10 performance and 4 efficiency cores, Rust release build, CPU ONNX Runtime via ort 2.0.0-rc.13. Both bundles ran in the same benchmark binary. Each pass loaded the model and the bundled reference recording, warmed up once, then synthesized the same eight requests from the [desktop study](perf_record.md). Four paired passes ran in AB, BA, AB, BA order. Each used seed 42, temperature 0.6, top-k 4, top-p 0.9, repetition penalty 1.35, eight initial tokens, two decoder threads and eight threads for other graphs.

| Metric | Expanded | Windowed |
| --- | ---: | ---: |
| Median warm time to first nonempty PCM | 166.7 ms | 158.5 ms |
| 90th percentile warm time to first PCM | 194.5 ms | 187.5 ms |
| Median first VITS call | 57.8 ms | 50.6 ms |
| Sum of VITS calls | 16.81 s | 14.32 s |
| Total synthesis time | 20.71 s | 18.51 s |
| Aggregate real-time factor | 0.1676 | 0.1498 |
| Audio seconds per compute second | 5.97 | 6.68 |
| Minimum simulated playback headroom | 228 ms | 200 ms |
| Simulated underruns | 0 | 0 |

Synthesis finished earlier in 26 of 32 pairs. First PCM arrived earlier in 21. The 9.90-second long utterance took a median 1,424 ms before and 1,288 ms after. The 0.82-second reply went through a single full render and stayed near 146 ms. Adaptive scheduling produced 188 versus 185 callbacks. The results include that scheduling effect and normal desktop load variation.

The prefill median was about 38 ms per request and Mandarin text graph time about 25 ms in both runs. Preprocessing and decoding the first semantic tokens still precede the first VITS call. This explains the smaller TTFA gain. Decoder and VITS workers overlap, so their elapsed times cannot be summed to estimate end-to-end latency.

## Correctness and scope

The [fixed-noise check](../scripts/check_windowed_vits.py) replaces the random node in memory with an input for both graphs. With 18 real sentence segments from two semantic seeds (42 and 137), it compared whole renders, previews, intermediate windows and tails. **All 65 comparisons matched sample for sample** across 2,387,200 retained PCM values using Python ONNX Runtime 1.23.2. The separate PyTorch test had maximum absolute error 1.49 × 10⁻⁸. All 32 normal streaming pairs matched in duration. Normal synthesis draws fresh noise, and callback boundaries can vary with scheduling.

The measurements cover the M4 Pro, packed v2Pro generator and simulated playback. Android, audible speaker onset and listener ratings remain open. The graph requires the updated Rust runtime. Existing bundles stay usable.

## Reproduction

Run from the project root with the existing upstream Python environment. The exporter loads the repository's patched Generator and initializes it from the packed ONNX weights. It builds and validates a separate bundle.

```bash
export PYTHONPATH="$PWD:$PWD/gpt-sovits-upstream/GPT_SoVITS"
PY=gpt-sovits-upstream/.venv/bin/python
BASE=models/gpt-sovits/v2pro-expanded-stream
OUT=target/v2pro-windowed-$(date +%s)
"$PY" scripts/profile_windowed_vits.py "$BASE/vits.onnx" --repeats 10
"$PY" scripts/export_windowed_vits.py "$BASE" "$OUT"
```

For a single-text comparison, run the following command for each model directory. The first run warms up the inference sessions. The demo reports setup time separately.

```bash
for model in "$BASE" "$OUT"; do
  cargo run --release --example gpt_sovits_demo -- \
    --model-path "$model" --stream --block-tokens 8 --decoder-threads 2 \
    --ref-audio doc/audio/reference.wav --ref-text "$(cat doc/audio/reference.txt)" \
    --text '我会把这件事记下来，明天提醒你。' --seed 42 --temperature 0.6 \
    --run-count 5 --output "target/$(basename "$model").wav"
done
```

The demo's `--dump-qnn-inputs` flag captures the phones, semantic tokens and conditioning used by the CPU checker. Both the JSON and CSV paths below should be fresh.

```bash
target/release/examples/gpt_sovits_demo --model-path "$BASE" \
  --ref-audio doc/audio/reference.wav --ref-text "$(cat doc/audio/reference.txt)" \
  --text '我会把这件事记下来，明天提醒你。' --seed 42 --temperature 0.6 \
  --decoder-threads 2 --dump-qnn-inputs target/inputs.json
"$PY" scripts/check_windowed_vits.py "$BASE/vits.onnx" "$OUT/vits.onnx" \
  target/inputs.json target/parity.csv
```
