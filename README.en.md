# GPT-SoVITS ONNX RS

[简体中文](Readme.md) · **English**

**Voice cloning and streaming text-to-speech in Rust, running locally on your CPU.**

Provide a short recording and its transcript. [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) can then read new text in the same voice. With streaming, your app can play the first words while the model generates the rest.

This project includes ONNX export tools, a Rust library and a command-line demo. The library uses ONNX Runtime on x86-64 and arm64 CPUs.

[Hear the reference voice](doc/audio/bailu-09.wav) · [Listen in four languages](#audio-samples) · [Compare models](#cpu-benchmarks) · [Android](#build-and-run-on-android) · [Rust API](#rust-api)

## Which model should I use?

| Model | Best for | Setup |
|---|---|---|
| [V2Pro Quality](#quick-start) · 32 kHz | First-time setup and desktop use | Download one bundle |
| [V2Pro Mobile](#quick-start) · 32 kHz | Low-latency conversation | Download the smaller bundle |
| [V5 Turbo Quality](#v5-turbo) · 48 kHz | Narration and streaming | Reuse V2Pro Quality and export the V5 audio models |

## V2Pro

### Quick start

This example generates `v2pro.wav` using the bundled [recording](doc/audio/bailu-09.wav) and [transcript](doc/audio/bailu-09.txt). Run both blocks in the same shell from the repository root. On macOS, install stable Rust, CMake, Xcode Command Line Tools and `uvx`.

**1. Download a model bundle.** Leave `PRESET=quality` for the default model or change it to `PRESET=mobile` for the smaller bundle.

```bash
PRESET=quality
MODEL_ROOT="$PWD/models/gpt-sovits"
MODEL_DIR="$MODEL_ROOT/V2Pro-$PRESET"
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --include "V2Pro-$PRESET/**" --local-dir "$MODEL_ROOT"
```

**2. Generate speech.** The demo saves the completed recording in the current directory.

```bash
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --stream --block-tokens 8 --seed 42 \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v2pro.wav
```

To use your own voice, point `--ref-audio` to a 3–10 second mono PCM16 WAV and put the words spoken in that recording in `--ref-text`. The new sentence goes in `--text`.

Keep the [downloaded bundle](https://huggingface.co/mikv39/gpt-sovits-onnx-custom) together, including its shared `.data` files. For whole-utterance synthesis, see the [setup for `vits_non_streaming.onnx`](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#run).

[Run V2Pro Mobile on Android](#run-the-cli-on-a-device) · [Export V2Pro weights](scripts/README.md#v2pro) · [V2Pro Rust API](#v2pro-api)

### Audio samples

All four samples use the project's Bailu reference recording and the V2Pro
Quality bundle in streaming mode. The Cantonese sample uses `--lang yue`.

| Language | Text | Audio |
| --- | --- | --- |
| Mandarin | 雨停以后，我们沿着河边慢慢走。远处灯塔的光，照在安静的水面上。 | [Listen to WAV](doc/audio/mandarin.wav) |
| Cantonese | 雨停咗之後，我哋沿住河邊慢慢行。遠處燈塔嘅燈光，照住靜靜嘅水面。 | [Listen to WAV](doc/audio/cantonese.wav) |
| English | After the rain stopped, we walked slowly along the river. The lighthouse cast its light across the quiet water. | [Listen to WAV](doc/audio/english.wav) |
| Japanese | 雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。 | [Listen to WAV](doc/audio/japanese.wav) |

<details>
<summary>How V2Pro streams speech on a CPU</summary>

- **Start playback sooner.** GPT generates speech tokens while VITS converts earlier tokens into audio. The runtime adjusts the next chunk size based on how much audio remains in the playback buffer.
- **Reuse previous work.** GPT keeps its attention cache across tokens. Both presets compute text and speaker features once per sentence. Keep the model loaded to reuse the active voice in memory across requests.
- **Reduce memory use.** Quality shares FP32 weights between GPT’s two decoding stages. Mobile can use INT4 weights for the per-token projections.

[Export settings](scripts/README.md#android-cpu-低延迟导出) · [Incremental inference](scripts/README.md#增量流式推理) · [CPU measurements](doc/t2s_cpu.md#current-presets-on-mac-m4-pro-and-galaxy-s25-ultra)

</details>

## V5 Turbo

V5 Turbo reuses V2Pro Quality to process text and generate speech tokens. Its own diffusion transformer and vocoder turn those tokens into 48 kHz audio. If you already have V2Pro Quality, the five additional files take **415 MiB**.

### Run V5 Turbo

1. Point `--model-path` at `V2Pro-quality/`. Use the [V2Pro download command](#quick-start) with `PRESET=quality` if needed.
2. [Export the V5 acoustic models](doc/v5_turbo.md#reproduce) and pass the resulting `V5Turbo-quality/` directory to `--v5-fast`.
3. Run the example from the repository root to create `v5.wav`.

```bash
MODEL_DIR="$PWD/models/gpt-sovits/V2Pro-quality"
V5_DIR="$PWD/models/gpt-sovits/V5Turbo-quality"
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --v5-fast "$V5_DIR" \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --seed 42 --temperature 0.6 \
  --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v5.wav
```

### Choose a playback mode

Both modes use the same **Quality** files. The flag `--v5-fast` selects the two-step sampler.

| Mode | CLI | First audio callback |
|---|---|---|
| Standard | Use the command above | Once GPT finishes the current text segment |
| Incremental | Add `--stream` | As soon as the first block is ready, even mid-sentence |

For long sentences, incremental mode can start much sooner. It uses one second of acoustic reference by default. Standard mode uses up to 2.4 seconds and scored higher on [voice similarity](doc/v5_streaming.md#speech-quality) in our tests.

[Run V5 on Android](doc/v5_rust.md#run-on-android) · [V5 Rust API](#v5-turbo-api) · [Shared files and model-specific reference data](doc/v5_rust.md#runtime-integration)

## CPU benchmarks

**V2Pro Mobile returned the first audio in 141 ms on the Mac M4 Pro and 304 ms on the Galaxy S25 Ultra.** Each device ran the same 14 Mandarin prompts twice per configuration after warm-up.

| Model | Mac TTFA | Mac RTF | S25 TTFA | S25 RTF |
|---|---:|---:|---:|---:|
| V2Pro Quality | 163 ms | 0.151 | 600 ms | 0.542 |
| V2Pro Mobile | 141 ms | 0.111 | 304 ms | 0.288 |
| V5 Turbo Quality · standard | 828 ms | 0.285 | 2,615 ms | 0.892 |
| V5 Turbo Quality · incremental | 271 ms | 0.324 | 1,131 ms | 0.898 |

- **Time to first audio (TTFA)** measures the average delay from text submission to the first audio callback. A breath or pause can come before the first word.
- **Real-time factor (RTF)** divides total synthesis time by total audio duration. An RTF of 0.3 means three seconds of processing for ten seconds of speech.

On the S25, one of 28 incremental V5 requests had simulated playback gaps totaling 110 ms. The [full comparison](doc/v5_comparison.md) covers memory use, pronunciation and voice similarity. A separate [Mac test](doc/v5_comparison.md#harder-mac-examples) covers nine harder prompts.

### V2Pro Mobile in the Bailu server

The server test timed local HTTP requests through delivery of the first PCM bytes.
Each build ran 25 Mandarin prompts twice after warm-up. The server prioritizes
the first render when the opening sentence fits in one block.

| Device | Decoder setting | Opening tokens | Mean first audio before → after | Aggregate RTF before → after |
|---|---|---:|---:|---:|
| [Mac M4 Pro](doc/v2_mobile_server.md) | 8 → 2 decoder threads | 24 | 249 → 174 ms | 0.114 → 0.090 |
| [Galaxy S25 Ultra](doc/v2_mobile_s25.md) | 4 shared threads in both builds | 16 | 429 → 402 ms | 0.233 → 0.235 |

On the S25 Ultra, all 20 replies with short opening sentences started earlier,
by 60 ms on average. A separate two-thread decoder averaged 413 ms across all
50 requests. The Android server keeps the shared pool.

<details>
<summary>V2Pro only · 25-prompt performance and phone audio checks</summary>

This separate run uses different prompts and includes added pauses in the audio duration.

On December 18, 2026, both devices used the same incremental V2Pro bundles and
Bailu 09 reference. Each preset ran the same 25 Mandarin prompts twice after
warm-up, starting with 8 semantic tokens. Quality is the default preset.

| Device | Preset | Mean TTFA | P90 TTFA | Aggregate RTF | Speed vs. real time | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mac M4 Pro | Mobile | 153 ms | 227 ms | 0.083 | 12.0× | 3,081 MiB |
| Mac M4 Pro | Quality | 195 ms | 283 ms | 0.122 | 8.2× | 3,549 MiB |
| Galaxy S25 Ultra | Mobile | 371 ms | 465 ms | 0.266 | 3.8× | 2,218 MiB |
| Galaxy S25 Ultra | Quality | 750 ms | 953 ms | 0.518 | 1.9× | 2,649 MiB |

TTFA measures time from text submission to the first nonempty PCM callback.
Aggregate RTF divides total synthesis time by total audio duration. Lower is faster.
The Mac used `--stream --block-tokens 8 --decoder-threads 2`. The phone used a
shared four-thread ORT pool. Peak RSS is the higher of the two standalone inference
process peaks and includes reference processing. All 200 requests completed with
zero simulated playback underruns.

### Galaxy S25 Ultra audio quality

**We recommend [Mobile](scripts/README.md#压缩-mobile-模型包) for real-time conversation on the S25 Ultra.**
It delivered the first PCM chunk 380 ms earlier on average and used 431 MiB less
peak memory than Quality. The two presets differed by just two transcription
edits across 1,822 reference characters.

| Preset | ASR character error rate | Mean speaker cosine similarity | Same prompt on the S25 |
| --- | ---: | ---: | --- |
| Mobile | 1.32% (24/1,822) | 0.8495 | [Listen to WAV](doc/audio/s25-mobile.wav) |
| Quality | 1.21% (22/1,822) | 0.8553 | [Listen to WAV](doc/audio/s25-quality.wav) |

The phone generated 50 clips per preset. On the Mac, we transcribed them with
Qwen3-ASR and compared each speaker embedding from `sv.onnx` with the Bailu 09
reference. Recognition errors also affect the character error rate. In both
samples, “坐一会儿” sounds like “坐一块”.

A later [V2Pro Mobile pronunciation study](doc/v2_mobile_pronunciation.md)
covers the corrected reading of “一会儿”, spoken numbers and explicit pauses.
Both devices passed all 72 tests. The report includes
[per-utterance results](doc/benchmarks/v2-mobile-pronunciation.csv).

### Short Mandarin phrases with V2Pro Mobile on Mac

Streaming and whole-utterance synthesis now retain the first semantic token,
about 40 ms of audio. In a [200-prompt comparison on M4 Pro](doc/v2_mobile_mac_p0.md),
the transcription error rate fell from 2.50% to 2.21% across 176 Mandarin prompts.
On 23 difficult initial-consonant examples, first-character matches rose from
13 to 14 while exact transcripts held at 12. The Mobile quantization settings
remain unchanged.

[Full report](doc/perf_record.md) · [Per-request timings](doc/benchmarks/streaming.csv) · [Transcripts and audio metrics](doc/benchmarks/s25-audio.csv)

</details>

## Supported features

| Feature | Support |
| --- | --- |
| Models | V2Pro and V5 Turbo support CPU streaming on macOS and Android. The VITS runtime also supports whole-utterance synthesis with v2 and V2ProPlus. |
| Languages | Mandarin, English, Japanese, and automatic mixed-language reading. For Cantonese, use `--lang yue` in the CLI or `LangId::AutoYue` in Rust. |
| Output | Chunked or whole-utterance PCM through the Rust API. The CLI writes WAV files. |
| Platforms | x86-64 and arm64 CPUs. The Android example targets `arm64-v8a`. |
| Reference voices | Change the reference WAV and transcript at runtime. V2Pro uses `sv.onnx` for speaker features. V5 uses `reference_audio.onnx`. |

### English and Chinese in the same sentence

Use the default `--lang auto` for text such as `请用OpenAI的API测试GPT-4。`
Capitalization guides pronunciation. The engine spells out `AI`, `IT`, and
`US`, reads `it` and `us` as words, and keeps the dictionary pronunciation
of `NASA`. For an ambiguous abbreviation, separate the letters with spaces
to request individual letter names, as in `N A S A`.

Numbers follow nearby words and units. For example, `2台电脑` starts with
`两台`, and `Windows 11` keeps the English number inside a Chinese sentence.
In `内存是16GB`, the voice reads `十六` followed by the letters G and B.
In `Use 16GB of RAM`, it says “sixteen gigabytes.” Version numbers such as
`v2.1.3` keep both points, and codes such as `A007` keep both zeros.
In Mandarin, the voice reads `20-30 分钟` as “二十到三十分钟” and `80km/h`
as “每小时八十千米”.

For long Mandarin–English sentences, streaming and whole-utterance synthesis
estimate the spoken length and prefer short pauses at commas. With little
punctuation, the splitter looks for language changes and word boundaries.
Place a comma where you want a pause in a long instruction or narration.

With a Mandarin reference voice, a short pause helps separate English
phrases and labels such as `Settings` and `Save Changes` from nearby Mandarin.
The same cues apply to mixed input in `auto` mode with other voices.

For device setup instructions, include the label next to the value.

| Input | Spoken form |
|---|---|
| `配对码是 482-019` | 配对码是四八二，零一九 |
| `Pairing code AB-0079` | Pairing code A B, zero zero seven nine |
| `IMEI 490154203237518` | I M E I four nine zero, one five four, two zero three, two three seven, five one eight |
| `https://example.com/pair?code=007` | H T T P S colon double slash example dot com slash pair question mark code equals zero zero seven |

Numeric codes follow the local language. Alphanumeric codes and web
addresses use English. Each group in a spaced or hyphenated code gets
a short pause. A continuous 15-digit IMEI is read in five groups of three.

### Reading math aloud

Put a few words in the desired language next to a plain-text expression.
For example, `请计算 12 ÷ 3 = 4。Now 2^3 = 8.` reads the first equation in
Mandarin and the second in English. A standalone numeric equation defaults
to Mandarin. Latin variables favor English when there is no surrounding text.

| Input | Spoken form |
|---|---|
| `比例是 3/4` | 比例是四分之三 |
| `The fraction is 3/4` | The fraction is three quarters |
| `Check x² + y² = z²` | Check X squared plus Y squared equals Z squared |
| `请计算 √16 = 4` | 请计算根号十六等于四 |

Use `÷` or a spaced slash for explicit division. Both `x^2` and `x²`
express a power. In ordinary text such as `你好^世界`, the caret marks a pause.

### Japanese and mixed-language input

Install the NAIST-JDic dictionary in the frontend directory (`MODEL_DIR`) before
synthesizing Japanese. The script downloads and verifies a pinned release,
then extracts it into `g2p_ja/`. The Rust runtime loads it when needed.
For V5, set `MODEL_DIR` to the V2Pro Quality directory and replace `--block-tokens 8` in this V2Pro example with `--v5-fast "$V5_DIR"`.

```bash
./scripts/prepare_japanese_dictionary.sh "$MODEL_DIR"
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --stream --block-tokens 8 --seed 42 --lang ja --ref-lang auto \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text '雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。' \
  --output japanese.wav
```

In `--lang auto`, Han-only lines default to Mandarin. Kana gives ambiguous
Han characters on the same line a Japanese reading. When the text also
contains recognizable Chinese words or characters, punctuation and quotes
help separate the languages. For example, in `他说「東京に行きます」然后走了。`
the quoted phrase uses Japanese. English words and labels like `GPT-4`
keep their English readings.

For ambiguous passages, put Mandarin and Japanese on separate lines.
Use `--lang ja` to read all Han characters as Japanese, including short text
such as 「大丈夫」. Use `--lang yue` for Cantonese with English or Japanese
phrases. The reference transcript has its own `--ref-lang` option,
which defaults to `auto`. In Rust, use `LangId::Auto` or `LangId::Japanese`.
[Dictionary release](https://github.com/jpreprocess/jpreprocess/releases/tag/v0.15.0)

## Build and run on Android

### V2Pro Mobile

The [Android TTS Demo](https://github.com/bailu-dev/gpt-sovits-android-tts/blob/main/README.en.md) is a
Kotlin and Compose Material 3 app for the V2Pro Mobile bundle. Enter text,
switch reference voices, compare streaming and whole-utterance inference times,
or set it as the Android system TTS engine. Its README covers building the APK
and installing the models.

#### Run the CLI on a device

You need stable Rust, CMake, native build tools, the Android NDK, `curl`, `unzip`,
and `adb`. The build host can be macOS or x86-64 Linux. The target is
`arm64-v8a` with API level 28. Use `uvx` to download the ready-to-use `V2Pro-mobile/`
bundle. It reuses sentence features through `vits_condition.onnx` and shares
weights through `vits_shared.data`. For custom weights, see the
[export guide (Chinese)](scripts/README.md#从权重导出).

```bash
MODEL_ROOT="$PWD/models/gpt-sovits"
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --include 'V2Pro-mobile/**' --local-dir "$MODEL_ROOT"
MODEL_DIR="$MODEL_ROOT/V2Pro-mobile"

rustup target add aarch64-linux-android
export ANDROID_NDK_ROOT=/path/to/android-ndk
./build_for_android.sh

adb devices
DEVICE_DIR=$(adb shell 'mktemp -d /data/local/tmp/gpt-sovits.XXXXXX' | tr -d '\r')
adb push target/android/gpt_sovits_demo "$DEVICE_DIR/gpt_sovits_demo"
adb push target/android/lib "$DEVICE_DIR/lib"
adb push "$MODEL_DIR" "$DEVICE_DIR/models"
adb push doc/audio/bailu-09.wav "$DEVICE_DIR/ref.wav"
adb shell "chmod 700 '$DEVICE_DIR/gpt_sovits_demo'"
adb shell "LD_LIBRARY_PATH='$DEVICE_DIR/lib' '$DEVICE_DIR/gpt_sovits_demo' \
  --ort-library '$DEVICE_DIR/lib/libonnxruntime.so' --model-path '$DEVICE_DIR/models' \
  --ref-audio '$DEVICE_DIR/ref.wav' --ref-text '$(cat doc/audio/bailu-09.txt)' \
  --stream --text 'This speech was generated on an Android device.' --output '$DEVICE_DIR/speech.wav'"
adb pull "$DEVICE_DIR/speech.wav" target/android/speech.wav
```

The build script provides the CLI, the full ONNX Runtime 1.30.0 library,
`libc++_shared.so`, and a whole-utterance JNI example. Device tests used NDK r29
(29.0.14206865). Use `--output-dir` to set the output location and
`--archive-dir` to reuse downloaded archives.
[Android app integration (Chinese)](scripts/README.md#android-app-接入)

### V5 Turbo on Android

Follow the [V5 device guide](doc/v5_rust.md#run-on-android) to copy the shared Quality frontend and the five V5 graphs. The native CLI uses `--model-path` and `--v5-fast` just as it does on the desktop. Add `--stream` for incremental output.

## Rust API

### V2Pro API

Open a model bundle with `TTSModel::from_bundle` and prepare the reference
audio with `process_reference_sync`. Load the bundle's sampling settings
with `InferParams::from_bundle`.

| Output | VITS graph | API |
| --- | --- | --- |
| Streaming | Streaming VITS with `stream_start_frame` | `synthesize_token_chunks_sync` delivers `WavSpec` and PCM to a callback |
| Whole utterance | Standard VITS | `synthesize_sync` returns `(WavSpec, Vec<f32>)` |
| Qualcomm HTP | Standard CPU VITS and a matching HTP generator | Call `enable_qnn_pipeline` and then `synthesize_qnn_pipeline` |

Keep the model instance alive to reuse the active voice in memory. Call
`process_reference_sync` again to switch voices. Each server launch prepares
the selected voice from its WAV and transcript.

```rust
let mut model = TTSModel::from_bundle_lazy_reference(bundle)?;
model.process_reference_sync(wav, transcript, LangId::Auto)?;
```

The V2 CLI and lazy loader release reference sessions after preparation.
Desktop constructors default to two threads for the per-token GPT decoder.
Use `--decoder-threads` or a `*_with_decoder_threads` constructor to override it.
The Android CLI, JNI example and Bailu server share four ONNX Runtime threads
across sessions within each process. Custom hosts using `shared-ort-pool`
choose their own pool size. See the [desktop](doc/v2_mobile_server.md) and
[Galaxy S25 Ultra](doc/v2_mobile_s25.md) measurements.

A short opening rendered in one block reaches the callback before
the next sentence starts preprocessing. Longer openings retain parallel decoding.

Use `synthesize_token_chunks_with_checkpoints` to share compute resources with
other models. Text features, T2S decoding, and VITS acquire compute permits
through `enter_compute`. The engine retains decoding and overlap state when
compute is paused and releases permits before delivering PCM or waiting for
the next stage. The PCM callback or a cancellation check can end synthesis.

[Rust example](examples/gpt_sovits_demo.rs) ·
[Whole-utterance JNI example](examples/gpt_sovits_demo_jni.rs) ·
[Model validation (Chinese)](scripts/README.md#流式-vits-导出) ·
[Qualcomm QNN (Chinese)](scripts/README.md#qualcomm-qnn-pipeline)

### V5 Turbo API

Open the two directories with `TTSModel::from_v5_fast(frontend, acoustic)`, then prepare the reference with `process_reference_sync`. Keep a separate reference cache for each model family.

| Desired output | Method |
|---|---|
| Complete 48 kHz waveform | `synthesize_sync` |
| Callbacks after GPT finishes each text segment | `synthesize_v5_chunks_sync` |
| Early callbacks during GPT decoding | `synthesize_v5_stream_sync` with `V5StreamOptions::default()` |

[Working example](examples/v5_bench.rs) · [Streaming options](doc/v5_streaming.md#implementation)

## License

See [LICENSE](LICENSE). The [model card](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#sources-and-licenses)
lists the sources of the checkpoints and text frontend models.
