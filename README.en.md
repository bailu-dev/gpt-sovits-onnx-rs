# GPT-SoVITS ONNX RS

[简体中文](Readme.md) · **English**

GPT-SoVITS ONNX RS is an optimized inference library for
[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS). It provides ONNX export tools
and a Rust runtime built on ONNX Runtime for x86-64 and arm64 CPUs.
In CPU tests, the v2Pro **Mobile** preset streamed Mandarin speech at **3.8× real time**
on a Galaxy S25 Ultra and **12.0× real time** on a Mac M4 Pro.

[V5 Turbo Quality](doc/v5_comparison.md) shares the V2Pro Quality frontend and GPT. Its [local ONNX export](doc/v5_turbo.md#reproduce) adds 415 MiB for 48 kHz speech. The same `V5Turbo-quality/` files support both playback modes.

[Incremental V5 streaming](doc/v5_streaming.md) is available with `--v5-fast <directory> --stream`. In paired CPU tests, mean time to first audio fell from 828 to 271 ms on M4 Pro and from 2,615 to 1,131 ms on S25 Ultra. Aggregate RTF changed from 0.285 to 0.324 on Mac and from 0.892 to 0.898 on S25. See the [Rust CLI](doc/v5_rust.md#run-on-mac) and [harder Mac examples](doc/v5_comparison.md#harder-mac-examples).

Given a reference WAV, its exact transcript, and text to read, V2Pro
generates 32 kHz mono audio in the reference voice. Rust apps can receive PCM
in chunks or as a complete utterance. The CLI example writes a WAV file using
the same models.

## Audio samples

All four samples use the project's Bailu reference recording and the v2Pro
`quality` bundle in streaming mode. The Cantonese sample uses `--lang yue`.
Use the recording and transcript together to try the quick start below.
[Bailu reference WAV](doc/audio/bailu-09.wav) · [Exact transcript](doc/audio/bailu-09.txt)

| Language | Text | Audio |
| --- | --- | --- |
| Mandarin | 雨停以后，我们沿着河边慢慢走。远处灯塔的光，照在安静的水面上。 | [Listen to WAV](doc/audio/mandarin.wav) |
| Cantonese | 雨停咗之後，我哋沿住河邊慢慢行。遠處燈塔嘅燈光，照住靜靜嘅水面。 | [Listen to WAV](doc/audio/cantonese.wav) |
| English | After the rain stopped, we walked slowly along the river. The lighthouse cast its light across the quiet water. | [Listen to WAV](doc/audio/english.wav) |
| Japanese | 雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。 | [Listen to WAV](doc/audio/japanese.wav) |

## How it speeds up inference

- **ONNX graphs designed for CPU inference.** Separate graphs handle the first
  T2S step and subsequent tokens. They expose the KV cache so the decoder can
  reuse its buffers. The export tools offer per-model quantization for BERT,
  G2PW, and T2S, and apply CPU graph fusions at export time. The `mobile`
  profile can use INT4 weights for the per-token projections.
  [Export and quantization settings (Chinese)](scripts/README.md#android-cpu-低延迟导出)
- **Incremental CPU streaming.** The [incremental export](scripts/README.md#增量流式推理)
  simplifies GPT prefill and shares FP32 weights between the two decoders in Quality.
  Both presets prepare text and speaker features once per sentence alongside GPT decoding.
  The Rust loader detects the new VITS inputs automatically.
  [M4 Pro results and verification](doc/t2s_cpu.md#current-presets-on-mac-m4-pro-and-galaxy-s25-ultra)
- **Reusable reference features.** A separate VITS graph extracts reference
  conditioning. Utterances in the same voice can share the conditioning
  vector and semantic prompt. Hosts can save and restore these features across
  model instances.
- **Concurrent decoding and waveform generation within a sentence.** The
  streaming VITS graph takes a frame offset and renders the current chunk and
  the context needed to join it to adjacent chunks while T2S continues decoding.
  Adaptive streaming uses recent synthesis times and estimated playback headroom
  to choose the next chunk size.

## CPU benchmarks

On December 18, 2026, both devices used the same incremental v2Pro bundles and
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

[Full report](doc/perf_record.md) · [Per-request timings](doc/benchmarks/streaming.csv) · [Transcripts and audio metrics](doc/benchmarks/s25-audio.csv)

## Supported features

| Feature | Support |
| --- | --- |
| Models | Whole-utterance synthesis with v2, v2Pro, and v2ProPlus. Within-sentence streaming with v2Pro has been tested on macOS and Android CPUs. |
| Languages | Mandarin, English, Japanese, and automatic mixed-language reading. For Cantonese, use `--lang yue` in the CLI or `LangId::AutoYue` in Rust. |
| Output | Chunked or whole-utterance PCM through the Rust API. The CLI writes WAV files. |
| Platforms | x86-64 and arm64 CPUs. The Android example targets `arm64-v8a`. |
| Reference voices | Change the reference WAV and transcript at runtime. Pro models use `sv.onnx` to extract speaker features. |

## Quick start

The default **Quality** preset uses incremental GPT and SoVITS with Mobile INT8
BERT and G2PW. Download the [ready-to-use bundle](https://huggingface.co/mikv39/gpt-sovits-onnx-custom)
from the project root. The macOS example uses stable Rust, CMake, Xcode Command Line Tools and `uvx`.

```bash
MODEL_ROOT="$PWD/models/gpt-sovits"
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --include 'V2Pro-quality/**' --local-dir "$MODEL_ROOT"
MODEL_DIR="$MODEL_ROOT/V2Pro-quality"
```

The demo automatically streams with the default Quality bundle. For your
own voice, use a mono PCM16 WAV, ideally 3–10 seconds long, and pass its exact
transcript to `--ref-text`.

```bash
cargo run --release --example gpt_sovits_demo -- \
  --block-tokens 8 --seed 42 \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text 'After the rain stopped, we walked slowly along the river. The lighthouse cast its light across the quiet water.' \
  --output speech.wav
```

- **Generate a complete utterance** using `vits_non_streaming.onnx` from the same bundle.
  [Whole-utterance setup](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#run)
- **Use another bundle** with `--model-path /path/to/bundle`. Keep the complete directory, including the shared `.data` files.
- **Run on Android** with the [demo app or CLI](#build-and-run-on-android).
- **Export your own weights or quantized models** with the [export guide (Chinese)](scripts/README.md#从权重导出).

## English and Chinese in the same sentence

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

## Reading math aloud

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

## Japanese and mixed-language input

Install the NAIST-JDic dictionary into the selected model directory before
synthesizing Japanese. The script downloads and verifies a pinned release,
then extracts it into `g2p_ja/`. The Rust runtime loads it when needed.
Streaming and whole-utterance synthesis use the same dictionary.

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

The [Android TTS Demo](https://github.com/bailu-dev/gpt-sovits-android-tts/blob/main/README.en.md) is a
Kotlin and Compose Material 3 app for the v2Pro Mobile bundle. Enter text,
switch reference voices, compare streaming and whole-utterance inference times,
or set it as the Android system TTS engine. Its README covers building the APK
and installing the models.

### Run the CLI on a device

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
DEVICE_DIR=$(adb shell mktemp -d /data/local/tmp/gpt-sovits.XXXXXX)
adb push target/android/gpt_sovits_demo "$DEVICE_DIR/gpt_sovits_demo"
adb push target/android/lib "$DEVICE_DIR/lib"
adb push "$MODEL_DIR" "$DEVICE_DIR/models"
adb push /path/to/voice.wav "$DEVICE_DIR/ref.wav"
adb shell "chmod 700 '$DEVICE_DIR/gpt_sovits_demo'"
adb shell "LD_LIBRARY_PATH='$DEVICE_DIR/lib' '$DEVICE_DIR/gpt_sovits_demo' \
  --ort-library '$DEVICE_DIR/lib/libonnxruntime.so' --model-path '$DEVICE_DIR/models' \
  --ref-audio '$DEVICE_DIR/ref.wav' --ref-text '<exact reference transcript>' \
  --stream --text 'This speech was generated on an Android device.' --output '$DEVICE_DIR/speech.wav'"
adb pull "$DEVICE_DIR/speech.wav" target/android/speech.wav
```

The build script provides the CLI, the full ONNX Runtime 1.30.0 library,
`libc++_shared.so`, and a whole-utterance JNI example. Device tests used NDK r29
(29.0.14206865). Use `--output-dir` to set the output location and
`--archive-dir` to reuse downloaded archives.
[Android app integration (Chinese)](scripts/README.md#android-app-接入)

## Rust API

Open a model bundle with `TTSModel::from_bundle` and prepare the reference
audio with `process_reference_sync`. Load the bundle's sampling settings
with `InferParams::from_bundle`.

| Output | VITS graph | API |
| --- | --- | --- |
| Streaming | Streaming VITS with `stream_start_frame` | `synthesize_token_chunks_sync` delivers `WavSpec` and PCM to a callback |
| Whole utterance | Standard VITS | `synthesize_sync` returns `(WavSpec, Vec<f32>)` |
| Qualcomm HTP | Standard CPU VITS and a matching HTP generator | Call `enable_qnn_pipeline` and then `synthesize_qnn_pipeline` |

You can switch voices on the same model instance. For a reference cache that
spans multiple instances, open a synthesis session with
`TTSModel::from_bundle_lazy_reference`. Call `restore_reference` on a cache hit.
Otherwise, prepare the reference audio and save its features with
`encode_reference`. Lazy mode releases the reference sessions after preparation.
Match cache entries by model bundle, reference WAV, transcript, and `LangId`.

Use `synthesize_token_chunks_with_checkpoints` to share compute resources with
other models. Text features, T2S decoding, and VITS acquire compute permits
through `enter_compute`. The engine retains decoding and overlap state when
compute is paused and releases permits before delivering PCM or waiting for
the next stage. The PCM callback or a cancellation check can end synthesis.

[Rust example](examples/gpt_sovits_demo.rs) ·
[Whole-utterance JNI example](examples/gpt_sovits_demo_jni.rs) ·
[Model validation (Chinese)](scripts/README.md#流式-vits-导出) ·
[Qualcomm QNN (Chinese)](scripts/README.md#qualcomm-qnn-pipeline)

## License

See [LICENSE](LICENSE). The [model card](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#sources-and-licenses)
lists the sources of the checkpoints and text frontend models.
