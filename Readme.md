# GPT-SoVITS ONNX RS

**简体中文** · [English](README.en.md)

**用 Rust 在本地 CPU 上运行 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)，支持音色克隆和流式语音合成。**

提供一段录音和对应的文字，模型就能用录音里的音色朗读新文本。开启流式合成后，应用可以边合成边播放。

项目包含 ONNX 导出工具、Rust 推理库和命令行示例。推理库使用 ONNX Runtime，支持 x86-64 和 arm64 CPU。

[听原声](doc/audio/bailu-09.wav) · [四种语言试听](#音频试听) · [性能对比](#cpu-性能) · [Android 真机](#android-真机构建与使用) · [Rust 接口](#rust-接口)

## 如何选择模型

| 模型 | 适用场景 | 准备工作 |
|---|---|---|
| [V2Pro Quality](#快速开始) · 32 kHz | 首次体验、桌面使用 | 下载 Quality 模型包 |
| [V2Pro Mobile](#快速开始) · 32 kHz | 低延迟实时对话 | 下载体积更小的 Mobile 模型包 |
| [V5 Turbo Quality](#v5-turbo) · 48 kHz | 旁白录制、流式朗读 | 复用 V2Pro Quality，在本地导出 V5 声学模型 |

## V2Pro

### 快速开始

下面用项目自带的[白露录音](doc/audio/bailu-09.wav)和[对应文字](doc/audio/bailu-09.txt)生成 `v2pro.wav`。请在同一个终端里，从项目根目录依次运行两段命令。macOS 需要稳定版 Rust、CMake、Xcode Command Line Tools 和 `uvx`。

**1. 下载模型包。** 默认使用 `PRESET=quality`。想试试体积更小的 Mobile，可以把第一行改成 `PRESET=mobile`。

```bash
PRESET=quality
MODEL_ROOT="$PWD/models/gpt-sovits"
MODEL_DIR="$MODEL_ROOT/V2Pro-$PRESET"
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --include "V2Pro-$PRESET/**" --local-dir "$MODEL_ROOT"
```

**2. 合成语音。** 命令运行结束后，在当前目录打开 `v2pro.wav` 即可试听。

```bash
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --stream --block-tokens 8 --seed 42 \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v2pro.wav
```

换成自己的音色时，用 `--ref-audio` 指定一段 3–10 秒的单声道 PCM16 WAV，用 `--ref-text` 填写录音里实际说的话。要让模型朗读的新句子写在 `--text` 里。

[模型包](https://huggingface.co/mikv39/gpt-sovits-onnx-custom)里的多个文件共用 `.data` 权重，移动模型时请保留整个目录。需要一次生成整段音频时，参见 [`vits_non_streaming.onnx` 使用说明](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#run)。

[Android 运行 V2Pro Mobile](#在真机上运行命令行示例) · [从权重导出 V2Pro](scripts/README.md#v2pro) · [V2Pro 接口](#v2pro-接口)

### 音频试听

四段试听都用项目的白露参考音和 V2Pro Quality 模型流式合成。粤语使用 `--lang yue`。

| 语言 | 朗读文本 | 音频 |
| --- | --- | --- |
| 普通话 | 雨停以后，我们沿着河边慢慢走。远处灯塔的光，照在安静的水面上。 | [试听 WAV](doc/audio/mandarin.wav) |
| 粤语 | 雨停咗之後，我哋沿住河邊慢慢行。遠處燈塔嘅燈光，照住靜靜嘅水面。 | [试听 WAV](doc/audio/cantonese.wav) |
| 英语 | After the rain stopped, we walked slowly along the river. The lighthouse cast its light across the quiet water. | [试听 WAV](doc/audio/english.wav) |
| 日语 | 雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。 | [试听 WAV](doc/audio/japanese.wav) |

<details>
<summary>V2Pro 如何加速流式合成</summary>

- **更早开始播放。** GPT 生成后续语义 token 的同时，VITS 将已有的 token 合成为音频。推理库根据预计还能播放多久，动态调整下一段的长度。
- **复用计算结果。** GPT 在逐步解码时复用注意力缓存。两种预设每句话只计算一次文本和说话人特征。保持模型实例常驻，即可在多次请求间复用内存中的当前音色。
- **降低内存占用。** Quality 的两个 GPT 解码阶段共享 FP32 权重。Mobile 可以用 INT4 权重执行逐 token 投影。

[导出与量化配置](scripts/README.md#android-cpu-低延迟导出) · [增量流式推理](scripts/README.md#增量流式推理) · [CPU 实测](doc/t2s_cpu.md#current-presets-on-mac-m4-pro-and-galaxy-s25-ultra)

</details>

## V5 Turbo

V5 Turbo 沿用 V2Pro Quality 的文本前端和 GPT 来生成语义 token，再用自己的扩散模型和声码器合成 48 kHz 音频。已有 V2Pro Quality 时，只需增加五个声学模型文件，共 **415 MiB**。

### 运行 V5 Turbo

1. 用 `--model-path` 指定 `V2Pro-quality/`。首次使用时，按[快速开始](#快速开始)中的命令下载，保留 `PRESET=quality`。
2. [在本地导出 V5 声学模型](doc/v5_turbo.md#reproduce)，用 `--v5-fast` 指定生成的 `V5Turbo-quality/` 目录。
3. 在项目根目录运行以下命令，生成 `v5.wav`。

```bash
MODEL_DIR="$PWD/models/gpt-sovits/V2Pro-quality"
V5_DIR="$PWD/models/gpt-sovits/V5Turbo-quality"
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --v5-fast "$V5_DIR" \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --seed 42 --temperature 0.6 \
  --text '等雨停下来以后，我们沿着河边走到灯塔。' --output v5.wav
```

### 选择合成模式

两种模式共用同一套 **Quality** 权重。`--v5-fast` 中的 Fast 指两步采样算法。

| 模式 | 用法 | 何时收到首段音频 |
|---|---|---|
| 标准 | 直接运行上面的命令 | GPT 处理完当前文本片段后 |
| 增量流式 | 加上 `--stream` | 首段音频合成后立即返回，后面的内容可以继续生成 |

朗读长句时，增量流式模式能更早开始播放。它默认使用 1 秒的参考音片段。标准模式最多使用 2.4 秒，在[这组测试](doc/v5_streaming.md#speech-quality)中与参考音的音色更接近。

[Android 运行 V5](doc/v5_rust.md#run-on-android) · [V5 接口](#v5-turbo-接口) · [共用文件与参考音缓存](doc/v5_rust.md#runtime-integration)

## CPU 性能

**V2Pro Mobile 的平均首包延迟在 Mac M4 Pro 上为 141 毫秒，在 Galaxy S25 Ultra 上为 304 毫秒。** 两台设备预热后，每种配置都用同一组 14 条普通话文本测试了两轮。

| 模型 | Mac 首包延迟 | Mac RTF | S25 首包延迟 | S25 RTF |
|---|---:|---:|---:|---:|
| V2Pro Quality | 163 ms | 0.151 | 600 ms | 0.542 |
| V2Pro Mobile | 141 ms | 0.111 | 304 ms | 0.288 |
| V5 Turbo Quality · 标准 | 828 ms | 0.285 | 2,615 ms | 0.892 |
| V5 Turbo Quality · 增量流式 | 271 ms | 0.324 | 1,131 ms | 0.898 |

- **首包延迟（TTFA）** 是从提交文本到收到首段音频的平均等待时间。开头可能有呼吸声或停顿，所以听到第一个字的时间会更晚。
- **实时因子（RTF）** 是总合成耗时除以总音频时长。RTF 为 0.3，表示合成 10 秒语音平均耗时 3 秒。

S25 的 28 次 V5 增量流式请求中，有一次模拟播放出现卡顿，合计 110 毫秒。[完整对比](doc/v5_comparison.md)还包括内存占用、发音和音色相似度。另见 [Mac 复杂文本测试](doc/v5_comparison.md#harder-mac-examples)。

### 白露本地服务中的 V2Pro Mobile

本组测试从发出本地 HTTP 请求开始计时，到收到首段 PCM 为止。每个版本预热后运行 25 条普通话文本各两轮。首句能一次渲染完时，服务优先交付首段音频。

| 设备 | 解码线程设置 | 起步 token 数 | 平均首包延迟（更新前 → 更新后） | 总 RTF（更新前 → 更新后） |
|---|---|---:|---:|---:|
| [Mac M4 Pro](doc/v2_mobile_server.md) | 逐 token 解码由 8 线程改为 2 线程 | 24 | 249 → 174 ms | 0.114 → 0.090 |
| [Galaxy S25 Ultra](doc/v2_mobile_s25.md) | 两个版本均共用 4 线程 | 16 | 429 → 402 ms | 0.233 → 0.235 |

S25 Ultra 上，20 次首句较短的多句回复全部更早返回首包，平均提前 60 ms。另测独立双线程解码器时，50 次请求的平均首包延迟为 413 ms。Android 服务继续使用共享线程池。

<details>
<summary>V2Pro 专项测试 · 25 条文本的性能和真机音质</summary>

这组测试使用另一套文本，生成音频的时长包含额外停顿。

2026 年 12 月 18 日，两台设备使用相同的 V2Pro 增量模型包和白露 09 参考音。每个预设
热机测量 25 条普通话文本各两轮，首块从 8 个语义 token 起步。默认预设为 Quality。

| 设备 | 预设 | 平均首包 | 首包 P90 | 总 RTF | 实时倍速 | 峰值 RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mac M4 Pro | Mobile | 153 ms | 227 ms | 0.083 | 12.0× | 3,081 MiB |
| Mac M4 Pro | Quality | 195 ms | 283 ms | 0.122 | 8.2× | 3,549 MiB |
| Galaxy S25 Ultra | Mobile | 371 ms | 465 ms | 0.266 | 3.8× | 2,218 MiB |
| Galaxy S25 Ultra | Quality | 750 ms | 953 ms | 0.518 | 1.9× | 2,649 MiB |

首包从提交文本计时到收到首块非空 PCM。总 RTF 是总合成耗时除以总音频时长，越低越快。
Mac 使用 `--stream --block-tokens 8 --decoder-threads 2`，手机使用 4 线程共享 ORT 池。
峰值 RSS 取独立推理进程两轮中的较高值，包含参考音处理。200 次测量的模拟播放断供均为零。

### Galaxy S25 Ultra 音质对比

**手机实时对话推荐 [Mobile](scripts/README.md#压缩-mobile-模型包)。** 在 S25 Ultra 上，
Mobile 比 Quality 平均早 380 ms 返回首块 PCM，峰值 RSS 低 431 MiB。两者在 1,822 个参考字上
的回转写错误数仅差 2 个字。

| 预设 | 回转写字错率 | 平均音色余弦相似度 | 同句真机试听 |
| --- | ---: | ---: | --- |
| Mobile | 1.32%（24/1,822） | 0.8495 | [试听 WAV](doc/audio/s25-mobile.wav) |
| Quality | 1.21%（22/1,822） | 0.8553 | [试听 WAV](doc/audio/s25-quality.wav) |

每个预设在手机上生成 50 段音频，在 Mac 上用 Qwen3-ASR 回转写，并用 `sv.onnx` 与白露 09 参考音
比较音色。字错率也受识别误差影响。两段试听里的“坐一会儿”都听起来像“坐一块”。

后续的 [V2Pro Mobile 发音对比](doc/v2_mobile_pronunciation.md)覆盖了“一会儿”的读音修复、数字读法和显式停顿。Mac 和 S25 Ultra 均通过 72 项测试，报告内附[逐条结果](doc/benchmarks/v2-mobile-pronunciation.csv)。

### Mac 上的 V2Pro Mobile 短句发音

流式和整段合成现在都保留首个语义 token，约合 40 ms 音频。[Mac M4 Pro 的 200 条对照测试](doc/v2_mobile_mac_p0.md)中，176 条普通话样本的回转写字错率从 2.50% 降至 2.21%。23 条声母难例的首字匹配数从 13 条升至 14 条，整句匹配数仍为 12 条。模型沿用原有量化配置。

[完整报告](doc/perf_record.md) · [逐条计时](doc/benchmarks/streaming.csv) · [逐条转写与音频指标](doc/benchmarks/s25-audio.csv)

</details>

## 支持范围

| 项目 | 支持情况 |
| --- | --- |
| 模型 | V2Pro 和 V5 Turbo 均已在 macOS 和 Android CPU 上验证流式合成。VITS 还支持 v2、V2ProPlus 整段推理 |
| 语言 | 普通话、英文、日语及自动混读。粤语使用 CLI 的 `--lang yue` 或 Rust 的 `LangId::AutoYue` |
| 输出 | 流式接口逐块交付 PCM，整段接口一次交付完整 PCM。CLI 将输出写为 WAV |
| 平台 | x86-64 和 arm64 CPU。Android 示例面向 `arm64-v8a` |
| 自定义音色 | 参考 WAV 与准确转录可在运行时更换，V2Pro 使用 `sv.onnx` 提取说话人特征，V5 使用 `reference_audio.onnx` |

### 中英混读

像「请用OpenAI的API测试GPT-4。」这样的句子，使用默认的 `--lang auto` 即可。
大小写会影响读音。`AI`、`IT`、`US` 逐个字母读，`it` 和 `us` 按普通单词读，
`NASA` 保留词典里的整词读音。遇到读法有歧义的缩写，可以在字母之间加空格来指定逐字母读法，例如 `N A S A`。

数字的读法取决于相邻的词和单位。例如，`2台电脑` 读作「两台电脑」，中文句子中的
`Windows 11` 保留英文读法。`内存是16GB` 中的容量读作「十六 G B」，
英文句子 `Use 16GB of RAM` 中则读作「sixteen gigabytes」。
版本号 `v2.1.3` 中的两个点和编号 `A007` 中的两个零都会读出来。
中文里的 `20-30 分钟` 读作「二十到三十分钟」，`80km/h` 读作「每小时八十千米」。

中英混读的长句会按预估朗读长度分段，流式和整段合成都优先在逗号处短暂停顿。
标点较少时，系统会寻找中英文切换处或词语边界。长篇解说中，可以在希望停顿的位置加上逗号。

使用普通话参考音时，系统在英文短语和 `Settings`、`Save Changes` 等界面名称与中文之间
加入轻微停顿，让英文的开头和结尾更清楚。其他参考音在 `auto` 模式下也使用相同规则。

朗读设备设置说明时，可以把编号名称和内容写在一起。

| 输入 | 读法 |
|---|---|
| `配对码是 482-019` | 配对码是四八二，零一九 |
| `Pairing code AB-0079` | Pairing code A B, zero zero seven nine |
| `设备的 IMEI 是 490154203237518` | 设备的 I M E I 是四九零，一五四，二零三，二三七，五一八 |
| `https://example.com/pair?code=007` | H T T P S colon double slash example dot com slash pair question mark code equals zero zero seven |

纯数字的验证码跟随上下文语言逐位读出，字母数字混合的代码和网址用英文读。
空格或连字符分隔的代码按原有分组停顿，连续的 15 位 IMEI 按每组三位朗读。

### 数学表达式朗读

可以在纯文本算式前加上希望使用的语言。例如，`请计算 12 ÷ 3 = 4。Now 2^3 = 8.`
的第一道题用普通话朗读，第二道题用英语朗读。单独输入纯数字算式时默认用普通话，
含拉丁字母变量的独立算式倾向用英语朗读。

| 输入 | 读法 |
|---|---|
| `比例是 3/4` | 比例是四分之三 |
| `The fraction is 3/4` | The fraction is three quarters |
| `Check x² + y² = z²` | Check X squared plus Y squared equals Z squared |
| `请计算 √16 = 4` | 请计算根号十六等于四 |

用 `÷` 或两边带空格的斜杠可以明确表示除法。`x^2` 和 `x²` 都表示幂。
在「你好^世界」这样的普通文本中，`^` 仍表示停顿。

### 日语与自动混读

使用日语前，给前端目录（`MODEL_DIR`）安装 NAIST-JDic 词典。脚本下载并校验固定版本，解压到
`g2p_ja/`。以下示例使用 V2Pro。运行 V5 时，让 `MODEL_DIR` 指向 V2Pro Quality 目录，再把命令中的 `--block-tokens 8` 换成 `--v5-fast "$V5_DIR"`。

```bash
./scripts/prepare_japanese_dictionary.sh "$MODEL_DIR"
cargo run --release --example gpt_sovits_demo -- \
  --model-path "$MODEL_DIR" --stream --block-tokens 8 --seed 42 --lang ja --ref-lang auto \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text '雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。' \
  --output japanese.wav
```

`--lang auto` 是默认模式。纯汉字行默认按普通话读。同一行里出现假名时，
读法有歧义的汉字优先按日语读。如果同时检测到明显的中文用字或词语，系统会结合标点和引号区分语言。
例如，`他说「東京に行きます」然后走了。` 中的引文按日语读。英文单词和 `GPT-4` 这样的名称保留英文读法。

读法有歧义时，可以把中文和日文分行写。使用 `--lang ja` 把所有汉字按日语读，
也适用于「大丈夫」这样的纯汉字日文。粤语夹英文或日语可用 `--lang yue`。参考音的
`--ref-lang` 独立设置，默认也是 `auto`。Rust API 对应 `LangId::Auto` 与
`LangId::Japanese`。
[词典来源](https://github.com/jpreprocess/jpreprocess/releases/tag/v0.15.0)

## Android 真机构建与使用

### V2Pro Mobile

[Android TTS Demo](https://github.com/bailu-dev/gpt-sovits-android-tts) 是基于 Kotlin 和 Compose
Material 3 的示例应用。可以用 V2Pro Mobile 模型试听文字、切换参考音、比较流式与整段合成的
推理耗时，也可以设为 Android 的系统 TTS 引擎。Demo 的 README 提供 APK 构建和模型部署步骤。

#### 在真机上运行命令行示例

准备稳定版 Rust、CMake、原生构建工具、Android NDK、`curl`、`unzip` 和 `adb`。
开发机可用 macOS 或 x86-64 Linux，目标为 `arm64-v8a`、API 28。下面使用 `uvx` 下载已打包的 `V2Pro-mobile/`。
手机端通过 `vits_condition.onnx` 复用句级特征，通过 `vits_shared.data` 共享权重。
如需自定义模型，可按[导出说明](scripts/README.md#从权重导出)生成自己的流式包。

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
  --stream --text '这段声音由 Android 设备生成。' --output '$DEVICE_DIR/speech.wav'"
adb pull "$DEVICE_DIR/speech.wav" target/android/speech.wav
```

构建脚本提供 CLI、全量 ONNX Runtime 1.30.0、`libc++_shared.so` 和整段 JNI 示例，
真机验证使用 NDK r29（29.0.14206865）。可用 `--output-dir` 指定产物目录，用
`--archive-dir` 复用下载缓存。[Android App 接入](scripts/README.md#android-app-接入)

### Android 上的 V5 Turbo

按 [V5 真机指南](doc/v5_rust.md#run-on-android)复制共用的 Quality 前端和五个 V5 声学模型。真机 CLI 与桌面端一样，分别通过 `--model-path` 和 `--v5-fast` 加载两个目录，加上 `--stream` 开启增量流式合成。

## Rust 接口

### V2Pro 接口

用 `TTSModel::from_bundle` 打开模型包，再用 `process_reference_sync` 处理参考音。
`InferParams::from_bundle` 读取模型附带的采样设置。

| 输出方式 | VITS 图 | 调用 |
| --- | --- | --- |
| 流式 | 带 `stream_start_frame` 的流式 VITS | `synthesize_token_chunks_sync` 在回调中交付 `WavSpec` 和 PCM |
| 整段 | 普通 VITS | `synthesize_sync` 返回 `(WavSpec, Vec<f32>)` |
| Qualcomm HTP | 普通 CPU VITS 和配套 HTP 生成器 | `enable_qnn_pipeline` 后使用 `synthesize_qnn_pipeline` |

同一个模型实例在内存中复用当前音色。再次调用 `process_reference_sync` 即可切换音色。
每次启动服务时，模型根据所选 WAV 和转录重新处理参考音。

```rust
let mut model = TTSModel::from_bundle_lazy_reference(bundle)?;
model.process_reference_sync(wav, transcript, LangId::Auto)?;
```

V2 命令行和按需加载接口在参考音处理结束后释放参考会话。桌面端各构造函数默认使用两个
GPT 逐 token 解码线程，可通过 `--decoder-threads` 或 `*_with_decoder_threads` 调整。
Android 命令行、JNI 示例和白露服务各自在进程内为所有会话共用 4 个 ONNX Runtime 线程。
启用 `shared-ort-pool` 的自定义宿主可自行设置线程数。参见[桌面端](doc/v2_mobile_server.md)
和 [Galaxy S25 Ultra](doc/v2_mobile_s25.md) 实测。

首句能一次渲染完时，先交付首段 PCM 再处理下一句。长首句继续并行解码和渲染。

需要和其他模型调度同一批计算资源时，用 `synthesize_token_chunks_with_checkpoints`。
文本特征、T2S 解码和 VITS 会通过 `enter_compute` 获取许可。计算暂停时保留解码、
拼接状态，交付 PCM 或等待下一阶段前释放许可。PCM 回调与取消条件可结束当前合成。

[Rust 示例](examples/gpt_sovits_demo.rs) · [整段 JNI 示例](examples/gpt_sovits_demo_jni.rs) ·
[模型校验](scripts/README.md#流式-vits-导出) · [Qualcomm QNN](scripts/README.md#qualcomm-qnn-pipeline)

### V5 Turbo 接口

用 `TTSModel::from_v5_fast(frontend, acoustic)` 打开两个目录，再调用 `process_reference_sync` 处理参考音。V2Pro 和 V5 的参考音特征需要分别缓存。

| 输出方式 | 调用 |
|---|---|
| 完整的 48 kHz 波形 | `synthesize_sync` |
| GPT 完成当前文本片段后分块回调 | `synthesize_v5_chunks_sync` |
| GPT 解码期间提前回调 | `synthesize_v5_stream_sync` 配合 `V5StreamOptions::default()` |

[完整调用示例](examples/v5_bench.rs) · [流式参数](doc/v5_streaming.md#implementation)

## 许可证

参见 [LICENSE](LICENSE)。模型检查点及文本前端模型的来源见
[模型说明](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#sources-and-licenses)。
