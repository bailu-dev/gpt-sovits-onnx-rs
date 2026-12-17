# GPT-SoVITS ONNX RS

**简体中文** · [English](README.en.md)

GPT-SoVITS ONNX RS 是 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的优化推理库。
项目提供改进的 ONNX 导出脚本和基于 Rust、ONNX Runtime 的 CPU 推理运行时，支持 x86-64
和 arm64。使用 v2Pro **Mobile** 在 CPU 上流式合成普通话，Galaxy S25 Ultra 的速度约为实时的
**3.8 倍**，Mac M4 Pro 约为 **12.0 倍**。

[V5 Turbo Quality](doc/v5_comparison.md) 复用 V2Pro Quality 前端和 GPT，输出 48 kHz 单声道音频。[本地导出](doc/v5_turbo.md#reproduce)的 `V5Turbo-quality/` 包含 415 MiB 声学模型，标准和增量流式两种模式共用这套权重。

通过 `--v5-fast <目录> --stream` 开启 [V5 增量流式合成](doc/v5_streaming.md)。在同一组 CPU 对照测试中，M4 Pro 平均首包延迟从 828 ms 降至 271 ms，S25 Ultra 从 2,615 ms 降至 1,131 ms。Mac 总 RTF 从 0.285 变为 0.324，S25 从 0.892 变为 0.898。详见 [Rust 运行命令](doc/v5_rust.md#run-on-mac)和 [Mac 复杂文本对比试听](doc/v5_comparison.md#harder-mac-examples)。

给定参考 WAV、它的准确转录和待朗读文本，V2Pro 以参考音色生成 32 kHz 单声道音频。Rust 应用
可以逐块接收 PCM 或一次取回整段音频，命令行示例可以用同一套模型直接生成 WAV。

## 音频试听

四段试听都用项目的白露参考音和 v2Pro `quality` 模型流式合成。粤语使用 `--lang yue`。
参考音可与转录一起用于下方的快速开始。
[白露参考音 WAV](doc/audio/bailu-09.wav) · [准确转录](doc/audio/bailu-09.txt)

| 语言 | 朗读文本 | 音频 |
| --- | --- | --- |
| 普通话 | 雨停以后，我们沿着河边慢慢走。远处灯塔的光，照在安静的水面上。 | [试听 WAV](doc/audio/mandarin.wav) |
| 粤语 | 雨停咗之後，我哋沿住河邊慢慢行。遠處燈塔嘅燈光，照住靜靜嘅水面。 | [试听 WAV](doc/audio/cantonese.wav) |
| 英语 | After the rain stopped, we walked slowly along the river. The lighthouse cast its light across the quiet water. | [试听 WAV](doc/audio/english.wav) |
| 日语 | 雨がやんだあと、私たちは川沿いをゆっくり歩きました。灯台の光が、静かな水面に映っていました。 | [试听 WAV](doc/audio/japanese.wav) |

## 项目做了哪些优化

- **重新组织 ONNX 导出。** 将 T2S 首步和逐 token 解码拆成独立图，显式导出 KV 状态，让
  逐 token 解码复用缓冲区。导出工具可对 BERT、G2PW 和 T2S 采用不同的量化配置，并将适合
  CPU 的图融合提前到导出阶段。`mobile` 可用 INT4 权重减轻逐 token 投影的开销。
  [导出与量化配置](scripts/README.md#android-cpu-低延迟导出)
- **增量流式推理。** [incremental 导出](scripts/README.md#增量流式推理)在 Quality 中精简 GPT 预填充，
  让两个解码图共用 FP32 权重。两种预设都在 GPT 解码期间为每句话预先计算一次文本和说话人特征。
  Rust 自动识别新模型。[M4 Pro 实测](doc/t2s_cpu.md#current-presets-on-mac-m4-pro-and-galaxy-s25-ultra)
- **复用参考音计算。** 将 VITS 的参考音条件提取拆成独立图。同一音色的多次合成复用其
  条件向量和语义提示，宿主也可以跨模型实例保存和恢复这些特征。
- **在一句话内部并行生成 PCM。** 流式 VITS 接收帧偏移，渲染当前波形块及拼接所需的上下文，
  T2S 同时继续解码。Adaptive 根据近期合成时间和预计播放余量选择后续块长。

## CPU 性能

2026 年 12 月 18 日，两台设备使用相同的 v2Pro 增量模型包和白露 09 参考音。每个预设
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

[完整报告](doc/perf_record.md) · [逐条计时](doc/benchmarks/streaming.csv) · [逐条转写与音频指标](doc/benchmarks/s25-audio.csv)

## 支持范围

| 项目 | 支持情况 |
| --- | --- |
| 模型 | v2、v2Pro、v2ProPlus 整段推理。v2Pro CPU 句内流式已在 macOS 和 Android 实测 |
| 语言 | 普通话、英文、日语及自动混读。粤语使用 CLI 的 `--lang yue` 或 Rust 的 `LangId::AutoYue` |
| 输出 | 流式接口逐块交付 PCM，整段接口一次交付完整 PCM。CLI 将输出写为 WAV |
| 平台 | x86-64 和 arm64 CPU。Android 示例面向 `arm64-v8a` |
| 自定义音色 | 参考 WAV 与准确转录可在运行时更换，Pro 系列使用 `sv.onnx` 提取说话人特征 |

## 快速开始

默认 **Quality** 配置使用增量 GPT 和 SoVITS，搭配 Mobile 的 INT8 BERT 与 G2PW。
[Hugging Face 模型包](https://huggingface.co/mikv39/gpt-sovits-onnx-custom)下载后即可使用。
在项目根目录运行以下命令。macOS 示例使用稳定版 Rust、CMake、Xcode Command Line Tools 和 `uvx`。

```bash
MODEL_ROOT="$PWD/models/gpt-sovits"
uvx --from huggingface_hub hf download mikv39/gpt-sovits-onnx-custom \
  --include 'V2Pro-quality/**' --local-dir "$MODEL_ROOT"
MODEL_DIR="$MODEL_ROOT/V2Pro-quality"
```

示例自动加载默认 Quality 包，用白露参考音进行流式合成。也可以换成自己的单声道 PCM16 WAV，建议时长 3–10 秒，并传入对应的准确转录。

```bash
cargo run --release --example gpt_sovits_demo -- \
  --block-tokens 8 --seed 42 \
  --ref-audio doc/audio/bailu-09.wav --ref-text "$(cat doc/audio/bailu-09.txt)" \
  --text '雨停以后，我们沿着河边慢慢走。远处灯塔的光，照在安静的水面上。' \
  --output speech.wav
```

- **生成整段音频**可以使用本目录的 `vits_non_streaming.onnx`。[整段模型运行](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#run)
- **使用其他模型包**可传入 `--model-path /path/to/bundle`。请保留整个目录，包括共享权重文件 `.data`。
- **在 Android 上运行**从下面的[真机构建与使用](#android-真机构建与使用)继续。
- **导出自己的权重或量化模型**从[模型导出](scripts/README.md#从权重导出)开始。

## 中英混读

像「请用OpenAI的API测试GPT-4。」这样的句子，使用默认的 `--lang auto` 即可。
大小写会影响读音。`AI`、`IT`、`US` 逐个字母读，`it` 和 `us` 按普通单词读，
`NASA` 保留词典里的整词读音。遇到读法有歧义的缩写，可以在字母之间加空格来指定逐字母读法，例如 `N A S A`。

数字的读法取决于相邻的词和单位。例如，`2台电脑` 读作「两台电脑」，中文句子中的
`Windows 11` 保留英文读法。`内存是16GB` 中的容量读作「十六 G B」，
英文句子 `Use 16GB of RAM` 中则读作「sixteen gigabytes」。
版本号 `v2.1.3` 中的两个点和编号 `A007` 中的两个零都会读出来。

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

## 数学表达式朗读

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

## 日语与自动混读

使用日语前，给当前模型目录安装 NAIST-JDic 词典。脚本下载并校验固定版本，解压到
`g2p_ja/`。Rust 推理库按需读取该目录，流式和整段合成使用同一份词典。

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

[Android TTS Demo](https://github.com/bailu-dev/gpt-sovits-android-tts) 是基于 Kotlin 和 Compose
Material 3 的示例应用。可以用 v2Pro Mobile 模型试听文字、切换参考音、比较流式与整段合成的
推理耗时，也可以设为 Android 的系统 TTS 引擎。Demo 的 README 提供 APK 构建和模型部署步骤。

### 在真机上运行命令行示例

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
DEVICE_DIR=$(adb shell mktemp -d /data/local/tmp/gpt-sovits.XXXXXX)
adb push target/android/gpt_sovits_demo "$DEVICE_DIR/gpt_sovits_demo"
adb push target/android/lib "$DEVICE_DIR/lib"
adb push "$MODEL_DIR" "$DEVICE_DIR/models"
adb push /path/to/voice.wav "$DEVICE_DIR/ref.wav"
adb shell "chmod 700 '$DEVICE_DIR/gpt_sovits_demo'"
adb shell "LD_LIBRARY_PATH='$DEVICE_DIR/lib' '$DEVICE_DIR/gpt_sovits_demo' \
  --ort-library '$DEVICE_DIR/lib/libonnxruntime.so' --model-path '$DEVICE_DIR/models' \
  --ref-audio '$DEVICE_DIR/ref.wav' --ref-text '<参考音转录>' \
  --stream --text '这段声音由 Android 设备生成。' --output '$DEVICE_DIR/speech.wav'"
adb pull "$DEVICE_DIR/speech.wav" target/android/speech.wav
```

构建脚本提供 CLI、全量 ONNX Runtime 1.30.0、`libc++_shared.so` 和整段 JNI 示例，
真机验证使用 NDK r29（29.0.14206865）。可用 `--output-dir` 指定产物目录，用
`--archive-dir` 复用下载缓存。[Android App 接入](scripts/README.md#android-app-接入)

## Rust 接口

用 `TTSModel::from_bundle` 打开模型包，再用 `process_reference_sync` 处理参考音。
`InferParams::from_bundle` 读取模型附带的采样设置。

| 输出方式 | VITS 图 | 调用 |
| --- | --- | --- |
| 流式 | 带 `stream_start_frame` 的流式 VITS | `synthesize_token_chunks_sync` 在回调中交付 `WavSpec` 和 PCM |
| 整段 | 普通 VITS | `synthesize_sync` 返回 `(WavSpec, Vec<f32>)` |
| Qualcomm HTP | 普通 CPU VITS 和配套 HTP 生成器 | `enable_qnn_pipeline` 后使用 `synthesize_qnn_pipeline` |

反复更换音色时可以保留同一个模型实例。宿主若希望跨实例复用参考特征，可用
`TTSModel::from_bundle_lazy_reference` 打开合成会话。缓存命中时调用 `restore_reference`，
否则处理参考音后用 `encode_reference` 保存特征。按需模式在参考音处理结束后释放参考会话。
宿主按模型包、参考 WAV、转录和 `LangId` 匹配缓存。

需要和其他模型调度同一批计算资源时，用 `synthesize_token_chunks_with_checkpoints`。
文本特征、T2S 解码和 VITS 会通过 `enter_compute` 获取许可。计算暂停时保留解码、
拼接状态，交付 PCM 或等待下一阶段前释放许可。PCM 回调与取消条件可结束当前合成。

[Rust 示例](examples/gpt_sovits_demo.rs) · [整段 JNI 示例](examples/gpt_sovits_demo_jni.rs) ·
[模型校验](scripts/README.md#流式-vits-导出) · [Qualcomm QNN](scripts/README.md#qualcomm-qnn-pipeline)

## 许可证

参见 [LICENSE](LICENSE)。模型检查点及文本前端模型的来源见
[模型说明](https://huggingface.co/mikv39/gpt-sovits-onnx-custom#sources-and-licenses)。
