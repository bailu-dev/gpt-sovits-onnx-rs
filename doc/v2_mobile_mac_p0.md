# V2Pro Mobile 在 Mac 上的语义解码、前处理与精度检查

2026-12-20，Apple M4 Pro，比较 `1311fb3` 与本次修复。解码器现在保留首个语义 token，流式和整段合成使用相同的语义序列。176 条普通话样本的回转写字符错误率从 2.50% 降至 2.21%。专门挑出的 23 条声母难例中，整句准确数持平，短句首音仍有误读风险。建议沿用 Mobile 的量化配置。

[200 条样本的逐项对照](benchmarks/v2-mobile-mac-p0.csv) · [32 条样本的分阶段精度实验](benchmarks/v2-mobile-mac-precision.csv)

## 合成和回转写

| 指标 | 1311fb3 | 修复后 |
| --- | ---: | ---: |
| 普通话字符错误率 | 52 / 2080（2.50%） | 46 / 2080（2.21%） |
| 普通话整句完全一致 | 147 / 176 | 148 / 176 |
| 普通话首字一致 | 154 / 176 | 160 / 176 |
| 声母难例首字一致 | 13 / 23 | 14 / 23 |
| 声母难例整句完全一致 | 12 / 23 | 12 / 23 |
| “一会儿”组整句完全一致 | 13 / 16 | 15 / 16 |
| 多音字组整句完全一致 | 37 / 40 | 35 / 40 |
| 口语组整句完全一致 | 36 / 40 | 37 / 40 |
| 另计的混读与格式样本整句完全一致 | 19 / 24 | 21 / 24 |
| 全部样本整句完全一致 | 166 / 200 | 169 / 200 |
| 首包均值 / P95 | 159.5 / 238.9 ms | 158.8 / 239.6 ms |
| 平均合成耗时 | 242.86 ms | 242.85 ms |
| 平均生成音频时长 | 2800.6 ms | 2843.2 ms |
| 总合成时间 / 总音频时长（RTF） | 0.0867 | 0.0854 |
| 播放缓冲耗尽次数 | 0 | 0 |
| 与参考音的平均说话人余弦相似度 | 0.7966 | 0.7980 |

原来的“坐一会儿”“玩一会儿”“我来帮你”“晚安”在修复后均转写正确。“听一会儿”两版都转写为“歇一会儿”。声母组中“涂一会儿”和“追一会儿”转写恢复，同时“听到没有”和“听听看”失去整句匹配。多音字组新增的两处差异是“他 → 它”和“当铺 → 弹铺”。“谢谢你”修复后被识别成越南语，单条就产生 9 次编辑。回转写会受到同音字、语言识别和短音频的影响，首字一致率只能间接反映声母质量。

本轮每条输入各合成一次。两版平均耗时相近，RTF 变化主要来自生成音频变长。说话人相似度取 Mobile 自带的 SV 编码器对生成音频和参考音的归一化向量点积。

## 解码与前处理

- 对照 [GPT-SoVITS 的解码循环](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L701-L764) 和[采样顺序](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/AR/models/utils.py#L147-L183)。预填充已经预测了第一个 token，原逻辑又从第零步开始计数，裁掉了开头约 40 ms。现在把预填充计入前 11 次 EOS 屏蔽，保留所有已接受预测，丢弃触发结束的那次采样。并列最大值取第一个索引。
- 200 条输入共记录 218 段。采样和最大值同时命中 EOS 175 次，仅最大值命中 29 次，仅采样命中 14 次。全部序列长度符合预期，传给 VITS 的 EOS 数量为 0。真实模型测试单独比对首次预测、每个流式前缀和最终整段输出。
- G2PW 和 BERT 现在按分词器返回的字符区间对齐。一个词元覆盖多个字符、空白被跳过时，后面的读音和特征仍对应原文。中文特征缺失时返回具体的对齐错误。补充方位、趋向和名词后缀的轻声规则，以及“会儿”和“干”的上下文读音。
- 保留全角标点的断句信息，区分算式和带单位的范围。三处回转写恢复为“电流两安培”“每小时八十千米”“二十到三十分钟”。
- 用本地 GPT-SoVITS `6d51ffc` 的中文前端及同一 Mobile G2PW 对比 179 条输入，剔除拉丁字母及显式停顿标记。忽略仅有的句首合成句点差异后，规范化文本相同的有 171 → 170 条，其中完整音素序列相同的有 106 → 123 条。新增的文本差异来自“20-30 分钟”，Python 读成减法。余下差异包括本地保留的“会儿”读法、数字和编号规则。

## 分阶段精度实验

为区分采样波动和计算精度影响，固定输入、参考音和种子，逐次替换一个阶段的量化算子。按 [ONNX Runtime 的量化调试思路](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)分开比较音素、开头五个语义 token、完整语义序列和回转写。每个实验均从同一 Mobile 包内已量化的权重反量化后做 FP32 运算。原始浮点权重的舍入损失仍然存在。

| 改用浮点计算的阶段 | 开头五个 token 相同 / 32 | 完整序列相同 / 32 | 普通话整句一致 / 30 | 编辑数 / 308 字 |
| --- | ---: | ---: | ---: | ---: |
| Mobile 原配置 | 32 | 32 | 24 | 10 |
| G2PW，72 个 INT8 投影 | 32 | 32 | 24 | 10 |
| BERT，132 个 INT8 投影 | 26 | 14 | 23 | 16 |
| GPT 预填充，98 个 INT8 投影 | 25 | 16 | 25 | 9 |
| GPT 单步，96 个 INT4 投影 | 32 | 17 | 25 | 10 |
| VITS，54 个 INT8 卷积及相关激活 | 32 | 32 | 25 | 8 |

每组 32 条的音素均与实验对照相同。实验使用修复后的解码器，在最后两处前处理调整前完成，`mixed04`、`extra04` 的音素与最终跑分有差别。各阶段的对照使用同一版前处理。预填充与 BERT 对开头最敏感。VITS 组少了两次编辑，小样本和单种子下的变化不足以支持更换默认精度。

## 复核方式

使用[参考录音](audio/reference.wav) 和[对应文本](audio/reference.txt)，自动语言，解码器 2 线程，首块 24 tokens，seed 42，temperature 0.6，top-k 4，top-p 0.9，重复惩罚 1.35。每个进程先用一句问候语预热，按 CSV 顺序合成 200 条独立输入。前处理另计一次，首包从流式合成调用开始计到首次非空回调。按每块 32 kHz PCM 的可播放时长推进缓冲截止时间。

将 WAV 重采样至 16 kHz，以 Qwen3-ASR-0.6B Q8_0 无提示回转写。相同音频复用同一转写。对预期读法和识别文本保留字母与数字、统一小写，累计字符编辑距离后除以总参考字符数。CSV 中 `mixed` 包含 20 条混读及格式样本和 4 条含编号、算式、单位或设备名的对照句，单独计分。

以下命令在仓库根目录运行。将模型目录和第二条参考音路径换成本地路径。

```sh
export GSV_TEST_BUNDLE=/path/to/V2Pro-mobile
export GSV_TEST_REF_WAV="$PWD/doc/audio/reference.wav"
export GSV_TEST_REF_TEXT="$(cat doc/audio/reference.txt)"
export GSV_TEST_ALT_REF_WAV=/path/to/voxcpm-reference.wav

cargo test --release --locked --test mixed_language_scenarios
cargo test --release --locked --lib semantic_tests -- --include-ignored
cargo test --release --locked --lib logits_sampler
cargo test --release --locked --lib preprocessor::
cargo test --release --locked --test preprocess_parity
cargo test --release --locked --lib token_stream:: -- --include-ignored
cargo test --release --locked --lib switching_reference_refreshes -- --ignored
```

以上各组共通过 170 项测试，另有 5 项按默认设置跳过。通过的测试包括扩展后的 72 项发音场景。额外使用另一条 VoxCPM 参考音核对参考音切换和切回，参考文本、语义提示、说话人及音色特征的更新与恢复符合预期。
