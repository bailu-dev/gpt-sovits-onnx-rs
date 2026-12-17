//! Preprocess parity tests against Python GPT-SoVITS reference output.
//! Run Python exporter first:
//!   python3 scripts/preprocess_parity.py > /tmp/python_preprocess.json
//! Then:
//!   PYTHON_PREPROCESS_JSON=/tmp/python_preprocess.json cargo test preprocess_parity

use gpt_sovits_onnx_rs::{
    LangId, TextProcessor,
    bert::BertModel,
    en::g2p_en::G2pEn,
    text_normalize::text_normalize,
    zh::{g2pw::G2PW, mandarin_g2p},
};
use jieba_rs::Jieba;
use serde::Deserialize;
use std::{env, fs, path::PathBuf};

#[derive(Debug, Deserialize)]
struct CorpusItem {
    text: String,
    lang: String,
}

#[derive(Debug, Deserialize)]
struct PythonResult {
    text: String,
    ok: bool,
    phone_ids: Option<Vec<i64>>,
    #[serde(default)]
    error: Option<String>,
}

#[test]
fn preprocess_corpus_runs_without_panic() {
    let corpus = load_corpus();
    let mut tp = make_processor();
    for item in &corpus {
        let lang = if item.lang.contains("yue") {
            LangId::AutoYue
        } else {
            LangId::Auto
        };
        let result = tp.get_phone_and_bert(&item.text, lang);
        assert!(
            result.is_ok(),
            "failed on '{}': {:?}",
            item.text,
            result.err()
        );
    }
}

#[test]
fn preprocess_text_normalize_smoke() {
    let n = text_normalize("你好，，世界！！");
    assert!(!n.contains("，"));
    assert!(n.contains(','));
}

#[test]
fn preprocess_mandarin_g2p_smoke() {
    let mut g2pw = G2PW::new(None::<&str>).unwrap();
    let jieba = Jieba::new();
    let result = mandarin_g2p::g2p_mandarin("你好世界。", &mut g2pw, &jieba);
    assert!(result.phones.len() >= 4);
}

#[test]
fn preprocess_mixed_single_chunk() {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert("你好hello世界", LangId::Auto)
        .expect("mixed input should succeed");
    assert_eq!(
        result.len(),
        1,
        "mixed zh/en should produce one merged chunk, got {}",
        result.len()
    );
    assert!(
        result[0].1.len() > 6,
        "merged phone sequence should be substantial"
    );
}

#[test]
fn preprocess_year_as_chinese() {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert("2024年", LangId::Auto)
        .expect("year input should succeed");
    assert_eq!(result.len(), 1);
    let (_text, phone_ids, _) = &result[0];
    assert!(
        !phone_ids.is_empty(),
        "2024年 should produce Chinese phonemes"
    );
}

#[test]
fn preprocess_yuan_as_chinese() {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert("123元", LangId::Auto)
        .expect("yuan input should succeed");
    assert_eq!(result.len(), 1);
}

#[test]
fn preprocess_percent_as_chinese() {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert("50%", LangId::Auto)
        .expect("percent input should succeed");
    assert_eq!(result.len(), 1);
}

#[test]
fn preprocess_unk_symbol_mapping() {
    use gpt_sovits_onnx_rs::phoneme_finalize::symbols::phone_to_id;
    let unk = phone_to_id("NOT_A_REAL_PHONE", "test");
    let dot = phone_to_id(".", "test");
    assert_ne!(unk, dot);
    assert_eq!(unk, phone_to_id("UNK", "test"));
}

#[test]
fn preprocess_word2ph_alignment_mandarin() {
    let mut g2pw = G2PW::new(None::<&str>).unwrap();
    let jieba = Jieba::new();
    let result = mandarin_g2p::g2p_mandarin("你好世界", &mut g2pw, &jieba);
    let phone_count = result.phones.len();
    let w2p_sum: i32 = result.word2ph.iter().sum();
    assert_eq!(w2p_sum as usize, phone_count);
    assert_eq!(result.word2ph.len(), result.norm_text.chars().count());
}

#[test]
fn preprocess_neutral_tone_smoke() {
    let mut g2pw = G2PW::new(None::<&str>).unwrap();
    let jieba = Jieba::new();
    let result = mandarin_g2p::g2p_mandarin("妈妈", &mut g2pw, &jieba);
    assert!(result.phones.len() >= 4);
}

#[test]
fn preprocess_possessive_en_g2p() {
    let mut g2p = G2pEn::new(None::<&str>).unwrap();
    let phones = g2p.g2p("cat's").unwrap();
    assert!(!phones.is_empty());
}

#[test]
#[ignore = "requires PYTHON_PREPROCESS_JSON from scripts/preprocess_parity.py"]
fn preprocess_parity_zh_subset() {
    let path = env::var("PYTHON_PREPROCESS_JSON").expect("set PYTHON_PREPROCESS_JSON");
    let python: Vec<PythonResult> =
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let mut tp = make_processor();
    let mut matched = 0usize;
    let mut total = 0usize;
    for py in &python {
        if !py.ok {
            continue;
        }
        if py.text.chars().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        total += 1;
        let rust = tp
            .get_phone_and_bert(&py.text, LangId::Auto)
            .unwrap_or_else(|e| panic!("rust failed on '{}': {}", py.text, e));
        let rust_ids: Vec<i64> = rust
            .iter()
            .flat_map(|(_, ids, _)| ids.iter().copied())
            .collect();
        let py_ids = py.phone_ids.clone().unwrap_or_default();
        if rust_ids == py_ids {
            matched += 1;
        }
    }
    if total == 0 {
        return;
    }
    let ratio = matched as f64 / total as f64;
    assert!(
        ratio >= 0.95,
        "zh-only parity {:.1}% below 95%",
        ratio * 100.0
    );
}

#[test]
#[ignore = "requires PYTHON_PREPROCESS_JSON from scripts/preprocess_parity.py"]
fn preprocess_parity_vs_python() {
    let path = env::var("PYTHON_PREPROCESS_JSON").expect("set PYTHON_PREPROCESS_JSON");
    let python: Vec<PythonResult> =
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let mut tp = make_processor();
    let mut matched = 0usize;
    let mut total = 0usize;
    for py in &python {
        if !py.ok {
            continue;
        }
        total += 1;
        let rust = tp
            .get_phone_and_bert(&py.text, LangId::Auto)
            .unwrap_or_else(|e| panic!("rust failed on '{}': {}", py.text, e));
        let rust_ids: Vec<i64> = rust
            .iter()
            .flat_map(|(_, ids, _)| ids.iter().copied())
            .collect();
        let py_ids = py.phone_ids.clone().unwrap_or_default();
        if rust_ids == py_ids {
            matched += 1;
        } else {
            eprintln!(
                "MISMATCH '{}'\n  python({}): {:?}\n  rust({}): {:?}",
                py.text,
                py_ids.len(),
                py_ids,
                rust_ids.len(),
                rust_ids
            );
        }
    }
    if total == 0 {
        eprintln!("SKIP: no successful Python reference outputs (install GPT-SoVITS deps)");
        return;
    }
    let ratio = matched as f64 / total.max(1) as f64;
    eprintln!("Parity: {}/{} = {:.1}%", matched, total, ratio * 100.0);
    assert!(ratio >= 0.8, "parity below 80%");
}

#[test]
fn preprocess_golden_short_mandarin() {
    assert_golden("你好", 1, &[3, 227, 167, 158, 119, 3]);
}

#[test]
fn preprocess_golden_short_mandarin_interjection() {
    assert_golden("嗯", 1, &[3, 33, 140, 3]);
}

#[test]
fn preprocess_golden_mixed() {
    assert_golden(
        "你好hello世界",
        1,
        &[227, 167, 158, 119, 51, 12, 62, 68, 251, 214, 221, 194, 3],
    );
}

#[test]
fn embedded_english_preserves_letter_names_and_explicit_pauses() {
    // 你好 + A I + 世界 + period, with a BERT row for each phone.
    assert_golden(
        "你好ＡＩ世界",
        1,
        &[227, 167, 158, 119, 42, 22, 251, 214, 221, 194, 3],
    );
    assert_golden(
        "你好A，世界",
        1,
        &[3, 227, 167, 158, 119, 42, 1, 251, 214, 221, 194, 3],
    );
}

#[test]
fn mixed_pronunciations_match_explicit_readings() {
    let mut tp = make_processor();
    for (input, spoken) in [
        ("他在U.S.工作。", "他在U S工作。"),
        ("去café喝杯latte。", "去cafe喝杯latte。"),
        (
            "学习C++和C#，做R&D。",
            "学习C plus plus和C sharp，做R and D。",
        ),
        ("配备512GB内存。", "配备五百一十二G B内存。"),
        ("下载速度100MB/s。", "下载速度每秒一百M B。"),
        ("软件版本v2.1.3。", "软件版本v two point one point three。"),
        ("ID为A007。", "ID为A zero zero seven。"),
        ("价格为$1,200.50。", "价格为一千二百点五零美元。"),
        ("U.S. team members", "U S team members"),
        ("这是OpenAI’s API。", "这是open A I's A P I。"),
        ("请问ChatGPT怎么用？", "请问chat G P T怎么用？"),
        ("It’s ready, isn’t it?", "It's ready, isn't it?"),
        (
            "下载v2最新版本，支持5G网络。",
            "下载v two最新版本，支持five G网络。",
        ),
        (
            "升级到USB3.0最新标准。",
            "升级到USB three point zero最新标准。",
        ),
        (
            "请用GPT-4帮我处理这个请求。",
            "请用G P T four帮我处理这个请求。",
        ),
        ("我买了CPU2个。", "我买了CPU两个。"),
        ("Windows2024年发布。", "Windows二零二四年发布。"),
        ("限重MAX2kg。", "限重MAX两千克。"),
    ] {
        let actual = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        let expected = tp.get_phone_and_bert(spoken, LangId::Auto).unwrap();
        assert_eq!(actual.len(), 1, "{input}");
        assert_eq!(expected.len(), 1, "{spoken}");
        assert_eq!(actual[0].1, expected[0].1, "{input}");
        assert_eq!(actual[0].1.len(), actual[0].2.nrows(), "{input}");
    }
}

#[test]
fn number_readings_survive_chunking_and_language_switches() {
    let mut tp = make_processor();
    for (input, reading) in [
        ("2台", ".两台."),
        ("5G", "five G."),
        ("1st", ". first."),
        ("3.14 is pi.", "three point one four is pi."),
        ("2.5小时后用GPT-4o。", "二点五小时后用GPT four o."),
        (
            "现在就用 Windows 11 试试看这个新功能。",
            "现在就用Windows eleven 试试看这个新功能.",
        ),
        ("请用API调用1,000次。", "请用API调用一千次."),
        (
            "第2次调用API花了123ms。",
            "第二次调用API花了一百二十三毫秒.",
        ),
        ("请支付1,299.99元。", "请支付一千二百九十九点九九元."),
        ("会员价是$19.99。", "会员价是十九点九九美元."),
        (
            "CPU占用90% GPU占用20%。",
            "CPU占用百分之九十GPU占用百分之二十.",
        ),
        (
            "下载v2.0.1，输入A007。",
            "下载v two point zero point one,输入A zero zero seven.",
        ),
        ("温度是-3°C，-2℃。", "温度是零下三度,零下二度."),
        ("延迟是12.00ms。", "延迟是十二点零零毫秒."),
        (
            "这台电脑有16GB内存，CPU频率是3.5GHz。",
            "这台电脑有十六GB内存,CPU频率是三点五吉赫兹.",
        ),
        (
            "Use 16GB of RAM at 2.4GHz.",
            "Use sixteen gigabytes of RAM at two point four gigahertz.",
        ),
    ] {
        let chunks = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        assert_eq!(chunks.len(), 1, "{input}");
        let (text, ids, bert) = &chunks[0];
        assert_eq!(text, reading, "{input}");
        assert_eq!(ids.len(), bert.nrows(), "{input}");
    }
}

#[test]
fn long_mixed_clauses_preserve_the_spoken_sequence() {
    let mut tp = make_processor();
    let input = concat!(
        "请先检查电脑上的 Wi-Fi 信号是否稳定，",
        "打开 Windows 11 的设置页面并确认还有16GB内存，",
        "Please enter the code A007 and click the blue button，",
        "确认订单金额是1,299.99元并保存到本地文件夹，",
        "然后通知我们的技术团队这次升级已经成功。"
    );
    let (text, phones, _) = tp.get_phone_and_bert_whole(input, LangId::Auto).unwrap();
    let chunks = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
    assert!(chunks.len() > 1);
    assert!(
        chunks
            .iter()
            .all(|(_, ids, bert)| ids.len() == bert.nrows())
    );
    assert_eq!(
        chunks.iter().map(|c| c.0.as_str()).collect::<String>(),
        text
    );
    assert_eq!(
        chunks.into_iter().flat_map(|c| c.1).collect::<Vec<_>>(),
        phones
    );
}

#[test]
fn numeric_clauses_keep_the_language_of_their_line() {
    let mut tp = make_processor();
    let chunks = tp
        .get_phone_and_bert("Enter code: 007.\n请输入验证码：007。", LangId::Auto)
        .unwrap();
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[1].0, "zero zero seven.");
    assert_eq!(chunks[3].0.trim_start_matches('.'), "零零七.");
}

#[test]
fn cantonese_with_english_keeps_counters_and_dictionary_alignment() {
    let mut tp = make_processor();
    for (input, reading) in [
        ("今日買咗2部iPhone 15。", "今日買咗兩部iPhone fifteen。"),
        ("我哋年卅晚用AI。", "我哋年卅晚用A I。"),
    ] {
        let chunks = tp.get_phone_and_bert(input, LangId::AutoYue).unwrap();
        let expected = tp.get_phone_and_bert(reading, LangId::AutoYue).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].1, expected[0].1);
        assert_eq!(chunks[0].1.len(), chunks[0].2.nrows());
    }
}

#[test]
fn preprocess_golden_sp2_silence() {
    assert_golden(
        "你好￥世界",
        1,
        &[3, 227, 167, 158, 119, 1, 78, 251, 214, 221, 194, 3],
    );
}

#[test]
fn preprocess_golden_sp3_silence() {
    assert_golden(
        "你好^世界",
        1,
        &[3, 227, 167, 158, 119, 1, 79, 251, 214, 221, 194, 3],
    );
}

#[test]
fn preprocess_golden_year() {
    assert_golden(
        "2024年",
        1,
        &[33, 153, 224, 202, 33, 153, 250, 164, 227, 177, 3],
    );
}

#[test]
fn preprocess_golden_decimal_yuan() {
    assert_golden(
        "价格是99.5元",
        1,
        &[
            221, 174, 156, 131, 251, 214, 221, 218, 251, 212, 221, 218, 127, 177, 316, 257, 318,
            302, 3,
        ],
    );
}

#[test]
fn preprocess_mandarin_width_punctuation_and_percent() {
    let mut tp = make_processor();
    for (input, expected) in [
        ("價格是９９．５元？", "价格是九十九点五元?"),
        ("成長了５０％！", "成长了百分之五十!"),
        ("下降了－０．０５％。", "下降了负百分之零点零五."),
        ("我正在想……還是等等。", "我正在想…还是等等."),
    ] {
        let output = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].0, expected);
    }
}

#[test]
fn preprocess_mandarin_dates_times_and_numeric_expressions() {
    let mut tp = make_processor();
    for (input, expected) in [
        ("预定在2026/01/02出发。", "预定在二零二六年一月二日出发."),
        ("活动定于2026年11月9号。", "活动定于二零二六年十一月九号."),
        ("系统日期为2026.11.09。", "系统日期为二零二六年十一月九日."),
        (
            "会议在08:30-12:45开始。",
            "会议在八点半至十二点四十五分开始.",
        ),
        ("室外气温是-3℃。", "室外气温是零下三度."),
        ("这段路长2km，面积是2m²。", "这段路长两千米,面积是两平方米."),
        ("请拨打400-123-4567。", "请拨打四零零,幺二三,四五六七."),
        ("快递编号是00078。", "快递编号是零零零七八."),
        ("结果是2+3=5。", "结果是二加三等于五."),
        ("比例是3/4。", "比例是四分之三."),
        ("版本号是1.2.3。", "版本号是一点二点三."),
        ("推荐区间为3~5天。", "推荐区间为三到五天."),
        ("还有1002本书。", "还有一千零二本书."),
        ("小数是.05。", ".小数是零点零五."),
        ("标题写着②和α。", "标题写着二和阿尔法."),
        ("公式是2²+3²。", "公式是二的二次方加三的二次方."),
    ] {
        let output = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        assert_eq!(output.len(), 1, "{input}");
        assert_eq!(output[0].0, expected, "{input}");
    }
}

fn assert_golden(text: &str, expected_chunks: usize, expected_ids: &[i64]) {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert(text, LangId::Auto)
        .unwrap_or_else(|e| panic!("golden case {:?} failed: {}", text, e));
    assert_eq!(
        result.len(),
        expected_chunks,
        "chunk count mismatch for {:?}",
        text
    );
    let ids: Vec<i64> = result
        .iter()
        .flat_map(|(_, phone_ids, _)| phone_ids.iter().copied())
        .collect();
    assert_eq!(ids, expected_ids, "phone_ids mismatch for {:?}", text);
    let total_phones: usize = result.iter().map(|(_, ids, _)| ids.len()).sum();
    let total_bert: usize = result.iter().map(|(_, _, bert)| bert.shape()[0]).sum();
    assert_eq!(
        total_bert, total_phones,
        "BERT/phone length mismatch for {:?}",
        text
    );
}

#[test]
fn preprocess_english_short_uses_dot_prefix() {
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert("hi", LangId::Auto)
        .expect("english short input should succeed");
    assert_eq!(result.len(), 1);
    assert!(
        result[0].0.starts_with('.'),
        "english short text should get leading period, got {:?}",
        result[0].0
    );
}

fn load_corpus() -> Vec<CorpusItem> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resource/preprocess_corpus.json");
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn make_processor() -> TextProcessor {
    TextProcessor::new(
        G2PW::new(None::<&str>).unwrap(),
        G2pEn::new(None::<&str>).unwrap(),
        BertModel::new(None::<&str>).unwrap(),
    )
    .unwrap()
}

#[test]
fn preprocess_preserves_mixed_language_spaces() {
    let text = "你好啊，我最喜欢你了, 这是一个Test，可以带来巨大的Change, Do you like it?";
    let mut tp = make_processor();
    let result = tp
        .get_phone_and_bert(text, LangId::Auto)
        .expect("mixed sentence should succeed");
    let norm = &result[0].0;
    assert!(
        norm.contains(",这是一个"),
        "Mandarin whitespace should be removed as in Python, got {:?}",
        norm
    );
    assert!(
        norm.contains("Do you like it"),
        "English word spaces should be preserved, got {:?}",
        norm
    );
    assert!(
        !norm.contains("这是一个 Test"),
        "should not insert space before embedded English, got {:?}",
        norm
    );
}

#[test]
fn mandarin_phrase_boundaries_follow_explicit_pauses() {
    let mut tp = make_processor();
    for (input, explicit) in [
        (
            "首先请打开 Settings 页面，点击 Save Changes 完成设置。",
            "首先请打开，Settings，页面，点击，Save Changes，完成设置。",
        ),
        (
            "等到屏幕显示Please enter the pairing code以后继续。",
            "等到屏幕显示，Please enter the pairing code，以后继续。",
        ),
        (
            "请访问https://example.com/pair?code=007。",
            "请访问，H T T P S colon double slash example dot com slash pair question mark code equals zero zero seven。",
        ),
        (
            "设备的 IMEI 是 490154203237518，配对码是 482-019。",
            "设备的，I M E I，是四九零，一五四，二零三，二三七，五一八，配对码是四八二，零一九。",
        ),
    ] {
        let actual = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        // Use the whole reading so an explicit comma after three characters
        // does not also request the sentence splitter's short-opening padding.
        let (_, expected, _) = tp.get_phone_and_bert_whole(explicit, LangId::Auto).unwrap();
        assert_eq!(actual.len(), 1, "{input}");
        assert_eq!(actual[0].1, expected, "{input}");
        assert_eq!(actual[0].1.len(), actual[0].2.nrows());
    }
}

#[test]
fn code_context_survives_colons_and_mixed_sentence_boundaries() {
    let mut tp = make_processor();
    let input = "请核对配对码：482-019。Pair code: 482-019. The PIN is 1234.";
    let chunks = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks[1].0, "四八二,零一九.");
    assert_eq!(chunks[3].0, "four eight two, zero one nine.");
    assert_eq!(chunks[4].0, "The PIN is one two three four.");
    assert!(
        chunks
            .iter()
            .all(|(_, ids, bert)| ids.len() == bert.nrows())
    );
}

#[test]
fn equations_match_spoken_words_in_both_languages() {
    let mut tp = make_processor();
    for (input, spoken) in [
        ("中文算式１２＋３＝１５。", "中文算式十二加三等于十五。"),
        ("请计算12/3=4。", "请计算十二除以三等于四。"),
        (
            "先计算3/4+1/4=1。Next, 2^3 = 8.",
            "先计算四分之三加四分之一等于一。Next, two cubed equals eight.",
        ),
        (
            "The sum is 3/4 + 1/4 = 1.",
            "The sum is three quarters plus one quarter equals one.",
        ),
        (
            "请看公式x²+y²=z²。",
            "请看公式X的二次方加Y的二次方等于Z的二次方。",
        ),
        (
            "Check -2.5 × 4 = -10.",
            "Check negative two point five times four equals negative ten.",
        ),
        (
            "We know x + 2 ≤ 10.",
            "We know X plus two is less than or equal to ten.",
        ),
        ("这里有√16=4。", "这里有根号十六等于四。"),
    ] {
        let actual = tp.get_phone_and_bert(input, LangId::Auto).unwrap();
        let expected = tp.get_phone_and_bert(spoken, LangId::Auto).unwrap();
        assert_eq!(actual.len(), expected.len(), "{input}");
        for ((text, ids, bert), (words, spoken_ids, _)) in actual.iter().zip(&expected) {
            assert_eq!(text, words, "{input}");
            assert_eq!(ids, spoken_ids, "{input}");
            assert_eq!(bert.nrows(), ids.len(), "{input}");
        }
    }
}
