// Per-span G2P for mixed-language preprocessing.

use anyhow::Result;
use log::warn;

use crate::preprocessor::{
    en::{g2p_en::G2pEn, normalize::text_normalize_en},
    ja::{self, Japanese},
    lang::{Lang, LangId},
    lang_segment::{LangSpan, is_han},
    phone_symbol::get_phone_symbol,
    phoneme_finalize::{
        ChunkInput, english::finalize_english, finalize_span_zh, phones_to_ids, silence::SilenceTag,
    },
    text_normalize::text_normalize_zh_with_jieba,
    zh::{ZhMode, ZhSentence, g2pw::G2PW},
};
use jieba_rs::Jieba;

#[derive(Debug)]
pub struct SpanResult {
    pub text: String,
    pub word2ph: Vec<i32>,
    pub phone_ids: Vec<i64>,
    pub lang: Lang,
}

pub struct G2pDeps<'a> {
    pub g2pw: &'a mut G2PW,
    pub g2p_en: &'a mut G2pEn,
    pub jieba: &'a Jieba,
    pub(crate) japanese: &'a Japanese,
}

pub fn g2p_spans(
    spans: &[LangSpan],
    lang_id: LangId,
    deps: &mut G2pDeps<'_>,
) -> Result<ChunkInput> {
    let mut results = Vec::new();
    let mut silence_tags = Vec::new();
    let mut offset = 0;
    let english_only = spans
        .iter()
        .all(|span| span.lang == Lang::En || !span.text.chars().any(char::is_alphanumeric));
    for (i, span) in spans.iter().enumerate() {
        let normalize = |text: &str| match span.lang {
            Lang::Zh => text_normalize_zh_with_jieba(text, deps.jieba),
            Lang::En => text_normalize_en(text),
            Lang::Ja => ja::normalize(text),
        };
        let (normalized, pauses) = normalize_pauses(&span.text, normalize);
        if normalized.trim().is_empty() {
            continue;
        }

        let result = match span.lang {
            Lang::Zh => {
                let mode = if matches!(lang_id, LangId::AutoYue) {
                    ZhMode::Cantonese
                } else {
                    ZhMode::Mandarin
                };
                let mut zh = ZhSentence {
                    text: normalized.clone(),
                    ..Default::default()
                };
                zh.g2p(deps.g2pw, deps.jieba, mode);
                if zh.phones.is_empty() {
                    continue;
                }
                let phone_ids = finalize_span_zh(zh.phones, &zh.text);
                SpanResult {
                    text: zh.text,
                    word2ph: zh.word2ph,
                    phone_ids,
                    lang: Lang::Zh,
                }
            }
            Lang::En => {
                let mut phonemes = match deps.g2p_en.g2p(&normalized) {
                    Ok(phones) => phones,
                    Err(e) => {
                        warn!("English G2P failed for '{}': {}", span.text, e);
                        continue;
                    }
                };
                if matches!(lang_id, LangId::Auto) && !english_only {
                    separate_phrase(&mut phonemes, &normalized, spans, i);
                }
                let (phone_ids, word2ph) = finalize_english(phonemes, english_only);
                if phone_ids.is_empty() {
                    continue;
                }
                SpanResult {
                    text: normalized,
                    word2ph,
                    phone_ids,
                    lang: Lang::En,
                }
            }
            Lang::Ja => {
                let phones = deps.japanese.phones(&normalized)?;
                if phones.is_empty() {
                    continue;
                }
                SpanResult {
                    phone_ids: phones_to_ids(&phones, &normalized),
                    text: normalized,
                    word2ph: Vec::new(),
                    lang: Lang::Ja,
                }
            }
        };
        if !pauses.is_empty() {
            let comma = get_phone_symbol(",");
            // English padding and mixed-language boundaries may add a
            // leading comma phone with no corresponding text punctuation.
            let leading_comma = result.lang == Lang::En
                && result.phone_ids.first() == Some(&comma)
                && !result.text.trim_start().starts_with(',');
            let mut commas = result
                .phone_ids
                .iter()
                .enumerate()
                .skip(usize::from(leading_comma))
                .filter_map(|(i, &id)| (id == comma).then_some(i));
            for (skip, symbol) in pauses {
                let i = commas.nth(skip).ok_or_else(|| {
                    anyhow::anyhow!("Missing explicit pause in {:?}", result.text)
                })?;
                silence_tags.push(SilenceTag {
                    index: offset + i + 1,
                    symbol,
                });
            }
        }
        offset += result.phone_ids.len();
        results.push(result);
    }
    Ok(ChunkInput {
        spans: results,
        silence_tags,
    })
}

// Count ordinary commas only after normalizing numbers and punctuation.
// Feed the reunited text to G2P and BERT to preserve sentence context.
fn normalize_pauses(
    text: &str,
    normalize: impl Fn(&str) -> String,
) -> (String, Vec<(usize, &'static str)>) {
    if !text.contains(['^', '￥']) {
        return (normalize(text), Vec::new());
    }
    let mut out = String::new();
    let mut pauses = Vec::new();
    let mut start = 0;
    for (i, marker) in text.match_indices(['^', '￥']) {
        let part = normalize(&text[start..i]);
        pauses.push((
            part.matches(',').count(),
            if marker == "^" { "SP3" } else { "SP2" },
        ));
        out.push_str(&part);
        out.push(',');
        start = i + marker.len();
    }
    out.push_str(&normalize(&text[start..]));
    (out, pauses)
}

// Use the model's comma phone at Mandarin phrase boundaries. This keeps the
// English word endings audible without a separate inference call or PCM gap.
fn separate_phrase(phones: &mut Vec<String>, text: &str, spans: &[LangSpan], i: usize) {
    let prev = i.checked_sub(1).map(|j| &spans[j]);
    let next = spans.get(i + 1);
    let spaced = prev.is_some_and(|s| s.text.ends_with(' ')) || spans[i].text.ends_with(' ');
    let label = spaced && text.bytes().filter(u8::is_ascii_lowercase).count() >= 6;
    let phrase = text
        .split_whitespace()
        .filter(|w| w.bytes().filter(u8::is_ascii_lowercase).nth(1).is_some())
        .nth(1)
        .is_some();
    let initials = text.trim_end_matches([' ', ',', '.', '?', '!']);
    if !(phrase
        || label
        || initials.eq_ignore_ascii_case("imei")
        || initials.eq_ignore_ascii_case("url"))
    {
        return;
    }
    if prev.is_some_and(|s| s.lang == Lang::Zh && s.text.trim_end().ends_with(is_han))
        && text.trim_start().starts_with(char::is_alphanumeric)
    {
        phones.insert(0, ",".into());
    }
    if next.is_some_and(|s| s.lang == Lang::Zh && s.text.starts_with(is_han))
        && text.trim_end().ends_with(char::is_alphanumeric)
    {
        phones.push(",".into());
    }
}
