// preprocessor/text_normalize.rs
use once_cell::sync::Lazy;
use regex::Regex;
use std::borrow::Cow;
use std::collections::HashMap;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::preprocessor::{
    en::normalize::expand_initials,
    lang::Lang,
    lang_segment::is_han,
    num::expand_zh,
    seg::replace_consecutive_punctuation,
    zh::number_normalization::{normalize_numbers, spoken_symbol},
};

pub(super) fn english_context(before: &str, after: &str, fallback: bool) -> bool {
    let in_sentence =
        |c: &char| !matches!(c, '。' | '.' | '!' | '！' | '?' | '？' | ';' | '；' | '\n');
    let language = |c: &char| is_han(*c) || c.is_ascii_alphabetic();
    before
        .chars()
        .rev()
        .take(96)
        .take_while(in_sentence)
        .find(language)
        .or_else(|| {
            after
                .chars()
                .take(96)
                .take_while(in_sentence)
                .find(language)
        })
        .map_or(fallback, |c| c.is_ascii_alphabetic())
}

/// Resolve structured text before any sentence boundaries or language decisions.
/// Both reference prompts and synthesized text pass through this ordering.
pub(super) fn prepare_for_speech(text: &str) -> Cow<'_, str> {
    let mut prepared = super::identifiers::expand(text);
    if let Cow::Owned(expanded) = super::zh::number_normalization::expand_structured(&prepared) {
        prepared = Cow::Owned(expanded);
    }
    if let Cow::Owned(expanded) = super::math::expand(&prepared) {
        prepared = Cow::Owned(expanded);
    }
    if let Cow::Owned(expanded) = expand_initials(&prepared) {
        prepared = Cow::Owned(expanded);
    }
    prepared
}

pub(super) fn normalize_width(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '！'..='～' => char::from_u32(c as u32 - 0xFEE0).unwrap(),
            '　' => ' ',
            _ => c,
        })
        .collect()
}

/// Remove thousands separators only when the entire run uses three-digit groups.
pub(crate) fn normalize_digit_grouping(text: &str, lang: Lang) -> Cow<'_, str> {
    static GROUPED: Lazy<Regex> = Lazy::new(|| Regex::new(r"[0-9]+(?:,[0-9]+)+").unwrap());
    GROUPED.replace_all(text, |c: &regex::Captures| {
        let mut groups = c[0].split(',');
        if groups.next().unwrap().len() > 3 || !groups.all(|g| g.len() == 3) {
            return c[0].to_owned();
        }
        let plain = c[0].replace(',', "");
        let m = c.get(0).unwrap();
        let after = &text[m.end()..];
        // Grouping marks a quantity, even when a bare integer would be read
        // digit by digit. Leave decimals, currency and units to their own rules.
        if lang == Lang::Zh
            && !text[..m.start()].ends_with(['$', '-', '.'])
            && (after.is_empty()
                || after.starts_with([',', '!', '?', ';', '。', '…'])
                || after.starts_with('.') && !after[1..].starts_with(|c: char| c.is_ascii_digit()))
        {
            return expand_zh(&plain);
        }
        plain
    })
}

/// Normalize punctuation without losing the distinction between a question,
/// an exclamation, an ellipsis and a period.
pub fn text_normalize(text: &str) -> String {
    let text = normalize_width(text);
    let text = CLEANUP_REGEX.replace_all(&text, " ");
    let text = text
        .replace('℃', "°C")
        .replace('’', "'")
        .replace("...", "…")
        .replace('。', ".")
        .replace('、', ",");
    let text = normalize_latin_words(&text);
    replace_consecutive_punctuation(&expand_initials(&text))
}

// The English tokenizer accepts ASCII letters. Fold accents within Latin
// words only, leaving Japanese combining marks for the Japanese frontend.
fn normalize_latin_words(text: &str) -> Cow<'_, str> {
    static ACCENTED: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?:[\p{Latin}&&[^\x00-\x7F]]|[A-Za-z]\p{M})\p{M}*").unwrap());
    static SYMBOLS: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?-u:\b)(?:C\+\+|[CF]#)|[a-zA-Z]+(?:&[a-zA-Z]+)+").unwrap());
    let words = ACCENTED.replace_all(text, |c: &regex::Captures| {
        c[0].nfd()
            .filter(|&ch| !is_combining_mark(ch))
            .collect::<String>()
    });
    if !words.contains(['+', '#', '&']) {
        return words;
    }
    Cow::Owned(
        SYMBOLS
            .replace_all(&words, |c: &regex::Captures| match &c[0] {
                "C++" => "C plus plus".to_owned(),
                "C#" => "C sharp".to_owned(),
                "F#" => "F sharp".to_owned(),
                s => s.replace('&', " and "),
            })
            .into_owned(),
    )
}

/// Chinese punctuation replacement after TextNormalizer (Python `replace_punctuation`).
pub fn replace_punctuation_zh(text: &str) -> String {
    let mut result = text.replace('嗯', "恩").replace('呣', "母");
    for (from, to) in REP_MAP_ZH {
        result = result.replace(from, to);
    }
    ZH_UNSPOKEN.replace_all(&result, "").into_owned()
}

static ZH_UNSPOKEN: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^\u{4e00}-\u{9fa5}!?,….]+").unwrap());

static TRADITIONAL_TO_SIMPLIFIED: Lazy<HashMap<char, char>> = Lazy::new(|| {
    include_str!("../../resource/zh_traditional_to_simplified.tsv")
        .lines()
        .filter_map(|line| {
            let (from, to) = line.split_once('\t')?;
            Some((from.chars().next()?, to.chars().next()?))
        })
        .collect()
});

/// Mandarin normalization before Jieba, G2PW and BERT.
pub fn text_normalize_zh(text: &str) -> String {
    static JIEBA: Lazy<jieba_rs::Jieba> = Lazy::new(jieba_rs::Jieba::new);
    text_normalize_zh_with_jieba(text, &JIEBA)
}

pub(super) fn text_normalize_zh_with_jieba(text: &str, jieba: &jieba_rs::Jieba) -> String {
    let mut mandarin = String::with_capacity(text.len());
    let text = normalize_width(text);
    for c in normalize_digit_grouping(&text, Lang::Zh).chars() {
        if (c.is_whitespace() && c != '\n') || "《》【】<>{}()[]#&@“”^_|\\".contains(c) {
            continue;
        }
        if let Some(spoken) = spoken_symbol(c) {
            mandarin.push_str(spoken);
        } else {
            mandarin.push(TRADITIONAL_TO_SIMPLIFIED.get(&c).copied().unwrap_or(c));
        }
    }
    let expanded = normalize_numbers(&mandarin, jieba);
    replace_consecutive_punctuation(&replace_punctuation_zh(&expanded))
}

const REP_MAP_ZH: &[(&str, &str)] = &[
    (":", ","),
    (";", ","),
    ("，", ","),
    ("。", "."),
    ("！", "!"),
    ("？", "?"),
    ("\n", "."),
    ("·", ","),
    ("、", ","),
    ("...", "…"),
    ("$", "."),
    ("/", ","),
    ("—", "-"),
    ("~", "…"),
    ("～", "…"),
];

// Regex to handle emojis and symbols
static CLEANUP_REGEX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F900}-\u{1F9FF}\u{2600}-\u{27BF}\u{200B}-\u{200F}\u{202A}-\u{202E}\u{2060}-\u{206F}\u{2300}-\u{23FF}]+",
    )
    .unwrap()
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn question_marks_keep_sentence_boundaries() {
        let text = text_normalize("风凉吗？午饭吃了吗？我们走走吧。");
        assert_eq!(
            super::super::seg::pre_seg_text(&text, &jieba_rs::Jieba::empty())
                .into_iter()
                .map(|chunk| chunk.text)
                .collect::<Vec<_>>(),
            vec!["。风凉吗?", "午饭吃了吗?", "我们走走吧."]
        );
    }

    #[test]
    fn mandarin_normalization_matches_python_spacing() {
        assert_eq!(text_normalize_zh("问题, 请修复它。"), "问题,请修复它.");
    }

    #[test]
    fn mandarin_keeps_clause_punctuation_and_verbalizes_numeric_colons() {
        assert_eq!(
            text_normalize_zh("检测:基线；检查：平滑;继续。时间12：30，比例16:9。"),
            "检测,基线,检查,平滑,继续.时间十二点半,比例十六比九."
        );
    }
}
