// Language segmentation for mixed zh/en/digit input (port of LangSegmenter.getTexts)

use crate::preprocessor::lang::{Lang, contains_kana};
use jieba_rs::Jieba;
use once_cell::sync::Lazy;
use regex::Regex;

use super::tokenize::{HAN_ONLY, TOKEN_REGEX};
use super::zh::number_normalization::{is_numeric_unit, number_text, quantity_unit, spoken_symbol};

#[derive(Debug, Clone)]
pub struct LangSpan {
    pub lang: Lang,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawLang {
    Zh,
    En,
    Ja,
    Digit,
    Punct,
    Unknown,
}

static DIGIT_ONLY: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^\$?[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)%?$").unwrap());
static ASCII_WORD: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[a-zA-Z]+(?:['-][a-zA-Z]+)*$").unwrap());

const PUNCT_CHARS: &[char] = &[
    '，', '。', '！', '？', ',', '.', '!', '?', '…', '､', '｡', '￥', '^',
];

// Use Chinese pronouns, particles, simplified forms and common phrases as
// evidence. Shared kanji such as 東京 keep the original Japanese line context.
static CHINESE_CUES: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?x)
      [你您妳她吗嗎吧呢啊啥们們这這请说语谢欢东为读写听问见个时还让给对]
    | [哋佢喺嘅咗唔啲冇嘢咁]
    | 我[是想在要有会會喜] | [他她我語]說 | 請[問用說幫]
    | 大家好 | 今天 | 明天 | 昨天 | 謝謝 | 再見 | 歡迎 | 然後 | 每次 | 中文 | 普通話 | 粵語",
    )
    .unwrap()
});

/// Split only for language detection. Punctuation stays in the same speech
/// chunk and numeric separators stay with the surrounding digits.
fn clauses(text: &str) -> impl Iterator<Item = &str> {
    let mut start = 0;
    text.char_indices()
        .filter_map(move |(i, c)| {
            if !"「」『』“”\"(),.!?:;…".contains(c) {
                return None;
            }
            let end = i + c.len_utf8();
            let digit = |ch: char| ch.is_ascii_digit();
            let internal = matches!(c, '.' | ',' | ':')
                && text[..i].ends_with(digit)
                && text[end..].starts_with(digit);
            (!internal).then_some(end)
        })
        .chain(std::iter::once(text.len()))
        .map(move |end| {
            let part = &text[start..end];
            start = end;
            part
        })
}

pub fn get_spans(text: &str, jieba: &Jieba, default: Lang, force_ja: bool) -> Vec<LangSpan> {
    let mut raw = Vec::new();
    let mixed = default == Lang::Ja && !force_ja && CHINESE_CUES.is_match(text);
    if mixed {
        for part in clauses(text) {
            let japanese = contains_kana(part) && !CHINESE_CUES.is_match(part);
            tokenize_raw(part, japanese, &mut raw);
        }
    } else {
        tokenize_raw(text, default == Lang::Ja, &mut raw);
    }
    let resolved = assign_digit_lang_v2(raw, jieba, if mixed { Lang::Zh } else { default });
    merge_adjacent(resolved)
}

fn tokenize_raw(text: &str, japanese_line: bool, spans: &mut Vec<(RawLang, String)>) {
    let has_mandarin = !japanese_line && text.chars().any(is_han);
    for m in TOKEN_REGEX.find_iter(text) {
        let token = m.as_str();
        if token.chars().all(|c| c.is_whitespace()) {
            if let Some((_, last_text)) = spans.last_mut() {
                if !last_text.ends_with(' ') {
                    last_text.push(' ');
                }
            }
            continue;
        }
        if token.trim().is_empty() {
            continue;
        }
        if (japanese_line && HAN_ONLY.is_match(token))
            || contains_kana(token)
            || token.starts_with(['ー', 'ｰ'])
        {
            push_raw(spans, RawLang::Ja, token);
        } else if HAN_ONLY.is_match(token) {
            push_raw(spans, RawLang::Zh, token);
        } else if DIGIT_ONLY.is_match(token) {
            push_raw(spans, RawLang::Digit, token);
        } else if has_mandarin && attach_measure(spans, token, &text[m.end()..]) {
            continue;
        } else if ASCII_WORD.is_match(token) {
            push_raw(spans, RawLang::En, token);
        } else if is_punct_token(token) {
            push_raw(spans, RawLang::Punct, token);
        } else if token.chars().all(|c| c.is_ascii_digit() || c == '.') {
            push_raw(spans, RawLang::Digit, token);
        } else if token.chars().any(|c| c.is_ascii_alphabetic()) {
            push_raw(spans, RawLang::En, token);
        } else if token.chars().any(|c| is_han(c)) {
            push_raw(spans, RawLang::Zh, token);
        } else {
            push_raw(spans, RawLang::Unknown, token);
        }
    }
}

fn attach_measure(spans: &mut Vec<(RawLang, String)>, token: &str, following: &str) -> bool {
    let Some(((kind, number), previous)) = spans.split_last_mut() else {
        return false;
    };
    if *kind != RawLang::Digit || !number.trim_end().ends_with(|c: char| c.is_ascii_digit()) {
        return false;
    }
    // A nearby English phrase can have its own measurements on a Chinese line.
    if let Some((RawLang::En, words)) = previous.last()
        && words.trim_end().ends_with(|c: char| c.is_ascii_lowercase())
        && !following.trim_start().starts_with(is_han)
    {
        return false;
    }
    // Keep ambiguous labels such as 3A intact outside electrical contexts.
    if token == "A"
        && previous.last().is_some_and(|(_, text)| {
            ["电流", "输出", "输入"]
                .iter()
                .any(|suffix| text.trim_end().ends_with(suffix))
        })
    {
        number.push_str("安培");
        return true;
    }
    if is_numeric_unit(token) {
        number.push_str(token);
        return true;
    }
    // Storage sizes use a Mandarin quantity followed by the English letters.
    let unit = token.trim_end_matches("/s");
    if matches!(unit, "KB" | "MB" | "GB" | "TB") && DIGIT_ONLY.is_match(number.trim_end()) {
        let amount = number_text(number.trim_end());
        let rate = if unit == token { "" } else { "每秒" };
        *kind = RawLang::Zh;
        *number = format!("{rate}{amount}");
        push_raw(spans, RawLang::En, unit);
        return true;
    }
    false
}

fn push_raw(spans: &mut Vec<(RawLang, String)>, lang: RawLang, text: &str) {
    if lang == RawLang::Punct {
        if let Some((_, last_text)) = spans.last_mut() {
            last_text.push_str(text);
            return;
        }
    }
    if let Some((last_lang, last_text)) = spans.last_mut() {
        if *last_lang == lang && lang != RawLang::Punct {
            if lang == RawLang::En
                && !last_text.ends_with(' ')
                && !starts_with_punct(text)
                && !ends_with_punct(last_text)
            {
                last_text.push(' ');
            }
            last_text.push_str(text);
            return;
        }
    }
    spans.push((lang, text.to_string()));
}

// Prefer local syntax over the length of either neighboring clause.
fn digit_language(
    jieba: &Jieba,
    left: Option<&(RawLang, String)>,
    number: &str,
    right: Option<&(RawLang, String)>,
    default: Lang,
) -> Lang {
    let (before, prev) = left.map_or((RawLang::Punct, ""), |(l, s)| (*l, s.as_str()));
    let (after, next) = right.map_or((RawLang::Punct, ""), |(l, s)| (*l, s.as_str()));
    // Keep attached Latin identifiers together in Japanese too. A space
    // before a counter still gives the Japanese frontend the full "3人".
    if (before == RawLang::En
        && prev.ends_with(|c: char| c.is_ascii_alphabetic())
        && after == RawLang::Ja
        && !next.starts_with([
            '人', '年', '月', '日', '時', '分', '秒', '個', '本', '枚', '回', '円', '台', '歳',
            '部', '件',
        ]))
        || (before == RawLang::Ja
            && after == RawLang::En
            && number.ends_with(|c: char| c.is_ascii_digit())
            && next.starts_with(|c: char| c.is_ascii_uppercase()))
    {
        return Lang::En;
    }
    if before == RawLang::Ja || after == RawLang::Ja {
        return Lang::Ja;
    }
    // Units attached by tokenize_raw and explicit Chinese ordinals.
    if number.contains(|c: char| c.is_ascii_alphabetic() || c == '℃')
        || prev.trim_end().ends_with('第')
    {
        return Lang::Zh;
    }

    // Punctuation closes the clause on its left. A numeric suffix stays with
    // the English name (Windows 11, GPT-4o), even across a space.
    let left_en = before == RawLang::En && !ends_with_punct(prev.trim_end());
    let right_en = after == RawLang::En && !ends_with_punct(number.trim_end());
    if left_en
        && after == RawLang::Zh
        && let Some(unit) = quantity_unit(next, jieba)
    {
        // Resolve an ambiguous counter only where it would pull a numeric
        // suffix away from an English label (Windows 10升级 vs PDF 10份).
        let prefix = &next[..next.char_indices().nth(2).map_or(next.len(), |(i, _)| i)];
        let verb = jieba
            .tag(prefix, false)
            .first()
            .is_some_and(|word| word.word.len() > unit.len() && word.tag.starts_with('v'));
        if !verb {
            return Lang::Zh;
        }
    }
    if left_en || right_en {
        Lang::En
    } else if before == RawLang::Zh || after == RawLang::Zh {
        Lang::Zh
    } else if before == RawLang::En || after == RawLang::En || number.starts_with('$') {
        Lang::En
    } else {
        default
    }
}

fn assign_digit_lang_v2(
    spans: Vec<(RawLang, String)>,
    jieba: &Jieba,
    default: Lang,
) -> Vec<(Lang, String)> {
    let n = spans.len();
    if n == 0 {
        return Vec::new();
    }

    let mut langs: Vec<Lang> = spans
        .iter()
        .map(|(l, _)| match l {
            RawLang::En => Lang::En,
            RawLang::Zh => Lang::Zh,
            RawLang::Ja => Lang::Ja,
            RawLang::Punct | RawLang::Digit | RawLang::Unknown => default,
        })
        .collect();

    for (i, (kind, number)) in spans.iter().enumerate() {
        if *kind == RawLang::Digit {
            let left = i.checked_sub(1).map(|j| &spans[j]);
            langs[i] = digit_language(jieba, left, number, spans.get(i + 1), default);
        }
    }

    for i in 0..n {
        if spans[i].0 != RawLang::Digit && full_en(&spans[i].1) {
            langs[i] = Lang::En;
        }
    }

    for i in 0..n {
        if spans[i].0 == RawLang::Unknown {
            let cjk = full_cjk(&spans[i].1);
            if !cjk.is_empty() {
                langs[i] = default;
            } else if i > 0 {
                langs[i] = langs[i - 1];
            } else if i + 1 < n {
                langs[i] = langs[i + 1];
            } else {
                langs[i] = default;
            }
        }
    }

    let mut result: Vec<(Lang, String)> = Vec::new();
    for i in 0..n {
        let text = if spans[i].0 == RawLang::Unknown {
            let cjk = full_cjk(&spans[i].1);
            if cjk.is_empty() {
                spans[i].1.clone()
            } else {
                cjk
            }
        } else {
            spans[i].1.clone()
        };
        merge_lang(&mut result, langs[i], text);
    }
    result
}

fn merge_lang(result: &mut Vec<(Lang, String)>, lang: Lang, text: String) {
    if let Some((last_lang, last_text)) = result.last_mut() {
        if *last_lang == lang {
            if lang == Lang::En
                && !last_text.ends_with(' ')
                && !starts_with_punct(&text)
                && !ends_with_punct(last_text)
            {
                last_text.push(' ');
            }
            last_text.push_str(&text);
            return;
        }
    }
    result.push((lang, text));
}

fn merge_adjacent(spans: Vec<(Lang, String)>) -> Vec<LangSpan> {
    spans
        .into_iter()
        .map(|(lang, text)| LangSpan { lang, text })
        .filter(|s| !s.text.trim().is_empty())
        .collect()
}

/// Python `full_en`: ASCII-alphanumeric span with optional punctuation.
pub fn full_en(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let has_alpha = text.chars().any(|c| c.is_ascii_alphabetic());
    if !has_alpha {
        return false;
    }
    text.chars().all(|c| {
        c.is_ascii_alphanumeric()
            || c.is_ascii_punctuation()
            || c.is_ascii_whitespace()
            || "，。！？,.!?;:()[]{}'\"".contains(c)
    })
}

/// Extract CJK characters from unknown span.
pub fn full_cjk(text: &str) -> String {
    text.chars()
        .filter(|c| is_han(*c) || PUNCT_CHARS.contains(c) || c.is_ascii_digit())
        .collect()
}

pub(super) fn is_han(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)
}

fn is_punct_token(token: &str) -> bool {
    token.chars().all(|c| {
        PUNCT_CHARS.contains(&c)
            || spoken_symbol(c).is_some()
            || matches!(
                c,
                ';' | ':'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '<'
                    | '>'
                    | '-'
                    | '~'
                    | '$'
                    | '/'
                    | '+'
                    | '×'
                    | '÷'
                    | '='
                    | '⁰'
                    | '¹'
                    | '²'
                    | '³'
                    | '⁴'..='⁹' | 'ˣ' | 'ʸ' | 'ⁿ' | '℃'
            )
    })
}

fn starts_with_punct(text: &str) -> bool {
    text.chars().next().map_or(false, |c| {
        c.is_ascii_punctuation() || PUNCT_CHARS.contains(&c)
    })
}

fn ends_with_punct(text: &str) -> bool {
    text.chars().last().map_or(false, |c| {
        c.is_ascii_punctuation() || PUNCT_CHARS.contains(&c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_clauses_preserve_japanese_quotes_and_chinese_context() {
        let jieba = Jieba::new();
        let check = |text, expected: &[(Lang, &str)]| {
            let spans = get_spans(text, &jieba, Lang::Ja, false);
            let actual: Vec<_> = spans.iter().map(|s| (s.lang, s.text.as_str())).collect();
            assert_eq!(actual, expected, "{text}");
        };
        use Lang::{En, Ja, Zh};
        check(
            "他说「東京に行きます」然后走了.",
            &[(Zh, "他说"), (Ja, "東京に行きます"), (Zh, "然后走了.")],
        );
        check(
            "日本語で『你好世界』と言います.",
            &[(Ja, "日本語で"), (Zh, "你好世界"), (Ja, "と言います.")],
        );
        check(
            "佢話「ありがとう」,跟住講thank you.",
            &[
                (Zh, "佢話"),
                (Ja, "ありがとう,"),
                (Zh, "跟住講"),
                (En, "thank you."),
            ],
        );
        check(
            "你好こんにちはHello",
            &[(Zh, "你好"), (Ja, "こんにちは"), (En, "Hello")],
        );
        check(
            "来年は東京,大阪に行きます.",
            &[(Ja, "来年は東京,大阪に行きます.")],
        );
        check(
            "今日はGPT-4.1と5Gを試す.",
            &[
                (Ja, "今日は"),
                (En, "GPT-4.1"),
                (Ja, "と"),
                (En, "5 G"),
                (Ja, "を試す."),
            ],
        );
        assert_eq!(get_spans("你好,東京.", &jieba, Ja, true)[0].lang, Ja);
    }

    #[test]
    fn japanese_spans_keep_counters_and_route_english_words() {
        let jieba = Jieba::new();
        let spans = get_spans("今日は GPT 3人に会います。", &jieba, Lang::Ja, false);
        let contents: Vec<_> = spans
            .iter()
            .map(|span| (span.lang, span.text.trim()))
            .collect();
        assert_eq!(
            contents,
            [
                (Lang::Ja, "今日は"),
                (Lang::En, "GPT"),
                (Lang::Ja, "3人に会います。"),
            ]
        );
        assert_eq!(
            get_spans("入口。", &jieba, Lang::Ja, false)[0].lang,
            Lang::Ja
        );
        assert_eq!(
            get_spans("入口。", &jieba, Lang::Zh, false)[0].lang,
            Lang::Zh
        );
    }

    #[test]
    fn test_full_en() {
        assert!(full_en("hello"));
        assert!(full_en("GPT-SoVITS"));
        assert!(!full_en("你好"));
    }

    #[test]
    fn test_digit_before_zh_unit() {
        let jieba = Jieba::new();
        let spans = get_spans("2024年", &jieba, Lang::Zh, false);
        assert!(!spans.is_empty());
        assert_eq!(spans[0].lang, Lang::Zh);
    }

    #[test]
    fn test_preserves_space_after_comma() {
        let jieba = Jieba::new();
        let spans = get_spans("了, 这是一个Test", &jieba, Lang::Zh, false);
        let combined: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert!(
            combined.contains(", 这") || spans.iter().any(|s| s.text.contains(", 这")),
            "expected space after comma, got spans: {:?}",
            spans
        );
    }

    #[test]
    fn test_mixed_zh_en() {
        let jieba = Jieba::new();
        let spans = get_spans("你好hello世界", &jieba, Lang::Zh, false);
        assert!(spans.len() >= 2);
    }

    #[test]
    fn test_preserves_english_word_spaces() {
        let jieba = Jieba::new();
        let spans = get_spans("Change, Do you like it?", &jieba, Lang::Zh, false);
        let en_text: String = spans
            .iter()
            .filter(|s| s.lang == Lang::En)
            .map(|s| s.text.as_str())
            .collect();
        assert!(
            en_text.contains("Do you like it"),
            "expected spaced English words, got {:?}",
            en_text
        );
    }
}
