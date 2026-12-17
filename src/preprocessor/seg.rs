// Sentence boundaries for inference and punctuation cleanup for phonemization.

use jieba_rs::Jieba;
use once_cell::sync::Lazy;
use regex::Regex;

use super::{lang::Lang, lang_segment::is_han};

pub const SPLITS: &[char] = &[
    '，', '。', '､', '｡', '？', '！', ',', '.', '?', '!', '~', ':', '：', ';', '；', '—', '…',
];

static CONSECUTIVE_PUNCTUATION: Lazy<Regex> = Lazy::new(|| {
    let punct: String = SPLITS
        .iter()
        .chain(&['!', '?', '…', ',', '.', '-'])
        .map(|c| regex::escape(&c.to_string()))
        .collect();
    let pattern = format!(r"([{punct}])([{punct}])+");
    Regex::new(&pattern).unwrap()
});

/// Collapse consecutive punctuation (Python `replace_consecutive_punctuation`).
pub fn replace_consecutive_punctuation(text: &str) -> String {
    CONSECUTIVE_PUNCTUATION
        .replace_all(text, |c: &regex::Captures| {
            let run = c.get(0).unwrap();
            let mut first = c[1].to_owned();
            // In "，-2℃" the sign belongs to the next number.
            if run.as_str().ends_with('-')
                && first != "-"
                && text[run.end()..].starts_with(decimal_digit)
            {
                first.push('-');
            }
            first
        })
        .into_owned()
}

const MAX_CHARS: usize = 510;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Pause {
    Clause,
    Sentence,
    Paragraph,
}

impl Pause {
    pub(crate) fn samples(self, sample_rate: u32, fragment_interval: f32) -> usize {
        let scale = match self {
            Self::Clause => 0.6,
            Self::Sentence => 1.0,
            Self::Paragraph => 1.5,
        };
        (sample_rate as f32 * fragment_interval.max(0.0) * scale) as usize
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SpeechChunk {
    pub(crate) text: String,
    pub(crate) pause_after: Pause,
    pub(crate) line_lang: Lang,
}

fn punctuation_pause(c: char) -> Option<Pause> {
    match c {
        '：' | ':' | '；' | ';' => Some(Pause::Clause),
        '。' | '｡' | '！' | '？' | '．' | '.' | '!' | '?' | '…' => Some(Pause::Sentence),
        _ => None,
    }
}

fn closer(c: char) -> bool {
    matches!(
        c,
        '”' | '’' | '"' | '\'' | '」' | '』' | '》' | '）' | ')' | '】' | ']'
    )
}

fn trailing_word(chars: &[char]) -> String {
    let start = chars
        .iter()
        .rposition(|c| !c.is_ascii_alphabetic())
        .map_or(0, |i| i + 1);
    chars[start..].iter().collect()
}

fn decimal_digit(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '０'..='９')
}

fn between_digits(chars: &[char], index: usize) -> bool {
    index > 0
        && decimal_digit(chars[index - 1])
        && chars.get(index + 1).copied().is_some_and(decimal_digit)
}

fn internal_period(chars: &[char], index: usize, following: &[char]) -> bool {
    if chars.get(index + 1).is_some_and(|&c| decimal_digit(c))
        && (index == 0
            || !chars[index - 1].is_ascii_alphabetic()
                && !matches!(chars[index - 1], '。' | '.' | '．'))
    {
        return true;
    }
    let Some(&previous) = chars[..index].last() else {
        return false;
    };
    let Some(&next) = following.first() else {
        return false;
    };
    if chars.get(index + 1).is_some_and(|&immediate| {
        previous.is_ascii_alphanumeric() && immediate.is_ascii_lowercase()
    }) {
        return true;
    }

    let word = trailing_word(&chars[..index]);
    let abbreviation = word.to_ascii_lowercase();
    if matches!(
        abbreviation.as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" | "no" | "fig"
    ) {
        return next.is_ascii_alphanumeric();
    }

    let dotted = word.len() == 1
        && index >= 3
        && chars[index - 2] == '.'
        && chars[index - 3].is_ascii_alphabetic();
    if dotted {
        if previous.is_ascii_uppercase() && super::lang_segment::is_han(next) {
            return true;
        }
        if chars.get(index + 1).is_some_and(char::is_ascii_alphabetic) || next.is_ascii_lowercase()
        {
            return true;
        }
        return matches!(
            (
                chars[index - 3].to_ascii_lowercase(),
                previous.to_ascii_lowercase()
            ),
            ('e', 'g') | ('i', 'e')
        ) && next.is_ascii_alphanumeric();
    }
    if word.len() == 1 && previous.is_ascii_uppercase() && next.is_ascii_uppercase() {
        // A spoken code ending in "three B." or "X Y." ends the sentence.
        let mut end = index - 1;
        while end > 0 && chars[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        let preceding = trailing_word(&chars[..end]);
        return !(preceding.len() == 1 && preceding.as_bytes()[0].is_ascii_uppercase()
            || super::en::normalize::DIGIT_NAMES.contains(&preceding.as_str()));
    }
    false
}

fn inside_url(chars: &[char], index: usize) -> bool {
    if !chars.get(index + 1).is_some_and(|c| {
        c.is_ascii_alphanumeric() || matches!(c, '/' | '%' | '#' | '_' | '~' | '@' | '=')
    }) {
        return false;
    }
    let start = chars[..index]
        .iter()
        .rposition(|c| !c.is_ascii() || c.is_whitespace() || matches!(c, '(' | '[' | '"' | '<'))
        .map_or(0, |position| position + 1);
    let prefix = chars[start..index]
        .iter()
        .take(8)
        .collect::<String>()
        .to_ascii_lowercase();
    prefix.starts_with("https://")
        || prefix.starts_with("http://")
        || prefix.starts_with("www.")
        || (prefix == "www" && chars[index] == '.')
        || (matches!(prefix.as_str(), "http" | "https")
            && chars[index..].starts_with(&[':', '/', '/']))
}

fn spoken_text(chars: &[char]) -> Option<String> {
    chars
        .iter()
        .any(|c| c.is_alphanumeric() || matches!(c, '￥' | '^'))
        .then(|| chars.iter().collect::<String>().trim().to_owned())
}

fn split_sentence_chunks(line: &str) -> Vec<SpeechChunk> {
    let line_lang = Lang::for_line(line);
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let (mut start, mut index, mut parentheses) = (0, 0, 0usize);
    while index < chars.len() {
        let c = chars[index];
        match c {
            '(' | '（' | '[' | '【' => parentheses += 1,
            ')' | '）' | ']' | '】' => parentheses = parentheses.saturating_sub(1),
            _ => {}
        }
        let Some(mut pause_after) = punctuation_pause(c) else {
            index += 1;
            continue;
        };
        if parentheses > 0
            || (matches!(c, ':' | '：') && between_digits(&chars, index))
            || (c.is_ascii() && inside_url(&chars, index))
        {
            index += 1;
            continue;
        }

        let mut end = index + 1;
        while let Some(next_pause) = chars.get(end).copied().and_then(punctuation_pause) {
            pause_after = pause_after.max(next_pause);
            end += 1;
        }
        let terminal_end = end;
        while end < chars.len() && closer(chars[end]) {
            end += 1;
        }
        let following_start = chars[end..]
            .iter()
            .position(|c| !c.is_whitespace())
            .map_or(chars.len(), |position| end + position);
        let following = &chars[following_start..];
        let next = following.first().copied();
        let internal = (matches!(c, '.' | '．')
            && terminal_end == index + 1
            && internal_period(&chars, index, following))
            || ((c == '…' || (c == '.' && terminal_end - index >= 3))
                && next.is_some_and(|next| next.is_alphabetic() && !next.is_uppercase()))
            || (end > terminal_end
                && next.is_some_and(|next| {
                    matches!(next, ',' | '，' | ';' | '；' | '—') || next.is_ascii_lowercase()
                }));
        if !internal && chars[start..index].iter().any(|c| c.is_alphanumeric()) {
            let text = chars[start..end]
                .iter()
                .collect::<String>()
                .trim()
                .to_owned();
            out.push(SpeechChunk {
                text,
                pause_after,
                line_lang,
            });
            start = end;
        }
        index = if internal { index + 1 } else { end };
    }
    if let Some(text) = spoken_text(&chars[start..]) {
        out.push(SpeechChunk {
            text,
            pause_after: Pause::Sentence,
            line_lang,
        });
    }
    out
}

// Approximate phone count before G2P. A Mandarin syllable usually has two
// phones, and digits and initials expand more than ordinary English letters.
const MIXED_BUDGET: usize = 160;
// Leave room to finish an English phrase at a language switch.
const SWITCH_LIMIT: usize = MIXED_BUDGET + 20;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Break {
    Punctuation,
    Language,
    Space,
    MandarinWord,
    NumericSpace,
}

fn speech_weight(c: char) -> usize {
    if decimal_digit(c) {
        3
    } else if is_han(c) || c.is_ascii_uppercase() {
        2
    } else {
        usize::from(!c.is_whitespace())
    }
}

fn mixed_boundary(chars: &[char], weight: usize, jieba: &Jieba) -> Option<usize> {
    // Balance the last two parts too, so the last few words stay in context.
    let target = weight.div_ceil(weight.div_ceil(MIXED_BUDGET));
    let mut prefix = 0;
    let mut best = None;
    for i in 1..chars.len().min(MAX_CHARS) {
        let left = chars[i - 1];
        let right = chars[i];
        prefix += speech_weight(left);
        if prefix > SWITCH_LIMIT || weight - prefix < MIXED_BUDGET / 4 {
            break;
        }
        if prefix < MIXED_BUDGET / 3 {
            continue;
        }
        let priority = if matches!(left, ',' | '，' | '、' | '—')
            && !between_digits(chars, i - 1)
            && !inside_url(chars, i - 1)
        {
            Break::Punctuation
        } else if is_han(left) && right.is_ascii_alphabetic()
            || left.is_ascii_alphabetic() && is_han(right)
        {
            Break::Language
        } else if left.is_whitespace()
            && right.is_alphabetic()
            && i >= 2
            && chars[i - 2].is_alphabetic()
        {
            if is_han(chars[i - 2]) != is_han(right) {
                Break::Language
            } else {
                Break::Space
            }
        } else if is_han(left) && is_han(right) {
            Break::MandarinWord
        } else if left.is_whitespace()
            && right.is_alphanumeric()
            && i >= 2
            && chars[i - 2].is_alphanumeric()
        {
            // Lists of codes such as "A007 B008" can have only these breaks.
            // Prefer other boundaries to keep "Windows 11" and "16 GB" together.
            Break::NumericSpace
        } else {
            continue;
        };
        if prefix > MIXED_BUDGET && priority != Break::Language {
            continue;
        }
        let candidate = (priority, prefix.abs_diff(target), i);
        if best.is_none_or(|old| candidate < old) {
            best = Some(candidate);
        }
    }
    let (priority, _, index) = best?;
    if priority != Break::MandarinWord {
        return Some(index);
    }

    // In continuous Mandarin, move the cut to a nearby word boundary.
    let start = index.saturating_sub(12);
    let context: String = chars[start..chars.len().min(index + 12)].iter().collect();
    let mut end = start;
    jieba
        .cut(&context, true)
        .into_iter()
        .map(|word| {
            end += word.chars().count();
            end
        })
        .filter(|&i| i <= index && is_han(chars[i - 1]) && is_han(chars[i]))
        .last()
        .or(Some(index))
}

fn bounded_chunks(text: &str, jieba: &Jieba, expanded: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    // URLs and digit strings can expand into long English-only phrases.
    let weighted = chars.iter().any(char::is_ascii_alphabetic)
        && (expanded || chars.iter().copied().any(is_han))
        && !super::lang::contains_kana(text);
    let mut weight = if weighted {
        chars.iter().copied().map(speech_weight).sum()
    } else {
        0
    };
    let mut remaining = chars.as_slice();
    let mut chunks = Vec::new();
    loop {
        let split = if weight > MIXED_BUDGET {
            mixed_boundary(remaining, weight, jieba)
        } else {
            None
        };
        let boundary = if let Some(index) = split {
            index
        } else if remaining.len() > MAX_CHARS {
            // Reserve one character for punctuation on a forced break.
            let cap = MAX_CHARS - 1;
            (cap / 2..cap)
                .rev()
                .find(|&i| {
                    matches!(remaining[i], ',' | '，' | ';' | '；' | ':' | '：')
                        && !between_digits(remaining, i)
                        && !inside_url(remaining, i)
                })
                .or_else(|| (cap / 2..cap).rev().find(|&i| remaining[i].is_whitespace()))
                .map_or(cap, |position| position + 1)
        } else {
            break;
        };
        let (part, rest) = remaining.split_at(boundary);
        chunks.extend(spoken_text(part));
        if weighted {
            weight -= part.iter().copied().map(speech_weight).sum::<usize>();
        }
        remaining = rest;
    }
    chunks.extend(spoken_text(remaining));
    chunks
}

/// Keep spoken boundaries before punctuation and language normalization.
pub(crate) fn pre_seg_text(text: &str, jieba: &Jieba) -> Vec<SpeechChunk> {
    let terminator = if super::clean::infer_lang_en(text) {
        '.'
    } else {
        '。'
    };
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut chunks: Vec<SpeechChunk> = Vec::new();
    for line in text.trim().lines() {
        if let Some(previous) = chunks.last_mut() {
            let line_break = if line.trim().is_empty() {
                Pause::Paragraph
            } else {
                Pause::Sentence
            };
            previous.pause_after = previous.pause_after.max(line_break);
        }
        let expanded = super::identifiers::expand(line);
        let expanded = super::math::expand(&expanded);
        let expanded_line = expanded != line;
        for sentence in split_sentence_chunks(&expanded) {
            let mut parts = bounded_chunks(&sentence.text, jieba, expanded_line)
                .into_iter()
                .peekable();
            while let Some(mut chunk) = parts.next() {
                let continues = parts.peek().is_some();
                let pause_after = if continues {
                    Pause::Clause
                } else {
                    sentence.pause_after
                };
                if !chunk.chars().rev().find(|&c| !closer(c)).is_some_and(|c| {
                    punctuation_pause(c) == Some(Pause::Sentence)
                        || pause_after == Pause::Clause
                            && (punctuation_pause(c).is_some()
                                || matches!(c, ',' | '，' | '、' | '—'))
                }) {
                    chunk.push(if continues { '，' } else { terminator });
                }
                if chunks.is_empty()
                    // A synthetic leading dot would turn 5G into .5G.
                    && !chunk.starts_with(decimal_digit)
                    && super::en::normalize::expand_initials(&chunk)
                        .chars()
                        .take_while(|c| !SPLITS.contains(c) && !matches!(c, '￥' | '^'))
                        .count()
                        < 4
                    && !chunk.chars().next().is_some_and(|c| SPLITS.contains(&c))
                    && chunk.chars().count() < MAX_CHARS
                {
                    chunk.insert(0, terminator);
                }
                chunks.push(SpeechChunk {
                    text: chunk,
                    pause_after,
                    line_lang: sentence.line_lang,
                });
            }
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    static JIEBA: Lazy<Jieba> = Lazy::new(Jieba::new);

    fn texts(chunks: Vec<SpeechChunk>) -> Vec<String> {
        chunks.into_iter().map(|chunk| chunk.text).collect()
    }

    #[test]
    fn test_collapse_punctuation() {
        assert_eq!(
            replace_consecutive_punctuation("你好，，世界"),
            "你好，世界"
        );
    }

    #[test]
    fn test_split_sentence_chunks_ignores_decimal() {
        assert_eq!(
            texts(split_sentence_chunks("价格是99.5元。")),
            vec!["价格是99.5元。"]
        );
    }

    #[test]
    fn test_pre_seg_keeps_short_prefix_with_text() {
        assert_eq!(texts(pre_seg_text("嗯", &JIEBA)), vec!["。嗯。"]);
    }

    #[test]
    fn test_pre_seg_splits_mixed_tail() {
        let chunks = pre_seg_text(
            "你好啊,这是一个测试.吃葡萄不吐葡萄皮,不吃葡萄倒吐葡萄皮.This demo is only for test  usage. If you find any 问题, 请修复它.",
            &JIEBA,
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.text.contains("This demo is only for test"))
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.text.contains("If you find any 问题"))
        );
    }

    #[test]
    fn english_abbreviations_decimals_and_urls_stay_inside_the_sentence() {
        assert_eq!(
            texts(split_sentence_chunks(
                "Dr. J. Smith paid 3.14 in the U.S. last week. Try e.g. https://example.com?q=1. Next sentence."
            )),
            [
                "Dr. J. Smith paid 3.14 in the U.S. last week.",
                "Try e.g. https://example.com?q=1.",
                "Next sentence."
            ]
        );
        assert_eq!(
            texts(split_sentence_chunks("We met at 9 a.m. Then we left.")),
            ["We met at 9 a.m.", "Then we left."]
        );
    }

    #[test]
    fn keeps_quoted_sentence_endings_and_inline_ellipses() {
        assert_eq!(
            texts(pre_seg_text(
                "他说：“价格是99.5元，你要买吗？”\n我想……先等等！\n\nShe asked “Why?” quietly. “Ready?!” Then we left.",
                &JIEBA
            )),
            [
                "。他说：",
                "“价格是99.5元，你要买吗？”",
                "我想……先等等！",
                "She asked “Why?” quietly.",
                "“Ready?!”",
                "Then we left."
            ]
        );
    }

    #[test]
    fn clause_pauses_preserve_times_ratios_and_inline_urls() {
        let chunks = pre_seg_text(
            "第二处是语音检测这套：基线慢慢平滑；继续。现在是12：30，比例16:9。进https://example.com:443/a?q=1。Next: done.",
            &JIEBA,
        );
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.pause_after)
                .collect::<Vec<_>>(),
            [
                Pause::Clause,
                Pause::Clause,
                Pause::Sentence,
                Pause::Sentence,
                Pause::Sentence,
                Pause::Clause,
                Pause::Sentence
            ]
        );
        assert_eq!(
            texts(chunks),
            [
                "第二处是语音检测这套：",
                "基线慢慢平滑；",
                "继续。",
                "现在是12：30，比例16:9。",
                "进H T T P S colon double slash example dot com colon four four three slash A question mark Q equals one。",
                "Next:",
                "done.",
            ]
        );
    }

    #[test]
    fn line_breaks_and_punctuation_share_one_pause() {
        let chunks = pre_seg_text(
            "检测结果如下：\r\n基线平滑。\n \t\r\n双阈值滞回\r结束。",
            &JIEBA,
        );
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.pause_after.samples(32000, 0.3))
                .collect::<Vec<_>>(),
            [9600, 14400, 9600, 9600]
        );
        assert_eq!(
            texts(chunks),
            ["检测结果如下：", "基线平滑。", "双阈值滞回。", "结束。"]
        );
        assert_eq!(Pause::Clause.samples(32000, 0.3), 5760);
        assert_eq!(Pause::Paragraph.samples(32000, 0.0), 0);
        assert_eq!(
            texts(pre_seg_text(
                "This sentence\ncontinues on a new line.",
                &JIEBA
            )),
            ["This sentence.", "continues on a new line."]
        );
    }

    #[test]
    fn japanese_context_stays_with_the_original_line() {
        let chunks = pre_seg_text("今日は雨です。東京。\r\n東京。\nｶﾞｯﾂ：入口｡", &JIEBA);
        let context: Vec<_> = chunks
            .iter()
            .map(|chunk| (chunk.text.as_str(), chunk.line_lang, chunk.pause_after))
            .collect();
        assert_eq!(
            context,
            [
                ("今日は雨です。", Lang::Ja, Pause::Sentence),
                ("東京。", Lang::Ja, Pause::Sentence),
                ("東京。", Lang::Zh, Pause::Sentence),
                ("ｶﾞｯﾂ：", Lang::Ja, Pause::Clause),
                ("入口｡", Lang::Ja, Pause::Sentence),
            ]
        );
    }

    #[test]
    fn mixed_sentences_keep_clauses_and_numeric_separators() {
        let input = concat!(
            "请先打开 Windows 11 上的应用程序并更新到 v2.1.3，",
            "确认显示的价格是1,299.99元并查看剩余的16GB内存，",
            "Please enter the code A007 and click the blue button，",
            "等到下午3:30再打开 ChatGPT 并保存所有的测试结果。"
        );
        let chunks = pre_seg_text(input, &JIEBA);
        assert!(chunks.len() > 1);
        let (last, rest) = chunks.split_last().unwrap();
        assert_eq!(last.pause_after, Pause::Sentence);
        for chunk in rest {
            assert!(chunk.text.ends_with('，'), "{}", chunk.text);
            assert_eq!(chunk.pause_after, Pause::Clause);
            assert_eq!(chunk.line_lang, Lang::Zh);
        }
        assert_eq!(
            texts(chunks).concat(),
            input.replace("A007", "A zero zero seven")
        );
    }

    #[test]
    fn unpunctuated_speech_keeps_english_phrases_and_mandarin_words() {
        let intro = "今天我们要一起测试实时翻译功能然后请大家用英语说出下面这段话";
        let english = concat!(
            "Before you start recording please make sure that your microphone is connected ",
            "and that you have selected the correct language for the meeting so that ",
            "everyone can follow the conversation in real time"
        );
        let ending = "接下来我们会用普通话重复一遍刚才的内容并且展示两种语言的字幕";
        let input = format!("{intro} {english} {ending}。");
        assert_eq!(
            bounded_chunks(&input, &JIEBA, false),
            [intro, english, &format!("{ending}。")]
        );

        let input = format!("请检查API{}", "图书馆".repeat(90));
        let parts = bounded_chunks(&input, &JIEBA, false);
        assert!(parts.len() > 2);
        assert!(parts.iter().all(|p| p.ends_with("图书馆")), "{parts:?}");
        assert_eq!(parts.concat(), input);
    }

    #[test]
    fn long_lists_of_product_codes_split_between_identifiers() {
        let codes = (0..60).map(|n| format!("A{n:03}")).collect::<Vec<_>>();
        let input = format!("请核对这些产品编号 {}", codes.join(" "));
        let parts = bounded_chunks(&input, &JIEBA, false);
        assert!(parts.len() > 2);
        assert_eq!(parts.join(" "), input);
    }

    #[test]
    fn expanded_addresses_and_codes_keep_the_next_sentence_separate() {
        let address = format!("Visit https://example.com/{}end.", "device1/".repeat(10));
        let parts = pre_seg_text(&address, &JIEBA);
        assert!(parts.len() > 1);
        assert_eq!(
            parts
                .iter()
                .map(|p| p.text.trim_end_matches('，'))
                .collect::<Vec<_>>()
                .join(" "),
            super::super::identifiers::expand(&address)
        );
        assert_eq!(
            texts(pre_seg_text(
                "Pair code is 12A-3B. Your PIN is 1234.",
                &JIEBA
            )),
            [
                "Pair code is one two A, three B.",
                "Your PIN is one two three four."
            ]
        );
    }

    #[test]
    fn splits_long_sentences_at_clauses_without_discarding_punctuation() {
        let left = "甲".repeat(300);
        let right = "乙".repeat(260);
        assert_eq!(
            texts(pre_seg_text(&format!("{left}，{right}。"), &JIEBA)),
            [format!("{left}，"), format!("{right}。")]
        );
    }
}
