// Expand complete expressions while the surrounding words and operators are
// still available. Later stages interpret caret as a pause and slash as a unit.
use std::borrow::Cow;

use once_cell::sync::Lazy;
use regex::Regex;

use super::{
    en::normalize::{ordinal, spoken_number},
    lang::contains_kana,
    lang_segment::is_han,
    zh::number_normalization::number_text,
};

const SUPERSCRIPTS: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const OPERATORS: &str = "+−*×÷=<>≤≥≠≈±√^";

static TOKEN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?x)
        [0-9]+/[0-9]+ | (?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)%?
        | (?-u:\b(?:[a-zA-Z]|mc)\b) | [xyz] | π | √
        | \*\* | <= | >= | != | == | [()^+*/=<>−×÷≤≥≠≈±-] | [⁰¹²³⁴⁵⁶⁷⁸⁹]+
    ",
    )
    .unwrap()
});

pub(super) fn expand(text: &str) -> Cow<'_, str> {
    if !text
        .contains(|c| OPERATORS.contains(c) || SUPERSCRIPTS.contains(c) || matches!(c, '-' | '/'))
        || contains_kana(text)
    {
        return Cow::Borrowed(text);
    }
    // Allow 2x and 3y but keep the final letter of "multiply" in the word.
    let letter = |c: char| c.is_ascii_alphabetic();
    let mut tokens = TOKEN
        .find_iter(text)
        .filter(|m| {
            !matches!(m.as_str(), "x" | "y" | "z")
                || !(text[..m.start()].ends_with(letter) || text[m.end()..].starts_with(letter))
        })
        .peekable();
    let mut out = String::new();
    let mut copied = 0;
    while let Some(first) = tokens.next() {
        let start = first.start();
        let mut end = first.end();
        let mut parts = vec![first.as_str()];
        while let Some(next) =
            tokens.next_if(|m| text[end..m.start()].trim_matches([' ', '\t']).is_empty())
        {
            parts.push(next.as_str());
            end = next.end();
        }
        let before = &text[..start];
        let after = &text[end..];
        let expr = &text[start..end];
        let attached = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if before.ends_with(attached)
            || after.starts_with(attached)
            || before.ends_with(['.', ':'])
                && before
                    .chars()
                    .rev()
                    .nth(1)
                    .is_some_and(|c| c.is_ascii_digit())
            || after
                .strip_prefix('.')
                .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
            || !looks_like_math(expr)
        {
            continue;
        }
        let english = english_context(before, after, expr);
        if let Some(reading) = read_expression(&parts, english) {
            out.push_str(&text[copied..start]);
            out.push_str(&reading);
            copied = end;
        }
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[copied..]);
    Cow::Owned(out)
}

// Hyphenated IDs, dates, phone numbers and model names use the same
// separators. Treat compact subtraction conservatively outside equations.
fn looks_like_math(expr: &str) -> bool {
    if expr.contains("++") {
        return false;
    }
    if expr.contains(|c| OPERATORS.contains(c) || SUPERSCRIPTS.contains(c)) {
        return true;
    }
    if expr.contains('/') {
        return expr.matches('/').count() == 1
            && !expr.trim_start_matches('-').contains('-')
            && expr.contains(|c: char| c.is_ascii_digit());
    }
    expr.matches('-').count() == 1
        && (expr.contains(" - ")
            || expr.len() <= 5 && expr.bytes().all(|b| b.is_ascii_digit() || b == b'-'))
}

fn english_context(before: &str, after: &str, expr: &str) -> bool {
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
        .map_or_else(
            || expr.contains(|c: char| c.is_ascii_alphabetic()),
            |c| c.is_ascii_alphabetic(),
        )
}

fn read_expression(parts: &[&str], en: bool) -> Option<String> {
    let say = |english, chinese| if en { english } else { chinese };
    let equation = parts.contains(&"=");
    let mut words = Vec::new();
    let mut depth = 0usize;
    let mut operand = true;
    let mut operation = false;
    let mut tokens = parts.iter().copied().peekable();
    while let Some(token) = tokens.next() {
        // Implicit multiplication in 2(3+4), 2π and πr².
        if !operand && matches!(token, "(" | "π" | "√") {
            words.push(say("times", "乘以").to_owned());
            operation = true;
            operand = true;
        }
        if operand {
            match token {
                "-" | "−" => words.push(say("negative", "负").to_owned()),
                "+" => words.push(say("positive", "正").to_owned()),
                "√" => {
                    words.push(say("square root of", "根号").to_owned());
                    operation = true;
                }
                "(" => {
                    depth += 1;
                    words.push(say("open parenthesis", "左括号").to_owned());
                }
                "π" => {
                    words.push(say("pi", "派").to_owned());
                    operand = false;
                }
                "mc" => {
                    words.push("M C".to_owned());
                    operand = false;
                }
                s if s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic() => {
                    words.push(s.to_ascii_uppercase());
                    operand = false;
                }
                s if s.starts_with(|c: char| c.is_ascii_digit() || c == '.') => {
                    operation |= s.contains('/');
                    words.push(read_value(s, en, equation));
                    operand = false;
                }
                _ => return None,
            }
            continue;
        }
        if token == ")" {
            depth = depth.checked_sub(1)?;
            words.push(say("close parenthesis", "右括号").to_owned());
            continue;
        }
        operation = true;
        if token == "^" || token == "**" || token.starts_with(|c| SUPERSCRIPTS.contains(c)) {
            let power = if token == "^" || token == "**" {
                let negative = tokens.next_if(|t| matches!(*t, "-" | "−")).is_some();
                let n = tokens.next()?;
                if !n.bytes().all(|c| c.is_ascii_digit()) && !matches!(n, "n" | "x" | "y") {
                    return None;
                }
                if negative {
                    format!("-{n}")
                } else {
                    n.to_owned()
                }
            } else {
                token
                    .chars()
                    .map(|c| {
                        let d = SUPERSCRIPTS.chars().position(|v| v == c).unwrap();
                        (b'0' + d as u8) as char
                    })
                    .collect()
            };
            words.push(read_power(&power, en));
            continue;
        }
        if matches!(token, "x" | "y" | "z" | "r")
            && tokens
                .peek()
                .is_none_or(|s| !s.starts_with(|c: char| c.is_ascii_digit()))
        {
            words.push(token.to_ascii_uppercase());
            continue;
        }
        words.push(
            match token {
                "+" => say("plus", "加"),
                "-" | "−" => say("minus", "减"),
                "×" | "*" | "x" => say("times", "乘以"),
                "÷" | "/" => say("divided by", "除以"),
                "=" | "==" => say("equals", "等于"),
                "!=" | "≠" => say("is not equal to", "不等于"),
                "<" => say("is less than", "小于"),
                ">" => say("is greater than", "大于"),
                "<=" | "≤" => say("is less than or equal to", "小于等于"),
                ">=" | "≥" => say("is greater than or equal to", "大于等于"),
                "≈" => say("is approximately equal to", "约等于"),
                "±" => say("plus or minus", "加减"),
                _ => return None,
            }
            .to_owned(),
        );
        operand = true;
    }
    (operation && (!operand || parts.last() == Some(&"=")) && depth == 0)
        .then(|| words.join(say(" ", "")))
}

fn read_power(power: &str, en: bool) -> String {
    let n = power.trim_start_matches('-');
    let value = if n.starts_with(|c: char| c.is_ascii_alphabetic()) {
        n.to_ascii_uppercase()
    } else if en {
        spoken_number(n)
    } else {
        number_text(n)
    };
    match (en, power) {
        (true, "2") => "squared".to_owned(),
        (true, "3") => "cubed".to_owned(),
        (true, _) if n != power => format!("to the power of negative {value}"),
        (true, _) => format!("to the power of {value}"),
        (false, _) if n != power => format!("的负{value}次方"),
        (false, _) => format!("的{value}次方"),
    }
}

fn read_value(s: &str, en: bool, equation: bool) -> String {
    let number = if en { spoken_number } else { number_text };
    if let Some((a, b)) = s.split_once('/') {
        // Distinguish a division exercise (12/3=4) from a fraction (3/4).
        if equation && (a.len(), a) >= (b.len(), b) {
            return format!(
                "{}{}{}",
                number(a),
                if en { " divided by " } else { "除以" },
                number(b)
            );
        }
        return if en {
            fraction(a, b)
        } else {
            format!("{}分之{}", number(b), number(a))
        };
    }
    let n = s.trim_end_matches('%');
    let value = if n.contains(',') {
        number(&n.replace(',', ""))
    } else {
        number(n)
    };
    if n == s {
        value
    } else if en {
        format!("{value} percent")
    } else {
        format!("百分之{value}")
    }
}

fn fraction(a: &str, b: &str) -> String {
    let numerator = spoken_number(a);
    let denominator = match b {
        "0" | "1" => return format!("{numerator} over {}", spoken_number(b)),
        "2" if a != "1" => return format!("{numerator} halves"),
        "2" => "half".to_owned(),
        "4" => "quarter".to_owned(),
        _ => ordinal(b),
    };
    let plural = if a == "1" { "" } else { "s" };
    format!("{numerator} {denominator}{plural}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_expressions_follow_the_words_around_them() {
        for (input, expected) in [
            (
                "算一算，12 ÷ 3 = 4。Now 2 + 3 = 5.",
                "算一算，十二除以三等于四。Now two plus three equals five.",
            ),
            (
                "Multiply 6 × 8 = 48.",
                "Multiply six times eight equals forty-eight.",
            ),
            (
                "First, 3/4 + 1/4 = 1.",
                "First, three quarters plus one quarter equals one.",
            ),
            (
                "Check 12/3=4 and 50%=1/2.",
                "Check twelve divided by three equals four and fifty percent equals one half.",
            ),
            ("负数 −2.50 * 4 = -10", "负数 负二点五零乘以四等于负十"),
            ("试算 (2+3)×4=20", "试算 左括号二加三右括号乘以四等于二十"),
            ("计算1,000+200=1,200", "计算一千加二百等于一千二百"),
            ("面积是π≈3.14", "面积是派约等于三点一四"),
            (
                "Find 2x + 1 ≤ 7.",
                "Find two X plus one is less than or equal to seven.",
            ),
            ("What is 1+1=?", "What is one plus one equals?"),
            ("The area is A=πr².", "The area is A equals pi R squared."),
            ("请计算2(3+4)=14", "请计算二乘以左括号三加四右括号等于十四"),
        ] {
            assert_eq!(expand(input), expected, "{input}");
        }
    }

    #[test]
    fn powers_and_square_roots() {
        for (input, expected) in [
            ("x² + y² = z²", "X squared plus Y squared equals Z squared"),
            ("公式x^2+y^2=z^2", "公式X的二次方加Y的二次方等于Z的二次方"),
            (
                "Two examples are 2**3=8 and 10^-2=0.01.",
                "Two examples are two cubed equals eight and ten to the power of negative two equals zero point zero one.",
            ),
            ("中文√16=4", "中文根号十六等于四"),
            (
                "In English, √16 = 4.",
                "In English, square root of sixteen equals four.",
            ),
        ] {
            assert_eq!(expand(input), expected, "{input}");
        }
    }

    #[test]
    fn identifiers_dates_units_and_explicit_pauses_stay_intact() {
        for input in [
            "你好^世界",
            "C++17",
            "2026/01/02",
            "2026-01-02",
            "400-123-4567",
            "2m²",
            "Wi-Fi",
            "GPT-4",
            "A007",
            "482-019",
            "v2.1.3",
            "速度100MB/s",
            "下午3:30",
            "U.S. team",
        ] {
            assert_eq!(expand(input), input);
        }
    }
}
