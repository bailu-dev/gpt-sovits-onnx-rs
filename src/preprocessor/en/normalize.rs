// English text normalization (Python text/english.py + expend.py subset)

use once_cell::sync::Lazy;
use regex::Regex;
use std::borrow::Cow;

use crate::preprocessor::{
    lang::Lang, seg::replace_consecutive_punctuation, text_normalize::normalize_digit_grouping,
};

static REP_MAP: &[(&str, &str)] = &[
    ("[;:：，；]", ","),
    ("[\"’]", "'"),
    ("。", "."),
    ("℃", "°C"),
    ("！", "!"),
    ("？", "?"),
];

static REP_PATTERN: Lazy<Regex> = Lazy::new(|| {
    let parts: Vec<String> = REP_MAP
        .iter()
        .map(|(from, _)| format!("({from})"))
        .collect();
    Regex::new(&parts.join("|")).unwrap()
});

static CLOCK: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b([01]?[0-9]|2[0-3]):([0-5][0-9])(?:\s*([AaPp])[Mm])?\b").unwrap());
static PHONE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b[0-9]{3}-[0-9]{3,4}-[0-9]{4}\b").unwrap());
// Units are case-sensitive: G in 5G and K in 4K are model labels.
const UNITS: &[(&str, &str)] = &[
    ("GHz", "gigahertz"),
    ("MHz", "megahertz"),
    ("kHz", "kilohertz"),
    ("Hz", "hertz"),
    ("KB", "kilobyte"),
    ("MB", "megabyte"),
    ("GB", "gigabyte"),
    ("TB", "terabyte"),
    ("Gbps", "gigabit per second"),
    ("Mbps", "megabit per second"),
    ("fps", "frame per second"),
    ("FPS", "frame per second"),
    ("min", "minute"),
    ("h", "hour"),
    ("mA", "milliamp"),
    ("V", "volt"),
    ("ms", "millisecond"),
    ("s", "second"),
    ("kg", "kilogram"),
    ("km", "kilometer"),
    ("mm", "millimeter"),
    ("cm", "centimeter"),
    ("m", "meter"),
    ("ml", "milliliter"),
    ("°C", "degree Celsius"),
];

static NUMBER: Lazy<Regex> = Lazy::new(|| {
    let units = UNITS
        .iter()
        .map(|&(unit, _)| unit)
        .collect::<Vec<_>>()
        .join("|");
    Regex::new(&format!(r"([+-]?)(\$?)([0-9]+(?:\.[0-9]+)*|\.[0-9]+)(?:(st\b|nd\b|rd\b|th\b|%)|\s*({units})(/s)?(?-u:\b))?")).unwrap()
});
static MODEL_NUMBER: Lazy<Regex> = Lazy::new(|| Regex::new(r"([A-Za-z])-(\d)").unwrap());
static DOTTED_INITIALS: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?-u:\b)(?:[A-Z]\.)+[A-Z](?-u:\b)\.?").unwrap());

/// Resolve dots while the following text (including adjacent Han) is still visible.
pub(crate) fn expand_initials(text: &str) -> Cow<'_, str> {
    if !text.contains('.') {
        return Cow::Borrowed(text);
    }
    DOTTED_INITIALS.replace_all(text, |caps: &regex::Captures| {
        let m = caps.get(0).unwrap();
        let mut letters = m.as_str().trim_end_matches('.').replace('.', " ");
        if m.as_str().ends_with('.') {
            let rest = &text[m.end()..];
            // A final dot can double as a sentence ending. Keep it before
            // a new capitalized sentence and at the end of the utterance.
            if rest.trim().is_empty()
                || rest.starts_with(char::is_whitespace)
                    && rest
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_uppercase())
            {
                letters.push('.');
            } else if rest.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                letters.push(' ');
            }
        }
        letters
    })
}

/// Normalize English text for G2P (punctuation + number expansion).
pub fn text_normalize_en(text: &str) -> String {
    // Resolve clocks before punctuation normalization turns colons into commas.
    let text = CLOCK.replace_all(text, |c: &regex::Captures| {
        let hour = cardinal(&c[1]);
        let mut clock = match &c[2] {
            "00" if c.get(3).is_some() => hour,
            "00" => format!("{hour} o'clock"),
            m if m.starts_with('0') => format!("{hour} oh {}", cardinal(m)),
            m => format!("{hour} {}", cardinal(m)),
        };
        if let Some(period) = c.get(3) {
            clock.push_str(&format!(" {} M", period.as_str().to_ascii_uppercase()));
        }
        clock
    });
    let replaced = REP_PATTERN.replace_all(&text, |caps: &regex::Captures| {
        for (i, (_, to)) in REP_MAP.iter().enumerate() {
            if caps.get(i + 1).is_some() {
                return to.to_string();
            }
        }
        caps[0].to_string()
    });
    // Read GPT-4 as "G P T four".
    let separated = MODEL_NUMBER.replace_all(&replaced, "$1 $2");
    let result = expand_numbers_en(&separated);
    let result = expand_basic_en(&result);
    replace_consecutive_punctuation(&result)
}

fn expand_numbers_en(text: &str) -> String {
    if !text.contains(|c: char| c.is_ascii_digit()) {
        return text.to_owned();
    }
    let text = normalize_digit_grouping(text, Lang::En);
    let text = PHONE.replace_all(&text, |c: &regex::Captures| {
        c[0].split('-').map(digits).collect::<Vec<_>>().join(", ")
    });
    NUMBER
        .replace_all(&text, |c: &regex::Captures| {
            let m = c.get(0).unwrap();
            let mut words = match &c[1] {
                "-" => "minus ".to_owned(),
                "+" => "plus ".to_owned(),
                _ => String::new(),
            };
            let value = &c[3];
            let suffix = c.get(4).map_or("", |m| m.as_str());
            words.push_str(&match suffix {
                "%" => format!("{} percent", spoken_number(value)),
                "st" | "nd" | "rd" | "th" => ordinal(value),
                _ if &c[2] == "$" => dollars(value),
                _ => spoken_number(value),
            });
            if let Some(symbol) = c.get(5) {
                let unit = UNITS.iter().find(|(s, _)| *s == symbol.as_str()).unwrap().1;
                let (noun, rest) = unit.split_once(' ').unwrap_or((unit, ""));
                words.push(' ');
                words.push_str(noun);
                if value != "1" && !noun.ends_with("hertz") {
                    words.push('s');
                }
                if !rest.is_empty() {
                    words.push(' ');
                    words.push_str(rest);
                }
                if c.get(6).is_some() {
                    words.push_str(" per second");
                }
            }
            if text[..m.start()].ends_with(|c: char| c.is_ascii_alphanumeric()) {
                words.insert(0, ' ');
            }
            if text[m.end()..].starts_with(|c: char| c.is_ascii_alphabetic()) {
                words.push(' ');
            }
            words
        })
        .into_owned()
}

fn cardinal(n: &str) -> String {
    let significant = n.trim_start_matches('0');
    if significant.is_empty() {
        "zero".into()
    } else if significant.len() > 21 {
        digits(n)
    } else {
        num2en::str_to_words(significant).unwrap_or_else(|_| digits(n))
    }
}

pub(in crate::preprocessor) const DIGIT_NAMES: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];

fn digits(s: &str) -> String {
    s.bytes()
        .map(|b| DIGIT_NAMES[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

pub(in crate::preprocessor) fn spoken_number(value: &str) -> String {
    let mut parts = value.split('.');
    let whole = parts.next().unwrap();
    let mut words = if whole.starts_with('0') && whole.len() > 1 {
        digits(whole)
    } else {
        cardinal(whole)
    };
    for part in parts {
        words.push_str(" point ");
        words.push_str(&digits(part));
    }
    words
}

fn dollars(value: &str) -> String {
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if fraction.len() > 2 || fraction.contains('.') {
        return format!("{} dollars", spoken_number(value));
    }
    let amount = cardinal(whole);
    let cents = cardinal(&format!("{fraction:0<2}"));
    let unit = if amount == "one" { "dollar" } else { "dollars" };
    if cents == "zero" {
        return format!("{amount} {unit}");
    }
    let cent_unit = if cents == "one" { "cent" } else { "cents" };
    if amount == "zero" {
        format!("{cents} {cent_unit}")
    } else {
        format!("{amount} {unit} and {cents} {cent_unit}")
    }
}

pub(in crate::preprocessor) fn ordinal(value: &str) -> String {
    if value.contains('.') {
        return spoken_number(value);
    }
    let mut words = cardinal(value);
    let start = words.rfind([' ', '-']).map_or(0, |i| i + 1);
    let last = &words[start..];
    let ending = match last {
        "one" => "first",
        "two" => "second",
        "three" => "third",
        "five" => "fifth",
        "eight" => "eighth",
        "nine" => "ninth",
        "twelve" => "twelfth",
        _ if last.ends_with('y') => {
            words.pop();
            words.push_str("ieth");
            return words;
        }
        _ => {
            words.push_str("th");
            return words;
        }
    };
    words.replace_range(start.., ending);
    words
}

/// Lightweight expansion of common English abbreviations.
fn expand_basic_en(text: &str) -> String {
    text.replace("e.g.", "for example")
        .replace("i.e.", "that is")
        .replace("etc.", "etc")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_punctuation() {
        assert!(text_normalize_en("Hello!").contains('!'));
    }

    #[test]
    fn test_normalize_integer() {
        let n = text_normalize_en("we propose 1 DSPGAN");
        assert!(n.contains("one"));
    }

    #[test]
    fn numbers_preserve_signs_precision_and_separators() {
        for (input, spoken) in [
            (
                "v2.1.03 and A007",
                "v two point one point zero three and A zero zero seven",
            ),
            (
                "-12.50% or +.05",
                "minus twelve point five zero percent or plus zero point zero five",
            ),
            ("1,000,000 and 3, 4", "one million and three, four"),
            (
                "1st 2nd 3rd 5th 11th 12th 20th 21st",
                "first second third fifth eleventh twelfth twentieth twenty-first",
            ),
            (
                "$1,234.50",
                "one thousand two hundred thirty-four dollars and fifty cents",
            ),
            ("$0.01 $1 $0.5", "one cent one dollar fifty cents"),
            ("Meet at 9:05 AM.", "Meet at nine oh five A M."),
            (
                "Call 123-456-7890.",
                "Call one two three, four five six, seven eight nine zero.",
            ),
            ("5℃", "five degrees Celsius"),
            (
                "1 kg, 3.5GHz, 16GB, 50MB/s",
                "one kilogram, three point five gigahertz, sixteen gigabytes, fifty megabytes per second",
            ),
        ] {
            assert_eq!(text_normalize_en(input), spoken, "{input}");
        }
    }
}
