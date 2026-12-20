// Read technical strings before sentence splitting and numeric normalization.
// Labels and values may be separated by a colon, and URL punctuation is data.
use std::borrow::Cow;

use once_cell::sync::Lazy;
use regex::{Captures, Regex};

use super::{en::normalize::DIGIT_NAMES, lang_segment::is_han, zh::number_normalization};

static TECHNICAL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?ix-u)
        (?P<address>
            (?:https?://|\bwww\.|\b[a-z0-9._%+-]+@|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|cn|tw|dev|app)\b)
            [a-z0-9._/:?&=%+@\#~\-]*
        )
        |
        (?P<endpoint>\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?u:[:：])[0-9]{1,5}\b)
        |
        (?P<label>
            \b(?:imei(?:\x20+number)?|meeting\x20+id|pair(?:ing)?[\x20-]+code|verification\x20+code
                |passcode|code|(?:pin|otp)(?:\x20+code)?)\b
            |(?u:配对码|配對碼|配对代码|配對代碼|验证码|驗證碼|校验码|校驗碼|动态码|動態碼|安全码|安全碼|串号|串號|会议号|會議號)
        )
        (?P<join>[\x20\t]*(?u:[号號])?[\x20\t]*(?:is\b|(?u:[是为為]))?[\x20\t]*(?:[:=]|(?u:：))?[\x20\t]*)
        (?P<value>
            (?:[a-z]+-?)?[0-9][a-z0-9]*(?:-[a-z0-9]+)*(?:\x20+[0-9]{1,8}\b)*
            |(?-i:[A-Z]{2,8}(?:-[A-Z]{2,8})*)\b
        )
    ").unwrap()
});

pub(super) fn expand(text: &str) -> Cow<'_, str> {
    // Only fold characters used inside technical values. Sentence punctuation
    // still carries language and pause information for the splitter.
    let technical = |c| matches!(c, '％' | '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' | '＋' | '－' | '＝' | '＊' | '／' | '＾' | '＜' | '＞' | '．' | '　');
    if text.contains(technical) {
        let narrow: String = text
            .chars()
            .map(|c| match c {
                '　' => ' ',
                c if technical(c) => char::from_u32(c as u32 - 0xFEE0).unwrap(),
                _ => c,
            })
            .collect();
        return Cow::Owned(expand_ascii(&narrow).into_owned());
    }
    expand_ascii(text)
}

fn expand_ascii(text: &str) -> Cow<'_, str> {
    TECHNICAL.replace_all(text, |caps: &Captures<'_>| {
        if let Some(address) = caps.name("address") {
            return read_address(address.as_str());
        }
        if let Some(endpoint) = caps.name("endpoint") {
            let raw = endpoint.as_str();
            if raw
                .replace('：', ":")
                .parse::<std::net::SocketAddrV4>()
                .is_err()
            {
                return raw.to_owned();
            }
            let before = &text[..endpoint.start()];
            let after = &text[endpoint.end()..];
            let (ip, port) = raw.split_once([':', '：']).unwrap();
            if super::text_normalize::english_context(before, after, false) {
                let address = ip
                    .split('.')
                    .map(spell_code)
                    .collect::<Vec<_>>()
                    .join(" dot ");
                return format!("{address}, port {}", spell_code(port));
            }
            let digits = |s| number_normalization::digits(s, false);
            let address = ip.split('.').map(digits).collect::<Vec<_>>().join("点");
            return format!("{address}，端口{}", digits(port));
        }
        let label = &caps["label"];
        let join = &caps["join"];
        let value = &caps["value"];
        let matched = caps.get(0).unwrap();
        let before = &text[..matched.start()];
        let after = &text[matched.end()..];
        // Keep ordinary expressions such as "code v2.1" and "code HTTP" intact.
        if after
            .strip_prefix(['.', ','])
            .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
            || label.eq_ignore_ascii_case("code")
                && !value.contains(|c: char| c.is_ascii_digit())
                && join.trim().is_empty()
        {
            return matched.as_str().to_owned();
        }
        let chinese = label.contains(is_han)
            || join.contains(is_han)
            || (!join.trim_start().to_ascii_lowercase().starts_with("is")
                && before.trim_end().ends_with(is_han));
        let numeric = value.bytes().all(|b| !b.is_ascii_alphabetic());
        let imei = label.to_ascii_lowercase().starts_with("imei");
        let read = |group: &str| {
            if chinese && numeric {
                number_normalization::digits(group, false)
            } else if group.len() == 2
                && group.as_bytes()[0].is_ascii_alphabetic()
                && group.as_bytes()[0].eq_ignore_ascii_case(&group.as_bytes()[1])
            {
                format!("double {}", group[..1].to_ascii_uppercase())
            } else {
                spell_code(group)
            }
        };
        // Preserve the speaker's groups. Give a continuous IMEI five equal beats.
        let groups: Vec<_> =
            if imei && value.len() == 15 && value.bytes().all(|b| b.is_ascii_digit()) {
                (0..15).step_by(3).map(|i| read(&value[i..i + 3])).collect()
            } else {
                value
                    .split([' ', '-'])
                    .filter(|s| !s.is_empty())
                    .map(read)
                    .collect()
            };
        format!("{label}{join}{}", groups.join(", "))
    })
}

fn spell_code(code: &str) -> String {
    let mut out = String::new();
    for c in code.chars() {
        if !out.is_empty() {
            out.push(' ');
        }
        if let Some(digit) = c.to_digit(10) {
            out.push_str(DIGIT_NAMES[digit as usize]);
        } else {
            out.push(c.to_ascii_uppercase());
        }
    }
    out
}

fn read_address(raw: &str) -> String {
    let address = raw.trim_end_matches(['.', '?', ':']);
    let mut words = Vec::new();
    let mut start = 0;
    let mut chars = address.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        if ch.is_ascii_alphanumeric() {
            continue;
        }
        if start < index {
            words.push(address_word(&address[start..index]));
        }
        start = index + 1;
        words.push(
            match ch {
                '.' => "dot",
                ':' => "colon",
                '/' if chars.next_if(|&(_, c)| c == '/').is_some() => {
                    start += 1;
                    "double slash"
                }
                '/' => "slash",
                '?' => "question mark",
                '=' => "equals",
                '&' => "ampersand",
                '-' => "dash",
                '_' => "underscore",
                '#' => "hash",
                '+' => "plus",
                '%' => "percent",
                '@' => "at",
                '~' => "tilde",
                _ => unreachable!(),
            }
            .to_owned(),
        );
    }
    if start < address.len() {
        words.push(address_word(&address[start..]));
    }
    let mut result = words.join(" ");
    result.push_str(&raw[address.len()..]);
    result
}

fn address_word(word: &str) -> String {
    match word.to_ascii_lowercase().as_str() {
        "www" | "http" | "https" | "id" | "api" | "uk" | "cn" | "tw" | "io" | "zh" | "en" => {
            spell_code(word)
        }
        _ if word.len() == 1 || word.contains(|c: char| c.is_ascii_digit()) => spell_code(word),
        _ => word.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_preserve_delimiters_digits_and_sentence_endings() {
        for (raw, expected) in [
            (
                "打开https://example.com/pair?code=007&device=A7。",
                "打开H T T P S colon double slash example dot com slash pair question mark code equals zero zero seven ampersand device equals A seven。",
            ),
            (
                "Visit www.example.org:8080/v2/setup#pair.",
                "Visit W W W dot example dot org colon eight zero eight zero slash V two slash setup hash pair.",
            ),
            (
                "help_desk+2@example.org",
                "help underscore desk plus two at example dot org",
            ),
            ("example.com/a-b", "example dot com slash A dash B"),
        ] {
            assert_eq!(expand(raw), expected, "{raw}");
        }
    }

    #[test]
    fn identifiers_use_the_local_label_and_keep_zeros_and_groups() {
        for (raw, expected) in [
            (
                "IMEI is 490154203237518",
                "IMEI is four nine zero, one five four, two zero three, two three seven, five one eight",
            ),
            (
                "设备IMEI号为490154203237518",
                "设备IMEI号为四九零, 一五四, 二零三, 二三七, 五一八",
            ),
            ("配对码是482-019", "配对码是四八二, 零一九"),
            ("配對碼：AA-0079", "配對碼：double A, zero zero seven nine"),
            ("配对码为Ａ７０１", "配对码为A seven zero one"),
            (
                "Pair code: 482 019",
                "Pair code: four eight two, zero one nine",
            ),
            (
                "pairing code AB12-CD34",
                "pairing code A B one two, C D three four",
            ),
            (
                "验证码是123456。Your PIN is 0064.",
                "验证码是一二三四五六。Your PIN is zero zero six four.",
            ),
            ("OTP: 405018", "OTP: four zero five zero one eight"),
        ] {
            assert_eq!(expand(raw), expected, "{raw}");
        }
    }

    #[test]
    fn ordinary_numbers_and_words_keep_their_normal_reading() {
        for input in [
            "Use 1234 files",
            "Windows 11",
            "code v2.1.3",
            "pin the window",
            "U.S. team",
            "1,299.99元",
            "测试GPT-4和16GB内存",
        ] {
            assert_eq!(expand(input), input);
        }
    }
}
