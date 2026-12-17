// text/en/g2p_en.rs
use std::{collections::HashMap, path::Path, str::FromStr, time::Instant};

use anyhow::{Ok, Result};
use arpabet::Arpabet;
use log::debug;
use ndarray::{Array, s};
use once_cell::sync::Lazy;
use ort::{inputs, session::Session, value::Tensor};
use regex::Regex;
use tokenizers::Tokenizer;

use crate::{onnx_builder::create_onnx_cpu_session, preprocessor::dict};

static MINI_BART_G2P_TOKENIZER: &str =
    include_str!("../../../resource/tokenizer.mini-bart-g2p.json");

static DECODER_START_TOKEN_ID: u32 = 2;

#[allow(unused)]
static BOS_TOKEN: &str = "<s>";
#[allow(unused)]
static EOS_TOKEN: &str = "</s>";

#[allow(unused)]
static BOS_TOKEN_ID: u32 = 0;
static EOS_TOKEN_ID: u32 = 2;

static TOKEN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i:\bwi-fi\b)|[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?|[^\s\w]").unwrap()
});

// Use letter names for these exact spellings, even when CMU has a word or
// a name under the same lowercase key.
const LETTER_NAMES: &[&str] = &[
    "A", "AE", "AI", "AR", "GB", "KB", "MB", "TB", "GPS", "HUD", "ID", "IO", "iOS", "IOS", "IP",
    "IT", "LED", "OS", "UN", "US",
];

static HOMOGRAPHS: Lazy<HashMap<&'static str, Vec<&'static str>>> = Lazy::new(|| {
    let mut m = HashMap::new();
    m.insert("read", vec!["R", "IY1", "D"]);
    m.insert("complex", vec!["K", "AH0", "M", "P", "L", "EH1", "K", "S"]);
    m
});

pub struct G2PEnModel {
    encoder_model: Session,
    decoder_model: Session,
    tokenizer: Tokenizer,
}

impl G2PEnModel {
    pub fn new<P: AsRef<Path>>(encoder_path: P, decoder_path: P) -> Result<Self> {
        let encoder_model = create_onnx_cpu_session(encoder_path)?;
        let decoder_model = create_onnx_cpu_session(decoder_path)?;
        let tokenizer = Tokenizer::from_str(MINI_BART_G2P_TOKENIZER)
            .map_err(|e| anyhow::anyhow!("load g2p_en tokenizer error: {}", e))?;

        Ok(Self {
            encoder_model,
            decoder_model,
            tokenizer,
        })
    }

    pub fn get_phoneme(&mut self, text: &str) -> Result<Vec<String>> {
        debug!("processing {:?}", text);
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("encode error: {}", e))?;
        let input_ids = encoding
            .get_ids()
            .iter()
            .map(|x| *x as i64)
            .collect::<Vec<i64>>();
        let mut decoder_input_ids = vec![DECODER_START_TOKEN_ID as i64];

        let input_id_len = input_ids.len();
        let input_ids_tensor =
            Tensor::from_array(Array::from_shape_vec((1, input_id_len), input_ids.clone())?)?;
        let attention_mask_tensor =
            Tensor::from_array(Array::from_elem((1, input_id_len), 1 as i64))?;
        let started = Instant::now();
        let encoder_outputs = self.encoder_model.run(inputs![
            "input_ids" => &input_ids_tensor,
            "attention_mask" => &attention_mask_tensor
        ])?;
        debug!("English G2P encoder time: {:?}", started.elapsed());

        let started = Instant::now();
        for _ in 0..50 {
            let encoder_output = encoder_outputs["last_hidden_state"].view();

            let decoder_input_ids_tensor = Tensor::from_array(Array::from_shape_vec(
                (1, decoder_input_ids.len()),
                decoder_input_ids.clone(),
            )?)?;

            let outputs = self.decoder_model.run(inputs![
                "input_ids" => decoder_input_ids_tensor,
                "encoder_attention_mask" => &attention_mask_tensor,
                "encoder_hidden_states" => encoder_output,
            ])?;

            let output_array = outputs["logits"].try_extract_array::<f32>()?;

            let last_token_logits = &output_array.slice(s![0, output_array.shape()[1] - 1, ..]);

            let next_token_id = last_token_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as i64)
                .ok_or_else(|| anyhow::anyhow!("failed to compute argmax"))?;

            decoder_input_ids.push(next_token_id);
            if next_token_id == EOS_TOKEN_ID as i64 {
                break;
            }
        }
        debug!("English G2P decoder time: {:?}", started.elapsed());

        let decoder_input_ids = decoder_input_ids
            .iter()
            .map(|x| *x as u32)
            .collect::<Vec<u32>>();
        Ok(self
            .tokenizer
            .decode(&decoder_input_ids, true)
            .map_err(|e| anyhow::anyhow!("g2p_en decode error: {}", e))?
            .split(" ")
            .map(|v| v.to_owned())
            .collect::<Vec<String>>())
    }
}

pub struct G2pEn {
    model: Option<G2PEnModel>,
    arpabet: Arpabet,
}

impl G2pEn {
    pub fn new<P: AsRef<Path>>(path: Option<P>) -> Result<Self> {
        let arpabet = arpabet::load_cmudict().clone();
        if let Some(path) = path {
            let path = path.as_ref();
            Ok(G2pEn {
                model: Some(G2PEnModel::new(
                    path.join("encoder_model.onnx"),
                    path.join("decoder_model.onnx"),
                )?),
                arpabet: arpabet,
            })
        } else {
            Ok(G2pEn {
                model: None,
                arpabet: arpabet,
            })
        }
    }

    pub fn g2p(&mut self, text: &str) -> Result<Vec<String>> {
        if let Some(v) = dict::en_word_dict(text) {
            return Ok(v.to_owned());
        }

        let text = super::normalize::expand_initials(text);
        let mut phonemes = Vec::new();
        for token in tokenize_en(&text) {
            phonemes.extend(self.g2p_token(token)?);
        }
        Ok(phonemes)
    }

    fn g2p_token(&mut self, token: &str) -> Result<Vec<String>> {
        if token.chars().all(|c| !c.is_ascii_alphabetic()) {
            return Ok(vec![token.to_string()]);
        }

        let lower = token.to_ascii_lowercase();
        if let Some(phones) = dict::en_word_dict(token).or_else(|| dict::en_word_dict(&lower)) {
            return Ok(phones.to_vec());
        }

        // Keep the original case through possessives and initialism plurals.
        let stem = token
            .strip_suffix("'s")
            .or_else(|| token.strip_suffix("'S"))
            .or_else(|| token.strip_suffix('s').filter(|s| is_upper_run(s)));
        if let Some(stem) = stem {
            let mut phones = self.g2p_token(stem)?;
            match phones.last().map(String::as_str) {
                Some("P" | "T" | "K" | "F" | "TH" | "HH") => phones.push("S".into()),
                Some("S" | "Z" | "SH" | "ZH" | "CH" | "JH") => {
                    phones.extend(["AH0".into(), "Z".into()]);
                }
                Some(_) => phones.push("Z".into()),
                None => {}
            }
            return Ok(phones);
        }

        if matches!(lower.as_str(), "wifi" | "wi-fi") {
            return Ok(["W", "AY1", "F", "AY2"].map(String::from).to_vec());
        }
        if LETTER_NAMES.contains(&token)
            || matches!(
                lower.as_str(),
                "imei" | "url" | "https" | "http" | "www" | "otp"
            )
        {
            return Ok(self.spell(&lower));
        }
        if let Some(phones) = homograph_phones(&lower) {
            return Ok(phones);
        }
        if let Some(phones) = self.arpabet.get_polyphone_str(&lower) {
            return Ok(phones.iter().map(|&p| p.to_string()).collect());
        }

        // A word model tends to merge repeated letters (HTTP) or drop vowels (LLM).
        // Keep known words like NASA and HELLO on the dictionary path above.
        if is_upper_run(token)
            && token.len() <= 6
            && !matches!(token, "COVID" | "GIF" | "JSON" | "ONNX" | "VITS" | "XBOX")
        {
            return Ok(self.spell(&lower));
        }

        // Split a capitalized suffix only after whole-word lookup (OpenAI, ChatGPT).
        let base = token.trim_end_matches(|c: char| c.is_ascii_uppercase());
        let suffix = &token[base.len()..];
        if !base.is_empty() && suffix.len() >= 2 {
            let mut phones = self.g2p_token(base)?;
            phones.extend(self.g2p_token(suffix)?);
            return Ok(phones);
        }

        if let Some(model) = &mut self.model {
            return model.get_phoneme(&lower);
        }

        // Raw words are discarded by the phone filter. Keep unknown words audible
        // when the optional English prediction model is absent.
        Ok(self.spell(&lower))
    }

    fn spell(&self, lower: &str) -> Vec<String> {
        let mut phones = Vec::new();
        for (index, letter) in lower.char_indices() {
            if letter == 'a' {
                phones.push("EY1".into());
            } else if letter.is_ascii_alphabetic()
                && let Some(name) = self.arpabet.get_polyphone_str(&lower[index..index + 1])
            {
                phones.extend(name.iter().map(|&p| p.to_owned()));
            }
        }
        phones
    }
}

fn is_upper_run(token: &str) -> bool {
    token.len() >= 2 && token.bytes().all(|b| b.is_ascii_uppercase())
}

fn tokenize_en(text: &str) -> impl Iterator<Item = &str> {
    TOKEN_RE.find_iter(text).map(|m| m.as_str())
}

fn homograph_phones(word: &str) -> Option<Vec<String>> {
    HOMOGRAPHS
        .get(word)
        .map(|phones| phones.iter().map(|p| p.to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_en() {
        assert!(tokenize_en("hello, world").eq(["hello", ",", "world"]));
    }

    #[test]
    fn test_homograph_read() {
        let phones = homograph_phones("read").unwrap();
        assert_eq!(phones[0], "R");
    }

    #[test]
    fn test_possessive() {
        let mut g2p = G2pEn::new(None::<&str>).unwrap();
        let phones = g2p.g2p("cat's").unwrap();
        assert!(!phones.is_empty());
    }

    #[test]
    fn case_distinguishes_initials_from_words() {
        let mut g = G2pEn::new(None::<&str>).unwrap();
        assert_eq!(g.g2p("AI").unwrap(), ["EY1", "AY1"]);
        assert_eq!(g.g2p("IT").unwrap(), ["AY1", "T", "IY1"]);
        assert_eq!(g.g2p("US").unwrap(), ["Y", "UW1", "EH1", "S"]);
        assert_eq!(
            g.g2p("It is us").unwrap(),
            ["IH1", "T", "IH1", "Z", "AH1", "S"]
        );
        assert_eq!(g.g2p("A a").unwrap(), ["EY1", "AH0"]);
        for word in [
            "HELLO", "WORLD", "CAT", "NO", "NASA", "NATO", "WiFi", "iPhone",
        ] {
            assert_eq!(
                g.g2p(word).unwrap(),
                g.g2p(&word.to_ascii_lowercase()).unwrap(),
                "{word}"
            );
        }
    }

    #[test]
    fn initials_survive_suffixes_punctuation_and_compounds() {
        check_initials(G2pEn::new(None::<&str>).unwrap());
    }

    #[test]
    #[ignore = "requires an English model directory via GSV_TEST_G2P_EN"]
    fn initials_take_priority_over_model_prediction() {
        let dir = std::env::var_os("GSV_TEST_G2P_EN").unwrap();
        check_initials(G2pEn::new(Some(dir)).unwrap());
    }

    fn check_initials(mut g: G2pEn) {
        for (input, spoken) in [
            ("U.S. team", "U S team"),
            ("U.S.A.", "U S A."),
            ("OpenAI's", "open A I's"),
            ("ChatGPT", "chat G P T"),
            ("iOS", "I O S"),
            ("HTTP", "H T T P"),
            ("LLM", "L L M"),
            ("AIGC", "A I G C"),
            ("GPUs", "G P U's"),
            ("AI, AR and OS!", "A I, A R and O S!"),
        ] {
            assert_eq!(g.g2p(input).unwrap(), g.g2p(spoken).unwrap(), "{input}");
        }
        for name in ["Wi-Fi", "WiFi", "WIFI", "wi-fi"] {
            assert_eq!(g.g2p(name).unwrap(), ["W", "AY1", "F", "AY2"]);
        }
        assert_eq!(g.g2p("AI's").unwrap(), ["EY1", "AY1", "Z"]);
        assert_eq!(g.g2p("US's").unwrap(), ["Y", "UW1", "EH1", "S", "AH0", "Z"]);
    }
}
