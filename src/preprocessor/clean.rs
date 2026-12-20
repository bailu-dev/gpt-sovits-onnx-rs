// Global text cleaning before chunking and language segmentation.

use anyhow::{Result, bail};

use crate::preprocessor::text_normalize;

/// Keep explicit pauses distinct until the language-specific normalizer
/// knows which commas are punctuation and which belong to numbers.
pub fn normalize_input(text: &str) -> Result<String> {
    if text.trim().is_empty() {
        bail!("Input text is empty");
    }
    Ok(text_normalize::text_normalize(text))
}

/// True when input is English-only (no CJK) and should use English punctuation in chunking.
pub fn infer_lang_en(text: &str) -> bool {
    let t = text.trim();
    t.chars().any(|c| c.is_ascii_alphabetic())
        && !t
            .chars()
            .any(|c| matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF))
}
