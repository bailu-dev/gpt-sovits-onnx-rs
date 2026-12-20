use crate::preprocessor::phone_symbol::get_phone_symbol;
use ndarray::{Array2, s};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SilenceTag {
    /// Insertion point in the original phone sequence, just after the comma.
    pub(crate) index: usize,
    pub(crate) symbol: &'static str,
}

/// Insert pauses at their original phone offsets, starting at the end.
pub fn inject_silence_tokens(phones: &mut Vec<i64>, tags: &[SilenceTag]) {
    for tag in tags.iter().rev() {
        phones.insert(tag.index, get_phone_symbol(tag.symbol));
    }
}

/// Copy the original features in runs, leaving one zero row for each pause.
pub(super) fn align_silence_features(bert: Array2<f32>, tags: &[SilenceTag]) -> Array2<f32> {
    if tags.is_empty() {
        return bert;
    }
    let mut aligned = Array2::zeros((bert.nrows() + tags.len(), bert.ncols()));
    let mut start = 0;
    for (added, tag) in tags.iter().enumerate() {
        let end = tag.index + added;
        aligned
            .slice_mut(s![start + added..end, ..])
            .assign(&bert.slice(s![start..tag.index, ..]));
        start = tag.index;
    }
    aligned
        .slice_mut(s![start + tags.len().., ..])
        .assign(&bert.slice(s![start.., ..]));
    aligned
}
