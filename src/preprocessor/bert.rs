use std::{path::Path, str::FromStr, sync::Arc, time::Instant};

use anyhow::Ok;
use log::debug;
use ndarray::Array2;
use ort::{inputs, value::Tensor};
use tokenizers::Tokenizer;

use crate::{
    onnx_builder::create_onnx_cpu_session,
    preprocessor::{lang, utils::BERT_TOKENIZER},
};

#[derive(Debug)]
pub struct BertModel {
    model: Option<ort::session::Session>,
    tokenizers: Option<Arc<tokenizers::Tokenizer>>,
}

impl BertModel {
    pub fn new<P: AsRef<Path>>(path: Option<P>) -> anyhow::Result<Self> {
        let mut model = None;
        if let Some(path) = path {
            model = Some(create_onnx_cpu_session(path)?);
        }
        Ok(Self {
            model: model,
            tokenizers: Some(Arc::new(Tokenizer::from_str(BERT_TOKENIZER).unwrap())),
        })
    }

    pub fn get_bert(
        &mut self,
        text: &str,
        word2ph: &[i32],
        total_phones: usize,
        lang: lang::Lang,
    ) -> anyhow::Result<Array2<f32>> {
        if self.model.is_some() && self.tokenizers.is_some() && lang == lang::Lang::Zh {
            let tmp = self.get_real_bert(text, word2ph)?;
            debug!("use real bert, {}", text);
            anyhow::ensure!(
                tmp.nrows() == total_phones,
                "BERT returned {} rows for {total_phones} phones",
                tmp.nrows()
            );
            Ok(tmp)
        } else {
            debug!("use empty bert, {}", text);
            Ok(self.get_fake_bert(total_phones))
        }
    }

    fn get_real_bert(&mut self, text: &str, word2ph: &[i32]) -> anyhow::Result<Array2<f32>> {
        let tokenizer = self.tokenizers.as_ref().unwrap();
        let session = self.model.as_mut().unwrap();

        let encoding = tokenizer
            .encode_char_offsets(text, true)
            .map_err(|e| anyhow::anyhow!("BERT encoding failed: {e}"))?;
        anyhow::ensure!(
            word2ph.len() == text.chars().count(),
            "BERT character count mismatch"
        );
        let token_rows = super::utils::character_tokens(&encoding, word2ph.len());
        let (input_ids, attention_mask, token_type_ids): (Vec<i64>, Vec<i64>, Vec<i64>) = (
            encoding.get_ids().iter().map(|&id| id as i64).collect(),
            encoding
                .get_attention_mask()
                .iter()
                .map(|&m| m as i64)
                .collect(),
            encoding.get_type_ids().iter().map(|&t| t as i64).collect(),
        );

        let inputs = inputs![
            "input_ids" => Tensor::from_array(Array2::from_shape_vec((1, input_ids.len()), input_ids).unwrap()).unwrap(),
            "attention_mask" => Tensor::from_array(Array2::from_shape_vec((1, attention_mask.len()), attention_mask).unwrap()).unwrap(),
            "token_type_ids" => Tensor::from_array(Array2::from_shape_vec((1, token_type_ids.len()), token_type_ids).unwrap()).unwrap()
        ];

        let started = Instant::now();
        let bert_out = session.run(inputs)?;
        debug!("BERT inference time: {:?}", started.elapsed());
        let bert_feature = bert_out["bert_feature"]
            .try_extract_array::<f32>()?
            .to_owned();

        let bert_feature_2d: Array2<f32> = bert_feature.into_dimensionality()?;

        anyhow::ensure!(
            bert_feature_2d.nrows() + 2 == encoding.len(),
            "Unexpected BERT token count for {text:?}"
        );
        build_phone_level_feature(bert_feature_2d, word2ph, &token_rows)
    }

    fn get_fake_bert(&self, total_phones: usize) -> Array2<f32> {
        // The BERT model outputs features of size 1024
        Array2::<f32>::zeros((total_phones, 1024))
    }
}

// Expands word-level BERT features to phone-level features in one allocation.
fn build_phone_level_feature(
    res: Array2<f32>,
    word2ph: &[i32],
    tokens: &[Option<usize>],
) -> anyhow::Result<Array2<f32>> {
    let total_rows: usize = word2ph.iter().map(|&c| c.max(0) as usize).sum();
    let mut out = Array2::<f32>::zeros((total_rows, res.ncols()));
    let mut row = 0;
    for (&count, &token) in word2ph.iter().zip(tokens) {
        if count <= 0 {
            continue;
        }
        // The exported graph has already removed CLS and SEP.
        let index = token
            .and_then(|t| t.checked_sub(1))
            .filter(|&i| i < res.nrows())
            .ok_or_else(|| anyhow::anyhow!("Missing BERT token at phone {row}"))?;
        for _ in 0..count {
            out.row_mut(row).assign(&res.row(index));
            row += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessor::utils::character_tokens;
    use ndarray::array;

    #[test]
    fn phone_rows_follow_tokens_across_whitespace_and_shared_wordpieces() {
        let tokenizer = Tokenizer::from_str(BERT_TOKENIZER).unwrap();
        let encoding = tokenizer.encode_char_offsets("你 12 好", true).unwrap();
        let rows = character_tokens(&encoding, 6);
        assert_eq!(rows, [Some(1), None, Some(2), Some(2), None, Some(3)]);
        let features = array![[1.], [2.], [3.]];
        let expanded = build_phone_level_feature(features, &[2, 0, 1, 1, 0, 2], &rows).unwrap();
        assert_eq!(expanded, array![[1.], [1.], [2.], [2.], [3.], [3.]]);
    }

    #[test]
    fn missing_feature_rows_are_reported() {
        let features = array![[1.]];
        assert!(build_phone_level_feature(features, &[1, 1], &[Some(1), Some(2)]).is_err());
    }
}
