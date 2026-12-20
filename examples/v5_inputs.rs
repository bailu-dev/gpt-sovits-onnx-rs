//! Line-based GPT frontend for scripts/benchmark_v5_turbo.py.
use clap::Parser;
use gpt_sovits_onnx_rs::{InferParams, LangId, TTSModel};
use serde_json::json;
use std::{
    fs,
    io::{self, BufRead, Write},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_path: PathBuf,
    #[arg(long)]
    ref_audio: PathBuf,
    #[arg(long)]
    ref_text: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    #[cfg(not(feature = "shared-ort-pool"))]
    let mut model = TTSModel::from_bundle_with_decoder_threads(
        &args.model_path,
        std::num::NonZeroUsize::new(2).unwrap(),
    )?;
    #[cfg(feature = "shared-ort-pool")]
    let mut model = TTSModel::from_bundle(&args.model_path)?;
    model.process_reference_sync(
        &args.ref_audio,
        fs::read_to_string(&args.ref_text)?.trim(),
        LangId::Auto,
    )?;
    let reference: serde_json::Value = serde_json::from_slice(&model.encode_reference()?)?;
    let sampling = InferParams {
        seed: Some(42),
        temperature: 0.6,
        ..Default::default()
    }
    .to_sampling_params();
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({
            "codes":reference["prompts"]["data"],
            "phones":reference["ref_seq"]["data"],
        })
    )?;
    out.flush()?;
    // The calibration API exposes the common GPT output before VITS. V5 builds
    // its own speaker features from audio instead of using the v2Pro ge tensor.
    for line in io::stdin().lock().lines() {
        let text = line?;
        let parts = model.qnn_calibration_inputs(text.trim(), sampling, LangId::Auto)?;
        anyhow::ensure!(parts.len() == 1, "Expected one segment per line: {text}");
        writeln!(
            out,
            "{}",
            json!({
                "codes":parts[0]["pred_semantic"],
                "phones":parts[0]["text_seq"],
            })
        )?;
        out.flush()?;
    }
    Ok(())
}
