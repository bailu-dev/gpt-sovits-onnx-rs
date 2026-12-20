//! Compare V5 Turbo Quality against a V2Pro bundle on the same text and reference.
use clap::Parser;
use gpt_sovits_onnx_rs::*;
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    /// V2Pro bundle providing the frontend and GPT.
    frontend: PathBuf,
    /// V5Turbo-quality directory, or "-" to measure the bundle's own V2Pro decoder.
    acoustic: PathBuf,
    /// Reference recording matching the embedded transcript.
    reference_wav: PathBuf,
    output_directory: PathBuf,
    /// Enable incremental V5 with this initial block size.
    #[arg(requires = "reference_frames")]
    first_tokens: Option<usize>,
    reference_frames: Option<usize>,
    /// Use nine longer prompts including dialogue, numbers and mixed English.
    #[arg(long)]
    complex: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let v2 = args.acoustic.as_os_str() == "-";
    let stream =
        args.first_tokens
            .zip(args.reference_frames)
            .map(|(first_tokens, reference_frames)| V5StreamOptions {
                first_tokens,
                reference_frames,
            });
    anyhow::ensure!(
        !v2 || stream.is_none(),
        "V2Pro uses eight tokens per initial block"
    );
    let root = &args.frontend;
    let out = &args.output_directory;
    fs::create_dir_all(out)?;
    #[cfg(target_os = "android")]
    {
        ort::init_from("./libonnxruntime.so")?
            .with_global_thread_pool(
                ort::environment::GlobalThreadPoolOptions::default()
                    .with_intra_threads(4)?
                    .with_inter_threads(1)?
                    .with_spin_control(false)?,
            )
            .commit();
        static ENV: std::sync::OnceLock<std::sync::Arc<ort::environment::Environment>> =
            std::sync::OnceLock::new();
        let _ = ENV.set(ort::environment::Environment::current()?);
    }
    configure_onnx_sessions(OnnxSessionOptions { spinning: false }).map_err(anyhow::Error::msg)?;
    let start = Instant::now();
    let mut model = if v2 {
        #[cfg(feature = "shared-ort-pool")]
        let model = TTSModel::from_bundle(root)?;
        #[cfg(not(feature = "shared-ort-pool"))]
        let model = TTSModel::from_bundle_with_decoder_threads(
            root,
            std::num::NonZeroUsize::new(2).unwrap(),
        )?;
        model
    } else {
        TTSModel::from_v5_fast(root, &args.acoustic)?
    };
    let load = start.elapsed();
    model.process_reference_sync(
        &args.reference_wav,
        include_str!("../doc/audio/reference.txt").trim(),
        LangId::Auto,
    )?;
    println!(
        "load_ms={:.1} reference_ms={:.1}",
        load.as_secs_f64() * 1000.,
        (start.elapsed() - load).as_secs_f64() * 1000.
    );
    let sampling = InferParams {
        temperature: 0.6,
        seed: Some(42),
        ..Default::default()
    }
    .to_sampling_params();
    let sets: &[(&str, &str)] = if args.complex {
        &[("complex", include_str!("../doc/benchmarks/v5-complex.txt"))]
    } else {
        &[
            (
                "original",
                include_str!("../doc/benchmarks/v5-mandarin.txt"),
            ),
            ("extra", include_str!("../doc/benchmarks/v5-heldout.txt")),
        ]
    };
    let corpus = std::iter::once(("warm", 0, "你好，我是小雨。")).chain(sets.iter().flat_map(
        |&(category, texts)| {
            texts
                .lines()
                .enumerate()
                .map(move |(i, text)| (category, i, text))
        },
    ));
    for (category, id, text) in corpus {
        let mut samples = Vec::new();
        let mut first = 0.;
        let mut end = 0_f64;
        let mut underruns = 0;
        let mut chunks = 0;
        let mut spec = None;
        let start = Instant::now();
        let mut arrivals = Vec::new();
        let mut gap = 0f64;
        let post = PostprocessParams {
            fragment_interval: 0.,
            ..Default::default()
        };
        let receive = |format: hound::WavSpec, pcm: Vec<f32>| {
            if pcm.is_empty() {
                return true;
            }
            let ms = 1000. * start.elapsed().as_secs_f64();
            if chunks == 0 {
                first = ms;
                spec = Some(format)
            } else if ms > end {
                gap += ms - end;
                underruns += 1;
            }
            end = end.max(ms) + 1000. * pcm.len() as f64 / f64::from(format.sample_rate);
            arrivals.push((ms, pcm.len()));
            samples.extend(pcm);
            chunks += 1;
            true
        };
        if v2 {
            model.synthesize_token_chunks_sync(
                text,
                sampling,
                LangId::Auto,
                post,
                TokenStreamOptions {
                    block_tokens: 8,
                    vits_left_context_tokens: None,
                },
                || false,
                receive,
            )?;
        } else if let Some(options) = stream {
            model.synthesize_v5_stream_sync(
                text,
                sampling,
                LangId::Auto,
                post,
                options,
                || false,
                receive,
            )?;
        } else {
            model.synthesize_v5_chunks_sync(
                text,
                sampling,
                LangId::Auto,
                post,
                || false,
                receive,
            )?;
        }

        let ms = 1000. * start.elapsed().as_secs_f64();
        let spec = spec.expect("missing PCM");
        assert_eq!(spec.sample_rate, if v2 { 32000 } else { 48000 });
        assert!(samples.iter().all(|x| x.is_finite()) && samples.iter().any(|x| x.abs() > 0.001));
        let audio = 1000. * samples.len() as f64 / f64::from(spec.sample_rate);
        println!("row,{category},{id},{first:.3},{ms:.3},{audio:.3},{chunks},{underruns}");
        println!(
            "arrivals,{category},{id},{gap:.3},{}",
            serde_json::to_string(&arrivals)?
        );
        if category != "warm" {
            let mut writer =
                hound::WavWriter::create(out.join(format!("{category}-{id}.wav")), spec)?;
            for sample in samples {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }
    }
    #[cfg(target_os = "android")]
    for path in ["/proc/self/status", "/proc/self/smaps_rollup"] {
        for line in fs::read_to_string(path)?.lines() {
            if ["VmHWM:", "Rss:", "Pss:", "Swap:"]
                .iter()
                .any(|k| line.starts_with(k))
            {
                println!("{line}");
            }
        }
    }
    Ok(())
}
