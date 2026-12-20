//! V5 Turbo Quality uses the Fast sampler. The exported DiT tables cover t = 0, 1/4, 1/2, 3/4.
//! The two-step Euler solver reads entries 0 and 2.
use crate::{
    GSVError, LangId, PostprocessParams, SamplingParams, TTSModel, VitsReference,
    create_onnx_cpu_session, onnx_builder::create_onnx_cpu_session_with_threads,
};
use hound::WavSpec;
use ndarray::{Array2, Array3, ArrayD, ArrayView2, ArrayView3, Axis, Ix3, arr0, s};
use ort::{inputs, session::Session, value::TensorRef};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
    },
};

pub(super) const RATE: u32 = 48_000;
const HOP: usize = 480;
const CONTEXT: usize = 240;
const CHUNK: usize = 640;
const TAIL: usize = 32;
// The generator has a noncausal receptive field. Delay the right edge and
// supply left context on the next call so each sample is emitted once.
const HALO: usize = 16;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Prompt {
    ge: Array3<f32>,
    features: Array3<f32>,
    mel: Array3<f32>,
}

impl Prompt {
    pub(super) fn valid(&self) -> bool {
        let n = self.mel.len_of(Axis(2));
        (1..=CONTEXT).contains(&n)
            && self.ge.dim() == (1, 512, 1)
            && self.features.dim() == (1, 512, n)
            && self.mel.dim() == (1, 100, n)
            && self
                .ge
                .iter()
                .chain(&self.features)
                .chain(&self.mel)
                .all(|v| v.is_finite())
    }
}

pub(super) struct Fast {
    reference: PathBuf,
    features: Session,
    condition: Session,
    dit: Session,
    vocoder: Session,
}

// Box-Muller pairs make seeded sampling independent of any Python library.
fn noise(frames: usize, rng: &mut StdRng) -> Array3<f32> {
    let mut samples = Vec::with_capacity(100 * frames);
    for _ in 0..50 * frames {
        let r = (-2.0 * (1.0 - rng.random::<f32>()).ln()).sqrt() * 0.875;
        let (sin, cos) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
        samples.extend([r * cos, r * sin]);
    }
    Array3::from_shape_vec((1, 100, frames), samples).unwrap()
}

impl Fast {
    pub(super) fn load(root: &Path) -> Result<Self, GSVError> {
        let threads = if cfg!(feature = "shared-ort-pool") {
            None
        } else {
            NonZeroUsize::new(8)
        };
        let open = |name: &str| create_onnx_cpu_session_with_threads(root.join(name), threads);
        Ok(Self {
            reference: root.join("reference_audio.onnx"),
            features: open("features.onnx")?,
            condition: open("condition.onnx")?,
            dit: open("dit_int8.onnx")?,
            vocoder: open("vocoder_int8.onnx")?,
        })
    }

    fn encode(
        &mut self,
        codes: &ArrayD<i64>,
        phones: ArrayView2<'_, i64>,
        ge: &Array3<f32>,
    ) -> Result<Array3<f32>, GSVError> {
        if codes.is_empty() || phones.is_empty() {
            return Err("Empty V5 semantic or phoneme input".into());
        }
        let tokens = codes.view().into_shape_with_order((1, 1, codes.len()))?;
        let outputs = self.features.run(inputs![
            "codes" => TensorRef::from_array_view(tokens)?,
            "phones" => TensorRef::from_array_view(phones)?,
            "ge" => TensorRef::from_array_view(ge)?,
        ])?;
        let z = outputs["features"]
            .try_extract_array::<f32>()?
            .into_dimensionality::<Ix3>()?;
        if z.dim() != (1, 512, codes.len() * 4) {
            return Err("Unexpected V5 feature shape".into());
        }
        Ok(z.to_owned())
    }

    pub(super) fn prepare(
        &mut self,
        audio: &Array2<f32>,
        codes: &ArrayD<i64>,
        phones: &Array2<i64>,
    ) -> Result<Prompt, GSVError> {
        let mut session = create_onnx_cpu_session(&self.reference)?;
        let outputs = session.run(inputs!["audio" => TensorRef::from_array_view(audio)?])?;
        let ge = outputs["ge"]
            .try_extract_array::<f32>()?
            .into_dimensionality::<Ix3>()?
            .to_owned();
        let mel = outputs["mel"]
            .try_extract_array::<f32>()?
            .into_dimensionality::<Ix3>()?;
        let features = self.encode(codes, phones.view(), &ge)?;
        let end = features.len_of(Axis(2)).min(mel.len_of(Axis(2)));
        let start = end.saturating_sub(CONTEXT);
        let prompt = Prompt {
            ge,
            features: features.slice(s![.., .., start..end]).to_owned(),
            mel: mel.slice(s![.., .., start..end]).to_owned(),
        };
        if !prompt.valid() {
            return Err("Invalid V5 reference features".into());
        }
        Ok(prompt)
    }

    fn render(
        &mut self,
        prompt: &Prompt,
        target: &Array3<f32>,
        rng: &mut StdRng,
        cancelled: &impl Fn() -> bool,
        mut emit: impl FnMut(Vec<f32>, bool) -> bool,
    ) -> Result<bool, GSVError> {
        let mut context = Context::new(prompt, CONTEXT);
        let frames = target.len_of(Axis(2));
        for i in (0..frames).step_by(CHUNK) {
            let end = (i + CHUNK).min(frames);
            let last = end == frames;
            let part = target.slice(s![.., .., i..end]);
            let Some(pcm) = self.render_block(&mut context, part, end - i, last, rng, cancelled)?
            else {
                return Ok(false);
            };
            if !emit(pcm, last) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // Only the committed frames advance the reference and the vocoder. Any
    // extra frames in part give the noncausal encoder and DiT right context.
    fn render_block(
        &mut self,
        context: &mut Context,
        part: ArrayView3<'_, f32>,
        commit: usize,
        last: bool,
        rng: &mut StdRng,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<Vec<f32>>, GSVError> {
        if cancelled() {
            return Ok(None);
        }
        let Context {
            prefix,
            guide,
            history,
        } = context;
        let n = guide.len_of(Axis(2));
        let width = part.len_of(Axis(2));
        if commit == 0 || commit > width || (!last && commit < 2 * HALO) || n + width > 1000 {
            return Err("Invalid V5 diffusion window".into());
        }
        let mut features = Array3::<f32>::zeros((1, 512, n + width));
        features.slice_mut(s![.., .., ..n]).assign(prefix);
        features.slice_mut(s![.., .., n..]).assign(&part);
        let mut padded = Array3::<f32>::zeros((1, 100, n + width));
        padded.slice_mut(s![.., .., ..n]).assign(guide);
        let cond = self.condition.run(inputs![
            "features" => TensorRef::from_array_view(&features)?,
            "prompt" => TensorRef::from_array_view(&padded)?,
        ])?;
        let mut state = noise(n + width, rng);
        state.slice_mut(s![.., .., ..n]).fill(0.);
        for j in [0i64, 2] {
            if cancelled() {
                return Ok(None);
            }
            let step = arr0(j);
            let outputs = self.dit.run(inputs![
                "noise" => TensorRef::from_array_view(&state)?,
                "condition" => &cond["condition"],
                "step" => TensorRef::from_array_view(&step)?,
            ])?;
            let velocity = outputs["velocity"]
                .try_extract_array::<f32>()?
                .into_dimensionality::<Ix3>()?;
            if velocity.dim() != state.dim() {
                return Err("Unexpected DiT output shape".into());
            }
            state
                .slice_mut(s![.., .., n..])
                .scaled_add(0.5, &velocity.slice(s![.., .., n..]));
        }

        let left = history.len_of(Axis(2));
        let mut mel = Array3::<f32>::zeros((1, 100, left + commit));
        mel.slice_mut(s![.., .., ..left]).assign(history);
        mel.slice_mut(s![.., .., left..])
            .assign(&state.slice(s![.., .., n..n + commit]));
        if !last {
            let tail = TAIL.min(n);
            prefix
                .slice_mut(s![.., .., n - tail..])
                .assign(&part.slice(s![.., .., commit - tail..commit]));
            guide
                .slice_mut(s![.., .., n - tail..])
                .assign(&mel.slice(s![.., .., left + commit - tail..]));
            *history = mel.slice(s![.., .., left + commit - 2 * HALO..]).to_owned();
        }
        if cancelled() {
            return Ok(None);
        }
        let start = left.saturating_sub(HALO);
        let stop = left + commit - if last { 0 } else { HALO };
        let input = mel.mapv_into(|v| (v + 1.) * 7. - 12.);
        let output = self
            .vocoder
            .run(inputs!["mel" => TensorRef::from_array_view(&input)?])?;
        let (_, pcm) = output["audio"].try_extract_tensor::<f32>()?;
        if pcm.len() != (left + commit) * HOP || !pcm.iter().all(|x| x.is_finite()) {
            return Err("Invalid V5 vocoder output".into());
        }

        Ok((!cancelled()).then(|| pcm[start * HOP..stop * HOP].to_vec()))
    }
}

struct Context {
    prefix: Array3<f32>,
    guide: Array3<f32>,
    history: Array3<f32>,
}

impl Context {
    fn new(prompt: &Prompt, frames: usize) -> Self {
        let start = prompt.mel.len_of(Axis(2)).saturating_sub(frames);
        Self {
            prefix: prompt.features.slice(s![.., .., start..]).to_owned(),
            guide: prompt.mel.slice(s![.., .., start..]).to_owned(),
            history: Array3::zeros((1, 100, 0)),
        }
    }
}

const LOOKAHEAD: usize = 5;

/// First diffusion window and acoustic reference length for incremental V5.
#[derive(Clone, Copy, Debug)]
pub struct V5StreamOptions {
    /// Semantic tokens in the first block. Four are held for vocoder context.
    pub first_tokens: usize,
    /// Reference length in 10 ms frames, bounded by the cached Fast prompt.
    pub reference_frames: usize,
}

impl Default for V5StreamOptions {
    fn default() -> Self {
        Self {
            first_tokens: if cfg!(target_os = "android") { 24 } else { 12 },
            reference_frames: 100,
        }
    }
}

struct Job {
    phones: Arc<[i64]>,
    tokens: Vec<i64>,
    start: usize,
    last: bool,
    pause: usize,
}

impl TTSModel {
    /// Emit 48 kHz PCM at V5 diffusion chunk boundaries. A short sentence
    /// produces one callback. Returning false stops the current request.
    pub fn synthesize_v5_chunks_sync(
        &mut self,
        text: &str,
        sampling: SamplingParams,
        lang: LangId,
        postprocess: PostprocessParams,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(WavSpec, Vec<f32>) -> bool,
    ) -> Result<(), GSVError> {
        let reference = self
            .ref_data
            .clone()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?;
        let VitsReference::V5(prompt) = &reference.vits else {
            return Err("Expected V5 Fast reference".into());
        };
        if cancelled() {
            return Ok(());
        }
        let spec = self.output_spec;
        let mut rng = match sampling.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_os_rng(),
        };
        for (chunk, pause) in self.text_processor.prepare_speech_chunks(text, lang)? {
            if cancelled() {
                break;
            }
            let phones = &chunk.phone_ids;
            let Some(codes) = self.synthesize_semantic_with_progress(
                &chunk.bert,
                phones,
                &reference,
                sampling,
                || (!cancelled()).then_some(()),
                |_, _| !cancelled(),
            )?
            else {
                break;
            };
            let fast = self
                .v5
                .as_mut()
                .ok_or_else(|| GSVError::from("Expected V5 Fast model"))?;
            let target = fast.encode(
                &codes,
                ArrayView2::from_shape((1, phones.len()), phones)?,
                &prompt.ge,
            )?;
            let silence = pause.samples(RATE, postprocess.fragment_interval);
            if !fast.render(prompt, &target, &mut rng, &cancelled, |mut audio, last| {
                crate::postprocess::finish_fragment(&mut audio, if last { silence } else { 0 });
                emit(spec, audio)
            })? {
                break;
            }
        }
        Ok(())
    }

    /// Render growing blocks as GPT decodes. The callback runs on the acoustic
    /// worker and may return false to stop both halves of the pipeline.
    pub fn synthesize_v5_stream_sync(
        &mut self,
        text: &str,
        sampling: SamplingParams,
        lang: LangId,
        postprocess: PostprocessParams,
        options: V5StreamOptions,
        cancelled: impl Fn() -> bool + Sync,
        mut emit: impl FnMut(WavSpec, Vec<f32>) -> bool + Send,
    ) -> Result<(), GSVError> {
        if !(8..=96).contains(&options.first_tokens)
            || !(32..=CONTEXT).contains(&options.reference_frames)
        {
            return Err("Expected 8–96 first tokens and 32–240 reference frames".into());
        }
        let reference = self
            .ref_data
            .clone()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?;
        let VitsReference::V5(prompt) = &reference.vits else {
            return Err("Expected V5 Fast reference".into());
        };
        if cancelled() {
            return Ok(());
        }
        let spec = self.output_spec;
        let sentences = self.text_processor.prepare_speech_chunks(text, lang)?;
        let mut fast = self
            .v5
            .take()
            .ok_or_else(|| GSVError::from("Expected V5 Fast model"))?;
        let stopped = AtomicBool::new(false);
        let stop = || stopped.load(Ordering::Relaxed) || cancelled();
        let result = std::thread::scope(|scope| {
            let (sender, receiver) = sync_channel::<Job>(1);
            let renderer = &mut fast;
            let stopped = &stopped;
            let worker = scope.spawn(move || -> Result<(), GSVError> {
                let mut rng = match sampling.seed {
                    Some(seed) => StdRng::seed_from_u64(seed),
                    None => StdRng::from_os_rng(),
                };
                let mut context = Context::new(prompt, options.reference_frames);
                for job in receiver {
                    if stop() {
                        break;
                    }
                    let end = job.tokens.len();
                    let codes = ArrayD::from_shape_vec(ndarray::IxDyn(&[1, 1, end]), job.tokens)?;
                    let features = renderer.encode(
                        &codes,
                        ArrayView2::from_shape((1, job.phones.len()), &job.phones)?,
                        &prompt.ge,
                    )?;
                    let part = features.slice(s![.., .., 4 * job.start..]);
                    let commit = 4 * (end - job.start - if job.last { 0 } else { LOOKAHEAD });
                    let Some(mut pcm) = renderer.render_block(
                        &mut context,
                        part,
                        commit,
                        job.last,
                        &mut rng,
                        &stop,
                    )?
                    else {
                        break;
                    };
                    crate::postprocess::finish_fragment(
                        &mut pcm,
                        if job.last { job.pause } else { 0 },
                    );
                    if !emit(spec, pcm) {
                        stopped.store(true, Ordering::Relaxed);
                        break;
                    }
                    if job.last {
                        context = Context::new(prompt, options.reference_frames);
                    }
                }
                Ok(())
            });
            let produce = || -> Result<(), GSVError> {
                for (chunk, pause) in sentences {
                    if stop() {
                        break;
                    }
                    let phones: Arc<[i64]> = chunk.phone_ids.into();
                    let pause = pause.samples(RATE, postprocess.fragment_interval);
                    let mut start = 0;
                    let mut block = options.first_tokens;
                    let result = self.synthesize_semantic_with_progress(
                        &chunk.bert,
                        &phones,
                        &reference,
                        sampling,
                        || (!stop()).then_some(()),
                        |tokens, last| {
                            if stop() {
                                return false;
                            }
                            if last && start == 0 {
                                return true;
                            }
                            if !last && tokens.len() < start + block + LOOKAHEAD {
                                return true;
                            }
                            let sent = sender
                                .send(Job {
                                    phones: phones.clone(),
                                    tokens: tokens.to_vec(),
                                    start,
                                    last,
                                    pause,
                                })
                                .is_ok();
                            if !last {
                                start += block;
                                // The first callback withholds four tokens of vocoder
                                // context. Let playback build a margin before growing.
                                block = if start == options.first_tokens {
                                    block.min(20)
                                } else {
                                    (block * 5).div_ceil(4).min(96)
                                };
                            }
                            sent
                        },
                    )?;
                    let Some(codes) = result else { break };
                    if start == 0
                        && sender
                            .send(Job {
                                phones,
                                tokens: codes.into_raw_vec_and_offset().0,
                                start,
                                last: true,
                                pause,
                            })
                            .is_err()
                    {
                        break;
                    }
                }
                Ok(())
            };
            let produced = produce();
            drop(sender);
            worker
                .join()
                .map_err(|_| GSVError::from("V5 renderer panicked"))?
                .and(produced)
        });
        self.v5 = Some(fast);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_noise_is_repeatable_and_has_turbo_temperature() {
        let draw = |seed| noise(CHUNK, &mut StdRng::seed_from_u64(seed));
        let a = draw(42);
        assert_eq!(a.dim(), (1, 100, CHUNK));
        assert_eq!(a, draw(42));
        assert_ne!(a, draw(7));
        assert!(a.mean().unwrap().abs() < 0.02);
        assert!((a.std(0.) - 0.875).abs() < 0.02);
    }

    #[test]
    fn prompt_requires_aligned_finite_features() {
        let mut prompt = Prompt {
            ge: Array3::zeros((1, 512, 1)),
            features: Array3::zeros((1, 512, CONTEXT)),
            mel: Array3::zeros((1, 100, CONTEXT)),
        };
        assert!(prompt.valid());
        prompt.mel[[0, 0, 0]] = f32::NAN;
        assert!(!prompt.valid());
        prompt.mel = Array3::zeros((1, 100, CONTEXT - 1));
        assert!(!prompt.valid());
        prompt.mel = Array3::zeros((1, 100, CONTEXT + 1));
        prompt.features = Array3::zeros((1, 512, CONTEXT + 1));
        assert!(!prompt.valid());
    }

    #[cfg(not(feature = "shared-ort-pool"))]
    #[test]
    #[ignore = "requires the V2Pro frontend and V5 Turbo Fast graphs"]
    fn runtime_roundtrip() -> Result<(), GSVError> {
        use crate::InferParams;
        let frontend = std::env::var("V5_FRONTEND")
            .unwrap_or_else(|_| "models/gpt-sovits/V2Pro-quality".into());
        let acoustic = std::env::var("V5_ACOUSTIC")
            .unwrap_or_else(|_| "models/gpt-sovits/V5Turbo-quality".into());
        let mut model = TTSModel::from_v5_fast(Path::new(&frontend), Path::new(&acoustic))?;
        model.process_reference_sync(
            "doc/audio/reference.wav",
            include_str!("../doc/audio/reference.txt").trim(),
            LangId::Auto,
        )?;
        assert!(model.sv_embedding().is_none());
        assert!(model.sovits.is_none());
        assert!(model.reference_sessions.is_none());
        let cached = model.encode_reference()?;
        let params = InferParams {
            seed: Some(42),
            temperature: 0.6,
            ..Default::default()
        }
        .to_sampling_params();
        let post = PostprocessParams {
            fragment_interval: 0.,
            ..Default::default()
        };
        let text = include_str!("../doc/benchmarks/v5-mandarin.txt")
            .lines()
            .nth(2)
            .unwrap();
        let (spec, audio) = model.synthesize_sync(text, params, LangId::Auto, post)?;
        assert_eq!(spec.sample_rate, RATE);
        assert!(audio.len() > CHUNK * HOP);
        assert_eq!(audio.len() % (4 * HOP), 0);
        assert!(audio.iter().all(|v| v.is_finite()));
        assert!(audio.iter().any(|v| v.abs() > 0.01));
        model.ref_data = None;
        model.restore_reference(&cached)?;
        let mut chunks = Vec::new();
        model.synthesize_v5_chunks_sync(
            text,
            params,
            LangId::Auto,
            post,
            || false,
            |_, pcm| {
                chunks.push(pcm);
                true
            },
        )?;
        assert_eq!(chunks[0].len(), (CHUNK - HALO) * HOP);
        assert_eq!(chunks.concat(), audio);
        model.synthesize_v5_chunks_sync(
            text,
            params,
            LangId::Auto,
            post,
            || true,
            |_, _| panic!("cancelled"),
        )?;
        let mut count = 0;
        model.synthesize_v5_chunks_sync(
            text,
            params,
            LangId::Auto,
            post,
            || false,
            |_, _| {
                count += 1;
                false
            },
        )?;
        assert_eq!(count, 1);

        let options = V5StreamOptions::default();
        let mut first = Vec::new();
        model.synthesize_v5_stream_sync(
            text,
            params,
            LangId::Auto,
            post,
            options,
            || false,
            |_, pcm| {
                first.push(pcm);
                false
            },
        )?;
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].len(), (4 * options.first_tokens - HALO) * HOP);
        model.synthesize_v5_stream_sync(
            text,
            params,
            LangId::Auto,
            post,
            options,
            || true,
            |_, _| panic!("cancelled"),
        )?;
        let mut stream = Vec::new();
        model.synthesize_v5_stream_sync(
            text,
            params,
            LangId::Auto,
            post,
            options,
            || false,
            |format, pcm| {
                assert_eq!(format.sample_rate, RATE);
                assert!(!pcm.is_empty());
                stream.push(pcm);
                true
            },
        )?;
        assert_eq!(first[0], stream[0]);
        assert!(stream.len() > chunks.len());
        assert_eq!(stream.concat().len(), audio.len());
        assert!(stream.iter().flatten().all(|x| x.is_finite()));

        // With no preview and the normal acoustic context the two paths
        // use the same tokens, noise and vocoder input.
        let short = "好呀！";
        let (_, expected) = model.synthesize_sync(short, params, LangId::Auto, post)?;
        let mut actual = Vec::new();
        model.synthesize_v5_stream_sync(
            short,
            params,
            LangId::Auto,
            post,
            V5StreamOptions {
                first_tokens: 96,
                reference_frames: CONTEXT,
            },
            || false,
            |_, pcm| {
                actual.extend(pcm);
                true
            },
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }
}
