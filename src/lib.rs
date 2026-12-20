use hound::{WavReader, WavSpec};
use log::{debug, info};
use ndarray::{
    Array1, Array2, ArrayBase, ArrayD, ArrayView2, Axis, IxDyn, OwnedRepr, concatenate, s,
};
use ort::{
    inputs,
    session::{Session, SessionInputValue, SessionOutputs},
    value::TensorRef,
};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;
use std::{fs::File, path::Path};
use tokio::task::block_in_place;

mod cpu_info;
mod error;
mod infer_params;
mod logits_sampler;
mod onnx_builder;
pub use onnx_builder::{OnnxSessionOptions, configure_onnx_sessions};
mod postprocess;
mod preprocessor;
#[cfg(target_os = "android")]
mod qnn_pipeline;
mod sv;
mod t2s_cache;
mod token_stream;
pub use token_stream::TokenStreamOptions;
mod v5;
pub use v5::V5StreamOptions;
mod vocoder;

use onnx_builder::create_onnx_cpu_session;
pub use postprocess::{PostprocessParams, audio_postprocess, recovery_order};
pub use preprocessor::LangId;
pub use preprocessor::lang::Lang;
pub use preprocessor::{TextProcessor, bert, en, phoneme_finalize, text_normalize, zh};

use logits_sampler::Sampler;
use preprocessor::{bert::BertModel, en::g2p_en::G2pEn, zh::g2pw::G2PW};
use t2s_cache::{CACHE_RESERVE, CacheLayout, LayerCache, SharedKvCache};
use vocoder::Vocoder;

pub use error::GSVError;
pub use infer_params::InferParams;
pub use logits_sampler::{SamplingParams, SamplingParamsBuilder};

use crate::{onnx_builder::BIG_CORES, sv::SvModel};

const T2S_DECODER_EOS: i64 = 1024;
const VOCAB_SIZE: usize = 1025;
const DEFAULT_NUM_LAYERS: usize = 24;
// The prefill prediction is step zero in GPT-SoVITS infer_panel_batch_infer.
const MIN_SEMANTIC_TOKENS: usize = 11;
const MAX_DECODER_STEPS: usize = 1500;
/// Product of VITS `upsample_rates` for v2 / v2Pro / v2ProPlus (`[10, 8, 2, 2, 2]`).
const VITS_UPSAMPLE_RATE: usize = 640;
const VITS_FRAMES_PER_TOKEN: usize = 2;

/// Expected VITS waveform length before postprocess, matching Python
/// `pred_semantic.shape[0] * 2 * upsample_rate`.
fn vits_output_samples(semantic_token_count: usize) -> usize {
    semantic_token_count * VITS_FRAMES_PER_TOKEN * VITS_UPSAMPLE_RATE
}

/// The stopping prediction is discarded even if only the mode selected EOS.
/// Keep the prefix and all accepted predictions in one sequence for sampling.
fn accept_semantic_token(
    sequence: &mut Vec<i64>,
    prefix_len: usize,
    sampled: i64,
    mode: i64,
) -> bool {
    if sampled == T2S_DECODER_EOS
        || mode == T2S_DECODER_EOS
        || sequence.len() - prefix_len + 1 >= MAX_DECODER_STEPS
    {
        return false;
    }
    sequence.push(sampled);
    true
}

static STANDALONE_TOKIO_RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

fn t2s_num_layers_from_session(session: &Session) -> usize {
    let n = session
        .inputs()
        .iter()
        .filter(|input| input.name().starts_with("ik_cache_"))
        .count();
    if n == 0 { DEFAULT_NUM_LAYERS } else { n }
}

fn t2s_kv_io_names(num_layers: usize) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let ik = (0..num_layers).map(|i| format!("ik_cache_{}", i)).collect();
    let iv = (0..num_layers).map(|i| format!("iv_cache_{}", i)).collect();
    let k = (0..num_layers).map(|i| format!("k_cache_{}", i)).collect();
    let v = (0..num_layers).map(|i| format!("v_cache_{}", i)).collect();
    (ik, iv, k, v)
}

fn take_kv_pair(
    output: &mut SessionOutputs<'_>,
    key: &str,
    value: &str,
) -> Result<LayerCache, GSVError> {
    let key = output
        .remove(key)
        .ok_or_else(|| GSVError::from(format!("Missing T2S decoder output {key}")))?;
    let value = output
        .remove(value)
        .ok_or_else(|| GSVError::from(format!("Missing T2S decoder output {value}")))?;
    Ok((key, value))
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ReferenceData {
    ref_seq: Array2<i64>,
    ref_bert: Array2<f32>,
    vits: VitsReference,
    ssl_shape: Vec<usize>,
    prompts: ArrayD<i64>,
    sv_emb: Option<ArrayD<f32>>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum VitsReference {
    Audio(Array2<f32>),
    Features(ArrayD<f32>),
    V5(v5::Prompt),
}

struct ReferencePaths {
    ssl: std::path::PathBuf,
    encoder: std::path::PathBuf,
    sv: Option<std::path::PathBuf>,
    vits: Option<std::path::PathBuf>,
}

struct ReferenceSessions {
    ssl: Session,
    encoder: Session,
    sv: Option<SvModel>,
    vits: Option<Session>,
}

impl ReferencePaths {
    fn open(&self) -> Result<ReferenceSessions, GSVError> {
        Ok(ReferenceSessions {
            ssl: create_onnx_cpu_session(&self.ssl)?,
            encoder: create_onnx_cpu_session(&self.encoder)?,
            sv: self
                .sv
                .as_ref()
                .map(create_onnx_cpu_session)
                .transpose()?
                .map(SvModel::new),
            vits: self
                .vits
                .as_ref()
                .map(create_onnx_cpu_session)
                .transpose()?,
        })
    }
}

pub struct TTSModel {
    text_processor: TextProcessor,
    sovits: Option<Vocoder>,
    v5: Option<Box<v5::Fast>>,
    reference_paths: ReferencePaths,
    reference_sessions: Option<ReferenceSessions>,
    t2s_fs_decoder: Session,
    t2s_s_decoder: Session,
    t2s_shared_layout: Option<CacheLayout>,
    ref_data: Option<Arc<ReferenceData>>,
    t2s_dec_ik: Vec<String>,
    t2s_dec_iv: Vec<String>,
    t2s_k_cache_out: Vec<String>,
    t2s_v_cache_out: Vec<String>,
    num_layers: usize,
    output_spec: WavSpec,
}

impl TTSModel {
    /// Capture real text and semantic inputs for calibrating a QNN VITS generator.
    pub fn qnn_calibration_inputs(
        &mut self,
        text: &str,
        sampling: SamplingParams,
        lang: LangId,
    ) -> Result<Vec<serde_json::Value>, GSVError> {
        let reference = self
            .ref_data
            .as_ref()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?
            .clone();
        let VitsReference::Features(ge) = &reference.vits else {
            return Err(GSVError::from(
                "QNN calibration requires a split VITS reference graph",
            ));
        };
        let mut inputs = Vec::new();
        for (_, phones, bert) in self.text_processor.get_phone_and_bert(text, lang)? {
            let tokens = self.synthesize_semantic(&bert, &phones, &reference, sampling)?;
            inputs.push(serde_json::json!({
                "text_seq": phones,
                "pred_semantic": tokens.iter().copied().collect::<Vec<_>>(),
                "ge": ge.iter().copied().collect::<Vec<_>>(),
                "ge_shape": ge.shape(),
            }));
        }
        if inputs.is_empty() {
            return Err(GSVError::from("No QNN calibration inputs generated"));
        }
        Ok(inputs)
    }

    /// Load a TTS model with the VITS graph for the intended inference mode.
    /// Use an ordinary graph for [`Self::synthesize_sync`] or a graph with
    /// `stream_start_frame` for [`Self::synthesize_token_chunks_sync`].
    /// A decoder with cached `ge` loads `vits_ref.onnx` from the same directory.
    /// Incremental bundles also load `vits_condition.onnx` for sentence features.
    /// The BERT, Chinese G2P, and English G2P paths are optional.
    /// Japanese synthesis loads `g2p_ja/` beside the SoVITS graph on first use.
    pub fn new<P: AsRef<Path>>(
        sovits_path: P,
        ssl_path: P,
        t2s_encoder_path: P,
        t2s_fs_decoder_path: P,
        t2s_s_decoder_path: P,
        bert_path: Option<P>,
        g2pw_path: Option<P>,
        g2p_en_path: Option<P>,
        sv_path: Option<P>,
    ) -> Result<Self, GSVError> {
        Self::with_reference_loading(
            sovits_path,
            ssl_path,
            t2s_encoder_path,
            t2s_fs_decoder_path,
            t2s_s_decoder_path,
            bert_path,
            g2pw_path,
            g2p_en_path,
            sv_path,
            false,
            None,
            None,
        )
    }

    fn with_reference_loading<P: AsRef<Path>>(
        sovits_path: P,
        ssl_path: P,
        t2s_encoder_path: P,
        t2s_fs_decoder_path: P,
        t2s_s_decoder_path: P,
        bert_path: Option<P>,
        g2pw_path: Option<P>,
        g2p_en_path: Option<P>,
        sv_path: Option<P>,
        lazy_reference: bool,
        decoder_threads: Option<NonZeroUsize>,
        fast_root: Option<&Path>,
    ) -> Result<Self, GSVError> {
        info!("Initializing TTSModel with ONNX sessions");
        info!("use cpu cores: {:?}", BIG_CORES.as_slice());

        // let create_session_with_profiling = |path: P| {
        //     Session::builder()?
        //         .with_execution_providers([CPUExecutionProvider::default()
        //             .with_arena_allocator(true)
        //             .build()])?
        //         .with_optimization_level(GraphOptimizationLevel::Level3)?
        //         .with_intra_threads(8)?
        //         .with_memory_pattern(true)?
        //         .with_prepacking(true)?
        //         .with_config_entry("session.enable_mem_reuse", "1")?
        //         .with_independent_thread_pool()?
        //         .with_intra_op_spinning(true)?
        //         // .with_profiling("t2sd")?
        //         .commit_from_file(path)
        // };

        let output_spec = WavSpec {
            channels: 1,
            sample_rate: if fast_root.is_some() { v5::RATE } else { 32000 },
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };

        let t2s_s_decoder = onnx_builder::create_onnx_cpu_session_with_threads(
            t2s_s_decoder_path,
            Self::decoder_threads(decoder_threads),
        )?;
        let t2s_shared_layout = CacheLayout::from_decoder(&t2s_s_decoder)?;
        let num_layers = t2s_num_layers_from_session(&t2s_s_decoder);
        info!("T2S decoder num_layers: {}", num_layers);

        let (t2s_dec_ik, t2s_dec_iv, t2s_k_cache_out, t2s_v_cache_out) =
            t2s_kv_io_names(num_layers);

        let sovits_path = sovits_path.as_ref();
        let (sovits, v5) = match fast_root {
            Some(root) => (None, Some(Box::new(v5::Fast::load(root)?))),
            None => (Some(Vocoder::load(sovits_path)?), None),
        };
        let vits_reference = if sovits
            .as_ref()
            .is_some_and(Vocoder::uses_reference_features)
        {
            if sv_path.is_none() {
                return Err(GSVError::from("Split SoVITS requires an SV model"));
            }
            Some(sovits_path.with_file_name("vits_ref.onnx"))
        } else {
            None
        };
        let reference_paths = ReferencePaths {
            ssl: ssl_path.as_ref().to_owned(),
            encoder: t2s_encoder_path.as_ref().to_owned(),
            sv: sv_path.map(|path| path.as_ref().to_owned()),
            vits: vits_reference,
        };
        let reference_sessions = if lazy_reference {
            None
        } else {
            Some(reference_paths.open()?)
        };

        Ok(TTSModel {
            text_processor: TextProcessor::new(
                G2PW::new(g2pw_path)?,
                G2pEn::new(g2p_en_path)?,
                BertModel::new(bert_path)?,
            )?
            .with_japanese_dictionary(sovits_path.with_file_name("g2p_ja")),
            sovits,
            v5,
            reference_paths,
            reference_sessions,
            t2s_fs_decoder: create_onnx_cpu_session(t2s_fs_decoder_path)?,
            t2s_s_decoder,
            t2s_shared_layout,
            ref_data: None,
            t2s_dec_ik,
            t2s_dec_iv,
            t2s_k_cache_out,
            t2s_v_cache_out,
            num_layers,
            output_spec,
        })
    }

    /// Load the standard ONNX files from the supplied model directory.
    pub fn from_bundle(root: &Path) -> Result<Self, GSVError> {
        Self::load_bundle(root, false, None, None)
    }

    /// Open synthesis sessions with two decoder threads, or the host's shared pool.
    /// Reference sessions are released after preparing the active voice in memory.
    pub fn from_bundle_lazy_reference(root: &Path) -> Result<Self, GSVError> {
        Self::load_bundle(root, true, None, None)
    }

    // All constructors share the per-token decoder policy. Other sessions
    // retain their own defaults, and shared pools are sized by the host.
    fn decoder_threads(requested: Option<NonZeroUsize>) -> Option<NonZeroUsize> {
        if cfg!(feature = "shared-ort-pool") {
            None
        } else {
            requested.or(NonZeroUsize::new(2))
        }
    }

    /// Override the decoder pool size while loading reference sessions on demand.
    #[cfg(not(feature = "shared-ort-pool"))]
    pub fn from_bundle_lazy_reference_with_decoder_threads(
        root: &Path,
        threads: NonZeroUsize,
    ) -> Result<Self, GSVError> {
        Self::load_bundle(root, true, Some(threads), None)
    }

    /// Load a bundle with an independent thread count for the per-token T2S
    /// decoder. A smaller pool can leave more CPU time for concurrent VITS.
    #[cfg(not(feature = "shared-ort-pool"))]
    pub fn from_bundle_with_decoder_threads(
        root: &Path,
        threads: NonZeroUsize,
    ) -> Result<Self, GSVError> {
        Self::load_bundle(root, false, Some(threads), None)
    }

    /// Share the frontend and GPT files of a V2Pro bundle with V5 Turbo Fast.
    /// The two directories can also point at the same merged bundle. Reference
    /// preprocessing sessions are released once the 48 kHz voice is prepared.
    pub fn from_v5_fast(frontend: &Path, acoustic: &Path) -> Result<Self, GSVError> {
        Self::load_bundle(frontend, true, None, Some(acoustic))
    }

    fn load_bundle(
        root: &Path,
        lazy_reference: bool,
        decoder_threads: Option<NonZeroUsize>,
        fast_root: Option<&Path>,
    ) -> Result<Self, GSVError> {
        let sv = root.join("sv.onnx");
        Self::with_reference_loading(
            root.join("vits.onnx"),
            root.join("ssl.onnx"),
            root.join("t2s_encoder.onnx"),
            root.join("t2s_fs_decoder.onnx"),
            root.join("t2s_s_decoder.onnx"),
            Some(root.join("bert.onnx")),
            Some(root.join("g2pW.onnx")),
            Some(root.join("g2p_en")),
            (fast_root.is_none() && sv.is_file()).then_some(sv),
            lazy_reference,
            decoder_threads,
            fast_root,
        )
    }

    fn run_async_in_context<F, T>(fut: F) -> Result<T, GSVError>
    where
        F: std::future::Future<Output = Result<T, GSVError>>,
    {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => block_in_place(|| handle.block_on(fut)),
            Err(_) => {
                let rt = STANDALONE_TOKIO_RT.get_or_init(|| {
                    tokio::runtime::Runtime::new().expect("failed to create tokio runtime")
                });
                rt.block_on(fut)
            }
        }
    }

    /// run reference with async fn
    ///
    /// `reference_audio_path` shall be input wav(16khz) path
    ///
    /// `ref_text` is input ref text
    ///
    /// `lang_id` controls how the reference transcript is read.
    ///
    pub async fn process_reference<P: AsRef<Path>>(
        &mut self,
        reference_audio_path: P,
        ref_text: &str,
        lang_id: LangId,
    ) -> Result<(), GSVError> {
        info!("Processing reference audio and text: {}", ref_text);
        let ref_text = ensure_punctuation(ref_text);
        let (ref_norm, ref_phone_ids, ref_bert) = self
            .text_processor
            .get_phone_and_bert_whole(&ref_text, lang_id)?;
        let ref_seq = Array2::from_shape_vec((1, ref_phone_ids.len()), ref_phone_ids)?;
        debug!("Reference norm text: {}", ref_norm);
        let (ref_audio_16k, ref_audio_16k_raw, ref_audio_32k) =
            read_and_resample_audio(&reference_audio_path)?;
        let mut transient;
        let sessions = match &mut self.reference_sessions {
            Some(sessions) => sessions,
            None => {
                transient = self.reference_paths.open()?;
                &mut transient
            }
        };
        let ssl_content = Self::process_ssl(&mut sessions.ssl, &ref_audio_16k)?;
        let ssl_shape = ssl_content.shape().to_vec();
        let prompts = {
            let output = sessions.encoder.run(inputs![
                "ssl_content" => TensorRef::from_array_view(&ssl_content)?
            ])?;
            output["prompts"].try_extract_array::<i64>()?.into_owned()
        };

        let sv_emb = match &mut sessions.sv {
            Some(sv_model) => {
                let row = ref_audio_16k_raw.row(0);
                let audio_slice = row
                    .as_slice()
                    .ok_or_else(|| GSVError::from("reference audio row must be contiguous"))?;
                let sv_emb = sv_model.infer(audio_slice)?;
                debug!("SV embedding shape: {:?}", sv_emb.shape());
                Some(sv_emb)
            }
            None => {
                debug!("SV model not provided, skipping SV embedding extraction");
                None
            }
        };

        let vits = if let Some(fast) = &mut self.v5 {
            VitsReference::V5(fast.prepare(&ref_audio_32k, &prompts, &ref_seq)?)
        } else if let Some(reference) = &mut sessions.vits {
            let sv_emb = sv_emb
                .as_ref()
                .ok_or_else(|| GSVError::from("Missing SV embedding for SoVITS reference"))?;
            let outputs = reference.run(inputs![
                "ref_audio" => TensorRef::from_array_view(&ref_audio_32k)?,
                "sv_emb" => TensorRef::from_array_view(sv_emb)?,
            ])?;
            let ge = outputs
                .get("ge")
                .ok_or_else(|| GSVError::from("Missing SoVITS reference output ge"))?
                .try_extract_array::<f32>()?;
            if ge.is_empty() || !ge.iter().all(|value| value.is_finite()) {
                return Err(GSVError::from("Invalid SoVITS reference features"));
            }
            VitsReference::Features(ge.into_owned())
        } else {
            VitsReference::Audio(ref_audio_32k)
        };

        self.ref_data = Some(Arc::new(ReferenceData {
            ref_seq,
            ref_bert,
            sv_emb,
            vits,
            ssl_shape,
            prompts,
        }));

        Ok(())
    }

    fn process_ssl(
        session: &mut Session,
        ref_audio_16k: &Array2<f32>,
    ) -> Result<ArrayBase<OwnedRepr<f32>, IxDyn>, GSVError> {
        let time = SystemTime::now();
        let ssl_output =
            session.run(inputs!["ref_audio_16k" => TensorRef::from_array_view(ref_audio_16k)?])?;
        debug!("SSL processing time: {:?}", time.elapsed()?);
        Ok(ssl_output["ssl_content"]
            .try_extract_array::<f32>()?
            .into_owned())
    }

    /// run reference
    ///
    /// `reference_audio_path` shall be input wav(16khz) path
    ///
    /// `ref_text` is input ref text
    ///
    /// `lang_id` controls how the reference transcript is read.
    ///
    pub fn process_reference_sync<P: AsRef<Path>>(
        &mut self,
        reference_audio_path: P,
        ref_text: &str,
        lang_id: LangId,
    ) -> Result<(), GSVError> {
        Self::run_async_in_context(self.process_reference(reference_audio_path, ref_text, lang_id))
    }

    /// Returns the cached SV embedding after [`Self::process_reference`].
    pub fn sv_embedding(&self) -> Option<ArrayD<f32>> {
        self.ref_data.as_ref().and_then(|data| data.sv_emb.clone())
    }

    /// Cached reference tensors after [`Self::process_reference`].
    pub fn reference_data(&self) -> Option<Arc<ReferenceData>> {
        self.ref_data.clone()
    }

    /// Serialize the currently prepared reference without lowering feature precision.
    pub fn encode_reference(&self) -> Result<Vec<u8>, GSVError> {
        let reference = self
            .ref_data
            .as_deref()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?;
        Ok(serde_json::to_vec(reference).map_err(anyhow::Error::from)?)
    }

    /// Install a reference prepared for the same models and pronunciation inputs.
    pub fn restore_reference(&mut self, bytes: &[u8]) -> Result<(), GSVError> {
        let reference: ReferenceData =
            serde_json::from_slice(bytes).map_err(anyhow::Error::from)?;
        let split = self.reference_paths.vits.is_some();
        let valid = match &reference.vits {
            VitsReference::V5(prompt) => self.v5.is_some() && prompt.valid(),
            VitsReference::Features(ge) => {
                split && !ge.is_empty() && ge.iter().all(|v| v.is_finite())
            }
            VitsReference::Audio(audio) => {
                !split
                    && self.v5.is_none()
                    && audio.nrows() == 1
                    && !audio.is_empty()
                    && audio.iter().all(|v| v.is_finite())
            }
        };
        if !valid
            || reference.ref_seq.nrows() != 1
            || reference.ref_seq.is_empty()
            || reference.ref_bert.nrows() != reference.ref_seq.ncols()
            || reference.ref_bert.is_empty()
            || !reference.ref_bert.iter().all(|v| v.is_finite())
            || reference.prompts.is_empty()
            || reference.sv_emb.is_some() != self.reference_paths.sv.is_some()
            || reference
                .sv_emb
                .as_ref()
                .is_some_and(|sv| sv.is_empty() || !sv.iter().all(|v| v.is_finite()))
        {
            return Err(GSVError::from("Invalid cached reference tensors"));
        }
        self.ref_data = Some(Arc::new(reference));
        Ok(())
    }

    /// Phoneme ids and BERT features for synthesis text.
    pub fn phones_and_bert_for_text(
        &mut self,
        text: &str,
        lang_id: LangId,
    ) -> Result<Vec<(String, Vec<i64>, Array2<f32>)>, GSVError> {
        let text = ensure_punctuation(text);
        Ok(self.text_processor.get_phone_and_bert(&text, lang_id)?)
    }

    /// Debug snapshot of T2S inputs and first-stage logits (for parity checks).
    pub fn debug_t2s_snapshot(
        &mut self,
        text: &str,
        lang_id: LangId,
    ) -> Result<serde_json::Value, GSVError> {
        let phones = self.phones_and_bert_for_text(text, lang_id)?;
        let ref_data = self
            .ref_data
            .as_ref()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?
            .clone();
        let text_seq: Vec<i64> = phones.iter().fold(Vec::new(), |mut seq, p| {
            seq.extend(p.1.clone());
            seq
        });
        let text_bert_parts: Vec<_> = phones.iter().map(|p| p.2.view()).collect();
        let text_bert = concatenate(Axis(0), &text_bert_parts)?;
        let text_seq_arr = Array2::from_shape_vec((1, text_seq.len()), text_seq)?;
        let x = concatenate(Axis(1), &[ref_data.ref_seq.view(), text_seq_arr.view()])?;
        let bert = concatenate(Axis(1), &[ref_data.ref_bert.t(), text_bert.t()])?;
        let bert = bert.insert_axis(Axis(0)).to_owned();

        let prompts = &ref_data.prompts;

        let fs_decoder_output = self.t2s_fs_decoder.run(inputs![
            "x" => TensorRef::from_array_view(&x.as_standard_layout())?,
            "prompts" => TensorRef::from_array_view(prompts.view())?,
            "bert" => TensorRef::from_array_view(&bert.as_standard_layout())?,
        ])?;
        let logits = fs_decoder_output["logits"]
            .try_extract_array::<f32>()?
            .into_owned();
        let logits_vec = logits.as_slice().unwrap();
        let masked = &logits_vec[..logits_vec.len().saturating_sub(1)];
        let argmax = logits_sampler::argmax(masked);

        Ok(serde_json::json!({
            "ref_seq_len": ref_data.ref_seq.shape()[1],
            "ref_seq_head": ref_data.ref_seq.slice(s![0, ..8.min(ref_data.ref_seq.shape()[1])]).iter().copied().collect::<Vec<_>>(),
            "x_len": x.shape()[1],
            "x_head": x.slice(s![0, ..8.min(x.shape()[1])]).iter().copied().collect::<Vec<_>>(),
            "bert_shape": bert.shape().to_vec(),
            "bert_mean": bert.mean().unwrap_or(0.0),
            "prompts_len": prompts.shape()[1],
            "prompts_head": prompts.slice(s![0, ..5]).iter().copied().collect::<Vec<_>>(),
            "ssl_shape": ref_data.ssl_shape,
            "fs_argmax_masked": argmax,
        }))
    }

    /// Run either the legacy growing decoder or the head-major shared-cache export.
    fn run_t2s_s_decoder_loop<G>(
        &mut self,
        sampler: &mut Sampler,
        sampling_param: SamplingParams,
        mut y_vec: Vec<i64>,
        mut caches: Vec<LayerCache>,
        prefix_len: usize,
        enter_compute: impl Fn() -> Option<G>,
        mut progress: impl FnMut(&[i64], bool) -> bool,
    ) -> Result<Option<ArrayBase<OwnedRepr<i64>, IxDyn>>, GSVError> {
        y_vec.reserve(MAX_DECODER_STEPS);

        let y_len_arr = Array1::from_elem(1, prefix_len as i64);
        let mut idx_arr = Array1::from_elem(1, 0i64);
        let mut logits_scratch = Vec::with_capacity(VOCAB_SIZE + 2);
        let mut prefill_length = 0;
        let mut shared = if let Some(layout) = self.t2s_shared_layout {
            let key = &caches
                .first()
                .ok_or_else(|| GSVError::from("missing T2S prefill caches"))?
                .0;
            prefill_length = layout.prefill_length(key)?;
            let cache = SharedKvCache::new(
                &self.t2s_s_decoder,
                layout,
                &caches,
                prefill_length,
                prefill_length + CACHE_RESERVE,
                VOCAB_SIZE,
            )?;
            caches.clear();
            Some(cache)
        } else {
            None
        };

        loop {
            let Some(compute) = enter_compute() else {
                return Ok(None);
            };
            // The cache position refers to the input token. EOS masking and
            // the step limit refer to the prediction produced from that token.
            let generated = y_vec.len() - prefix_len;
            let idx = generated - 1;
            let old_capacity = shared.as_ref().map(|cache| cache.capacity);
            let filled = prefill_length + idx + 1;
            let mut output = if let Some(cache) = &mut shared {
                cache.run(
                    &mut self.t2s_s_decoder,
                    *y_vec.last().unwrap(),
                    (prefix_len + idx) as i64,
                    filled - 1,
                )?
            } else {
                idx_arr[0] = idx as i64;
                let iy =
                    TensorRef::from_array_view(ArrayView2::from_shape((1, y_vec.len()), &y_vec)?)?;
                let mut run_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                    Vec::with_capacity(3 + 2 * caches.len());
                run_inputs.extend([
                    (Cow::Borrowed("iy"), iy.into()),
                    (
                        Cow::Borrowed("y_len"),
                        TensorRef::from_array_view(y_len_arr.view())?.into(),
                    ),
                    (
                        Cow::Borrowed("idx"),
                        TensorRef::from_array_view(idx_arr.view())?.into(),
                    ),
                ]);
                for (i, (key, value)) in caches.iter().enumerate() {
                    run_inputs.push((Cow::Borrowed(self.t2s_dec_ik[i].as_str()), key.into()));
                    run_inputs.push((Cow::Borrowed(self.t2s_dec_iv[i].as_str()), value.into()));
                }
                self.t2s_s_decoder.run(run_inputs)?
            };

            {
                let logits = output["logits"].try_extract_array::<f32>()?;
                let src = logits.as_slice().unwrap();
                logits_scratch.clear();
                if generated < MIN_SEMANTIC_TOKENS {
                    let keep = src.len().saturating_sub(1);
                    logits_scratch.extend_from_slice(&src[..keep]);
                } else {
                    logits_scratch.extend_from_slice(src);
                }
            }

            let sampled = sampler.sample(&mut logits_scratch, &y_vec, &sampling_param);
            let mode = logits_sampler::argmax(&logits_scratch);
            drop(compute);

            let finished = !accept_semantic_token(&mut y_vec, prefix_len, sampled, mode);
            let tokens = &y_vec[prefix_len..];
            if !progress(tokens, finished) {
                return Ok(None);
            }
            if finished {
                debug!(
                    "t2s final len: {}, prefix_len: {}",
                    tokens.len(),
                    prefix_len
                );
                let y = ArrayD::from_shape_vec(IxDyn(&[1, 1, tokens.len()]), tokens.to_vec())?;
                return Ok(Some(y));
            }
            if old_capacity.is_none() {
                for (i, cache) in caches.iter_mut().enumerate() {
                    *cache = take_kv_pair(
                        &mut output,
                        &self.t2s_k_cache_out[i],
                        &self.t2s_v_cache_out[i],
                    )?;
                }
            } else if old_capacity == Some(filled) {
                let next = (0..self.num_layers)
                    .map(|i| {
                        take_kv_pair(
                            &mut output,
                            &self.t2s_k_cache_out[i],
                            &self.t2s_v_cache_out[i],
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop(output);
                let capacity =
                    prefill_length + (2 * (filled - prefill_length)).min(MAX_DECODER_STEPS);
                shared = Some(SharedKvCache::new(
                    &self.t2s_s_decoder,
                    self.t2s_shared_layout.unwrap(),
                    &next,
                    filled,
                    capacity,
                    VOCAB_SIZE,
                )?);
            }
        }
    }

    fn synthesize_semantic(
        &mut self,
        text_bert: &Array2<f32>,
        text_seq_vec: &[i64],
        ref_data: &ReferenceData,
        sampling_param: SamplingParams,
    ) -> Result<ArrayD<i64>, GSVError> {
        Ok(self
            .synthesize_semantic_with_progress(
                text_bert,
                text_seq_vec,
                ref_data,
                sampling_param,
                || Some(()),
                |_, _| true,
            )?
            .expect("semantic synthesis continues through EOS"))
    }

    fn synthesize_semantic_with_progress<G>(
        &mut self,
        text_bert: &Array2<f32>,
        text_seq_vec: &[i64],
        ref_data: &ReferenceData,
        sampling_param: SamplingParams,
        enter_compute: impl Fn() -> Option<G>,
        progress: impl FnMut(&[i64], bool) -> bool,
    ) -> Result<Option<ArrayD<i64>>, GSVError> {
        let text_seq: ArrayView2<'_, i64> =
            ArrayView2::from_shape((1, text_seq_vec.len()), text_seq_vec)
                .map_err(|_| GSVError::from("invalid text sequence layout"))?;
        let mut sampler = match sampling_param.seed {
            Some(seed) => Sampler::with_seed(seed),
            None => Sampler::new(VOCAB_SIZE),
        };

        let prompts = &ref_data.prompts;

        let mut y_vec: Vec<i64> = prompts.iter().copied().collect();
        let prefix_len = y_vec.len();

        let x = concatenate(Axis(1), &[ref_data.ref_seq.view(), text_seq])?.into_owned();
        let bert = concatenate(Axis(1), &[ref_data.ref_bert.t(), text_bert.t()])?;

        let bert = bert.insert_axis(Axis(0)).to_owned();

        let caches = {
            let Some(_compute) = enter_compute() else {
                return Ok(None);
            };
            let time = SystemTime::now();
            let mut fs_decoder_output = self.t2s_fs_decoder.run(inputs![
                "x" => TensorRef::from_array_view(&x.as_standard_layout())?,
                "prompts" => TensorRef::from_array_view(prompts)?,
                "bert" => TensorRef::from_array_view(&bert.as_standard_layout())?,
            ])?;
            debug!("T2S FS Decoder time: {:?}", time.elapsed()?);

            let logits = fs_decoder_output["logits"]
                .try_extract_array::<f32>()?
                .into_owned();

            let (logits, _) = logits.into_raw_vec_and_offset();
            let mut logits_scratch = Vec::with_capacity(logits.len());
            // First fs_decoder sample matches s_decoder idx=0 (mask EOS logit).
            let keep = logits.len().saturating_sub(1);
            logits_scratch.extend_from_slice(&logits[..keep]);
            let sampling_rst = sampler.sample(&mut logits_scratch, &y_vec, &sampling_param);
            y_vec.push(sampling_rst);
            (0..self.num_layers)
                .map(|i| {
                    take_kv_pair(
                        &mut fs_decoder_output,
                        &self.t2s_k_cache_out[i],
                        &self.t2s_v_cache_out[i],
                    )
                })
                .collect::<Result<Vec<_>, _>>()?
        };

        let time = SystemTime::now();
        let pred_semantic = self.run_t2s_s_decoder_loop(
            &mut sampler,
            sampling_param,
            y_vec,
            caches,
            prefix_len,
            enter_compute,
            progress,
        )?;
        debug!("T2S S Decoder all time: {:?}", time.elapsed()?);

        Ok(pred_semantic)
    }

    /// Synthesize the complete waveform using an ordinary CPU VITS graph.
    /// Returns the output format and all PCM samples after postprocessing.
    pub fn synthesize_sync(
        &mut self,
        text: &str,
        sampling_param: SamplingParams,
        lang_id: LangId,
        postprocess_params: PostprocessParams,
    ) -> Result<(WavSpec, Vec<f32>), GSVError> {
        if self.v5.is_some() {
            let mut audio = Vec::new();
            self.synthesize_v5_chunks_sync(
                text,
                sampling_param,
                lang_id,
                postprocess_params,
                || false,
                |_, pcm| {
                    audio.extend(pcm);
                    true
                },
            )?;
            return Ok((self.output_spec, audio));
        }
        if self.has_streaming_vits() {
            return Err(GSVError::from(
                "Non-streaming synthesis requires an ordinary VITS graph",
            ));
        }
        let reference = self
            .ref_data
            .as_ref()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?
            .clone();
        let chunks = self.text_processor.prepare_speech_chunks(text, lang_id)?;
        let spec = self.output_spec;
        let mut fragments = Vec::with_capacity(chunks.len());
        for (chunk, pause) in chunks {
            let semantic = self.synthesize_semantic(
                &chunk.bert,
                &chunk.phone_ids,
                &reference,
                sampling_param,
            )?;
            let mut samples = self
                .sovits
                .as_mut()
                .expect("vocoder is available outside the pipeline")
                .render_from_frame(&chunk.phone_ids, &semantic, &reference, 0)?;
            postprocess::finish_fragment(
                &mut samples,
                pause.samples(spec.sample_rate, postprocess_params.fragment_interval),
            );
            fragments.push(samples);
        }
        Ok((spec, postprocess::concat_fragments(fragments)))
    }
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    #[test]
    fn decoder_uses_host_pool_or_two_threads_by_default() {
        let threads = TTSModel::decoder_threads(None);
        #[cfg(feature = "shared-ort-pool")]
        assert_eq!(threads, None);
        #[cfg(not(feature = "shared-ort-pool"))]
        {
            assert_eq!(threads, NonZeroUsize::new(2));
            let custom = NonZeroUsize::new(3);
            assert_eq!(TTSModel::decoder_threads(custom), custom);
        }
    }

    #[test]
    fn serialized_reference_preserves_float_bits() {
        let values = vec![
            -0.0_f32,
            f32::from_bits(1),
            0.12345679,
            -23.725014,
            f32::MAX,
        ];
        let reference = ReferenceData {
            ref_seq: Array2::from_elem((1, 1), 2),
            ref_bert: Array2::from_shape_vec((1, values.len()), values.clone()).unwrap(),
            vits: VitsReference::Features(
                ArrayD::from_shape_vec(ndarray::IxDyn(&[1, values.len(), 1]), values.clone())
                    .unwrap(),
            ),
            ssl_shape: vec![1, 768, 20],
            prompts: ArrayD::from_elem(ndarray::IxDyn(&[1, 1, 2]), 10),
            sv_emb: Some(
                ArrayD::from_shape_vec(ndarray::IxDyn(&[1, values.len()]), values.clone()).unwrap(),
            ),
        };
        let payload = serde_json::to_vec(&reference).unwrap();
        let restored: ReferenceData = serde_json::from_slice(&payload).unwrap();
        let VitsReference::Features(ge) = &restored.vits else {
            panic!("expected ge")
        };
        for actual in [
            restored.ref_bert.as_slice().unwrap(),
            ge.as_slice().unwrap(),
            restored.sv_emb.as_ref().unwrap().as_slice().unwrap(),
        ] {
            assert!(
                actual
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(values.iter().map(|v| v.to_bits()))
            );
        }
        assert_eq!(restored.ref_seq, reference.ref_seq);
        assert_eq!(restored.prompts, reference.prompts);
    }

    #[test]
    #[ignore = "requires a local v2Pro bundle with split reference VITS and two reference WAVs"]
    fn switching_reference_refreshes_text_and_audio_conditions() {
        let bundle = std::env::var_os("GSV_TEST_BUNDLE").unwrap();
        let first_wav = std::env::var_os("GSV_TEST_REF_WAV").unwrap();
        let second_wav = std::env::var_os("GSV_TEST_ALT_REF_WAV").unwrap();
        let text = std::env::var("GSV_TEST_REF_TEXT").unwrap();
        let mut model = TTSModel::from_bundle(Path::new(&bundle)).unwrap();

        let load = |model: &mut TTSModel, wav: &std::ffi::OsStr, transcript: &str| {
            model
                .process_reference_sync(Path::new(wav), transcript, LangId::Auto)
                .unwrap();
            model.reference_data().unwrap()
        };
        fn ge(reference: &ReferenceData) -> &ArrayD<f32> {
            let VitsReference::Features(features) = &reference.vits else {
                panic!("expected cached VITS reference features");
            };
            features
        }

        let first = load(&mut model, &first_wav, &text);
        let different_text = load(&mut model, &first_wav, "这是用来核对转录的另一段文字。");
        assert!(first.ref_seq != different_text.ref_seq);
        assert!(first.ref_bert != different_text.ref_bert);
        assert!(first.prompts == different_text.prompts);
        assert!(ge(&first) == ge(&different_text));

        let different_audio = load(&mut model, &second_wav, &text);
        assert!(first.ref_seq == different_audio.ref_seq);
        assert!(first.prompts != different_audio.prompts);
        assert!(first.sv_emb != different_audio.sv_emb);
        assert!(ge(&first) != ge(&different_audio));

        let restored = load(&mut model, &first_wav, &text);
        assert!(first.ref_seq == restored.ref_seq);
        assert!(first.ref_bert == restored.ref_bert);
        assert!(first.prompts == restored.prompts);
        assert!(first.sv_emb == restored.sv_emb);
        assert!(ge(&first) == ge(&restored));

        assert!(
            model
                .process_reference_sync(Path::new(&bundle), &text, LangId::Auto)
                .is_err()
        );
        assert!(Arc::ptr_eq(&restored, &model.reference_data().unwrap()));
    }
}

#[cfg(test)]
mod semantic_tests {
    use super::*;

    #[test]
    #[ignore = "requires GSV_TEST_BUNDLE with V2Pro Mobile"]
    fn stream_and_full_decode_start_with_the_prefill_prediction() -> Result<(), GSVError> {
        let bundle = std::env::var_os("GSV_TEST_BUNDLE").unwrap();
        let mut model = TTSModel::from_bundle_lazy_reference(Path::new(&bundle))?;
        model.process_reference_sync(
            Path::new("doc/audio/reference.wav"),
            include_str!("../doc/audio/reference.txt").trim(),
            LangId::Auto,
        )?;
        let reference = model.reference_data().unwrap();
        let greedy = SamplingParamsBuilder::new().temperature(0.0).build();
        for text in ["等一下。", "明天早上还有一场比赛。"] {
            let snapshot = model.debug_t2s_snapshot(text, LangId::Auto)?;
            let first = snapshot["fs_argmax_masked"].as_i64().unwrap();
            let inputs = model.phones_and_bert_for_text(text, LangId::Auto)?;
            assert_eq!(inputs.len(), 1);
            let (_, phones, bert) = &inputs[0];
            let full = model.synthesize_semantic(bert, phones, &reference, greedy)?;
            let expected = full.as_slice().unwrap();
            assert_eq!(expected[0], first);
            assert!(expected.len() >= MIN_SEMANTIC_TOKENS);
            assert!(!expected.contains(&T2S_DECODER_EOS));
            let mut finished = false;
            let streamed = model.synthesize_semantic_with_progress(
                bert,
                phones,
                &reference,
                greedy,
                || Some(()),
                |prefix, done| {
                    assert!(!finished);
                    assert!(expected.starts_with(prefix));
                    if done {
                        assert_eq!(prefix, expected);
                        finished = true;
                    }
                    true
                },
            )?;
            assert!(finished);
            assert_eq!(streamed.unwrap(), full);
        }
        Ok(())
    }

    #[test]
    fn sampled_and_argmax_eos_preserve_the_same_complete_prefix() {
        for (sample, mode) in [
            (T2S_DECODER_EOS, 8),
            (7, T2S_DECODER_EOS),
            (T2S_DECODER_EOS, T2S_DECODER_EOS),
        ] {
            let mut sequence = vec![900, 901, 11]; // reference plus prefill
            let prefix = 2;
            for id in 12..22 {
                assert!(accept_semantic_token(&mut sequence, prefix, id, id));
            }
            assert_eq!(sequence.len() - prefix, MIN_SEMANTIC_TOKENS);
            assert!(!accept_semantic_token(&mut sequence, prefix, sample, mode));
            assert_eq!(&sequence[prefix..], &(11..22).collect::<Vec<_>>());
        }
    }

    #[test]
    fn step_limit_counts_prefill_and_discards_the_stopping_prediction() {
        let mut sequence = vec![900, 11];
        let prefix = 1;
        for _ in 1..MAX_DECODER_STEPS - 1 {
            assert!(accept_semantic_token(&mut sequence, prefix, 12, 12));
        }
        assert!(!accept_semantic_token(&mut sequence, prefix, 13, 13));
        assert_eq!(sequence.len() - prefix, 1499);
        assert_eq!(sequence[prefix], 11);
        assert_eq!(sequence.last(), Some(&12));
    }
}

fn ensure_punctuation(text: &str) -> String {
    if !text.ends_with(['。', '！', '？', '；', '.', '!', '?', ';']) {
        text.to_string() + "。"
    } else {
        text.to_string()
    }
}

fn resample_audio(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>, GSVError> {
    if in_rate == out_rate {
        return Ok(input.to_vec());
    }
    let mut resampler = SincFixedIn::new(
        out_rate as f64 / in_rate as f64,
        1.0,
        SincInterpolationParameters {
            sinc_len: 64,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 16,
            window: WindowFunction::BlackmanHarris2,
        },
        input.len(),
        1,
    )
    .map_err(|e| GSVError::from(format!("Resampler creation failed: {}", e)))?;
    let output = resampler
        .process(&[input], None)
        .map_err(|e| GSVError::from(format!("Resampling failed: {}", e)))?;
    output
        .into_iter()
        .next()
        .ok_or_else(|| GSVError::from("resampler returned no channel"))
}

fn read_and_resample_audio<P: AsRef<Path>>(
    path: P,
) -> Result<(Array2<f32>, Array2<f32>, Array2<f32>), GSVError> {
    let file = File::open(&path)
        .map_err(|e| GSVError::from(format!("Failed to open reference audio: {}", e)))?;
    let wav_reader = WavReader::new(file)?;
    let spec = wav_reader.spec();
    debug!("Reference audio spec: {:?}", spec);

    // Validate input audio format
    if spec.channels != 1 || spec.sample_format != hound::SampleFormat::Int {
        return Err(GSVError::from("Reference audio must be mono 16-bit PCM"));
    }

    let mut audio_samples: Vec<f32> = wav_reader
        .into_samples::<i16>()
        .collect::<Result<Vec<i16>, _>>()?
        .into_iter()
        .map(|s| s as f32 / i16::MAX as f32)
        .collect();

    if let Some(&max_abs) = audio_samples.iter().max_by(|a, b| {
        a.abs()
            .partial_cmp(&b.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        if max_abs > 1.0 {
            let scale = max_abs.min(2.0);
            for sample in &mut audio_samples {
                *sample /= scale;
            }
        }
    }

    // Ensure audio is not too short (0.5s) or too long (10s at 16kHz, matching Python TTS.py)
    if audio_samples.len() < spec.sample_rate as usize / 2 {
        return Err(GSVError::from(
            "Reference audio too short, must be at least 0.5 seconds",
        ));
    }
    let max_samples_16k = 16000 * 10;
    let samples_16k_len = audio_samples.len() * 16000 / spec.sample_rate as usize;
    if samples_16k_len > max_samples_16k {
        log::warn!(
            "Reference audio exceeds 10s at 16kHz ({} samples); trimming may improve quality",
            samples_16k_len
        );
    }

    // Resample to 16kHz and 32kHz (single PCM buffer, no full clone between passes).
    let ref_audio_16k_raw = resample_audio(&audio_samples, spec.sample_rate, 16000)?;
    let ref_audio_32k = resample_audio(&audio_samples, spec.sample_rate, 32000)?;

    // Append trailing silence for SSL (matches Python TTS._set_prompt_semantic:
    // `np.zeros(int(configs.sampling_rate * 0.3))` appended to 16 kHz HuBERT input).
    let silence_16k = vec![0.0; (32000_f32 * 0.3) as usize];
    let mut ref_audio_16k_ssl = ref_audio_16k_raw.clone();
    ref_audio_16k_ssl.extend(silence_16k);

    Ok((
        Array2::from_shape_vec((1, ref_audio_16k_ssl.len()), ref_audio_16k_ssl)?,
        Array2::from_shape_vec((1, ref_audio_16k_raw.len()), ref_audio_16k_raw)?,
        Array2::from_shape_vec((1, ref_audio_32k.len()), ref_audio_32k)?,
    ))
}
