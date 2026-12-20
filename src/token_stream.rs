use crate::vocoder::{GENERATOR_HALO_FRAMES, SentenceCondition, empty_flow_history};
use crate::{
    GSVError, LangId, PostprocessParams, SamplingParams, TTSModel, VITS_FRAMES_PER_TOKEN,
    VITS_UPSAMPLE_RATE, vits_output_samples,
};
use hound::WavSpec;
use ndarray::{ArrayD, IxDyn};
use std::sync::{Arc, Mutex, mpsc::sync_channel};
use std::time::{Duration, Instant};

const LOOKAHEAD_TOKENS: usize = 6;
const OVERLAP_TOKENS: usize = 2;
const MIN_BLOCK_TOKENS: usize = 8;
const MIN_STREAM_PHONES: usize = 24;
const MIN_OPENING_PHONES: usize = 12;
const MAX_BLOCK_TOKENS: usize = 128;

enum RenderJob {
    Prepare(Arc<[i64]>),
    Audio(Render),
}

struct Render {
    opening_ready: Option<std::sync::mpsc::SyncSender<()>>,
    phones: Arc<[i64]>,
    tokens: Vec<i64>,
    start_token: usize,
    new_tokens: usize,
    final_chunk: bool,
    pause_samples: usize,
}

#[derive(Default)]
struct PlaybackProgress {
    playback_end: Option<Instant>,
    last_output: Option<Instant>,
    seconds_per_token: Option<f64>,
    completed_tokens: usize,
}

impl PlaybackProgress {
    fn next_block(&self, now: Instant, minimum: usize, previous: usize, submitted: usize) -> usize {
        let maximum = (previous * 3).div_ceil(2).min(MAX_BLOCK_TOKENS);
        // While the first render is in flight, let the decoder fill a larger
        // second block. Recheck on every token as soon as playback starts.
        if self.playback_end.is_none() && submitted == previous {
            return maximum;
        }
        let (Some(end), Some(cost)) = (self.playback_end, self.seconds_per_token) else {
            return minimum;
        };
        // Estimate immediate playback from the PCM handed to the sink.
        let slack = end.saturating_duration_since(now).as_secs_f64();
        let budget = ((slack - 0.1).max(0.0) / (1.25 * cost)) as usize;
        let pending = submitted.saturating_sub(self.completed_tokens);
        budget.saturating_sub(pending).clamp(minimum, maximum)
    }

    fn observe(
        &mut self,
        render_started: Instant,
        now: Instant,
        samples: usize,
        sample_rate: u32,
        new_tokens: usize,
        final_chunk: bool,
    ) {
        let duration = Duration::from_secs_f64(samples as f64 / f64::from(sample_rate));
        let end = self.playback_end.map_or(now, |end| end.max(now));
        self.playback_end = Some(end + duration);
        // A final chunk can be a short tail or a whole short sentence.
        if !final_chunk {
            // Text features and prefill only delay the first callback. Base
            // the initial estimate on VITS, then use callback intervals.
            let cost = (now - self.last_output.unwrap_or(render_started)).as_secs_f64()
                / new_tokens as f64;
            self.seconds_per_token = Some(cost.max(self.seconds_per_token.unwrap_or(0.0) * 0.8));
        }
        self.last_output = Some(now);
        self.completed_tokens += new_tokens;
    }
}

#[derive(Default)]
struct PrefixAudio {
    condition: SentenceCondition,
    emitted: usize,
    overlap: Vec<f32>,
}

impl PrefixAudio {
    fn append(
        &mut self,
        audio: &[f32],
        start_frame: usize,
        lookahead_tokens: usize,
    ) -> Result<Vec<f32>, GSVError> {
        let offset = start_frame * VITS_UPSAMPLE_RATE;
        let end = audio
            .len()
            .saturating_sub(vits_output_samples(lookahead_tokens));
        let mut chunk = audio
            .get(self.emitted.saturating_sub(offset)..end)
            .ok_or_else(|| GSVError::from("VITS prefix ended before the emitted PCM"))?
            .to_vec();
        let overlap = self.overlap.len().min(chunk.len());
        for (index, (sample, previous)) in chunk
            .iter_mut()
            .zip(&self.overlap)
            .take(overlap)
            .enumerate()
        {
            let phase =
                std::f32::consts::PI * index as f32 / overlap.saturating_sub(1).max(1) as f32;
            let weight = 0.5 - 0.5 * phase.cos();
            *sample = previous * (1.0 - weight) + *sample * weight;
        }
        self.emitted = offset + end;
        self.overlap.clear();
        let overlap_end = (end + vits_output_samples(OVERLAP_TOKENS)).min(audio.len());
        self.overlap.extend_from_slice(&audio[end..overlap_end]);
        Ok(chunk)
    }
}

/// Options for adaptive semantic-token streaming.
#[derive(Clone, Copy)]
pub struct TokenStreamOptions {
    /// Number of semantic tokens in the first block and the minimum subsequent block.
    /// Eight tokens also enables previews for openings with 12–23 phones.
    pub block_tokens: usize,
    /// Bound the VITS encoder history on each chunk. The lookahead is separate.
    pub vits_left_context_tokens: Option<usize>,
}

impl TokenStreamOptions {
    fn stream_sentence(self, phones: usize, opening: bool) -> bool {
        // A short first reply benefits from an early preview. Later short
        // sentences can render in one pass behind the buffered audio.
        phones >= MIN_STREAM_PHONES
            || (opening && self.block_tokens == MIN_BLOCK_TOKENS && phones >= MIN_OPENING_PHONES)
    }
}

impl TTSModel {
    /// Whether the loaded VITS graph exposes the streaming tail input.
    pub fn has_streaming_vits(&self) -> bool {
        self.sovits
            .as_ref()
            .is_some_and(|vocoder| vocoder.supports_stream_tail())
    }

    /// Synthesize with adaptive token blocks using a streaming CPU VITS graph.
    /// Returns an error if the loaded VITS graph lacks `stream_start_frame`.
    pub fn synthesize_token_chunks_sync(
        &mut self,
        text: &str,
        sampling: SamplingParams,
        lang: LangId,
        postprocess: PostprocessParams,
        options: TokenStreamOptions,
        cancelled: impl Fn() -> bool + Sync,
        emit: impl FnMut(WavSpec, Vec<f32>) -> bool + Send,
    ) -> Result<(), GSVError> {
        self.synthesize_token_chunks_with_checkpoints(
            text,
            sampling,
            lang,
            postprocess,
            options,
            &cancelled,
            || (!cancelled()).then_some(()),
            emit,
        )
    }

    /// Keep decoder and vocoder state while the caller pauses native compute.
    /// The returned guard is held only during a compute stage. Returning
    /// `None` ends synthesis, as does the cancellation predicate.
    pub fn synthesize_token_chunks_with_checkpoints<G>(
        &mut self,
        text: &str,
        sampling: SamplingParams,
        lang: LangId,
        postprocess: PostprocessParams,
        options: TokenStreamOptions,
        cancelled: impl Fn() -> bool + Sync,
        enter_compute: impl Fn() -> Option<G> + Sync,
        mut emit: impl FnMut(WavSpec, Vec<f32>) -> bool + Send,
    ) -> Result<(), GSVError> {
        use crate::preprocessor::seg::pre_seg_text;

        if !self.has_streaming_vits() {
            return Err(GSVError::from(
                "Token streaming requires a streaming VITS graph (vits.onnx with stream_start_frame)",
            ));
        }
        if !(MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&options.block_tokens) {
            return Err(GSVError::from(
                "token stream block must be between 8 and 128 tokens",
            ));
        }
        let reference = self
            .ref_data
            .as_ref()
            .ok_or_else(|| GSVError::from("Reference data not initialized"))?
            .clone();
        let sentences = pre_seg_text(text, &self.text_processor.jieba);
        if lang.uses_japanese(text) {
            let Some(_compute) = enter_compute() else {
                return Ok(());
            };
            self.text_processor.preload_japanese(text, lang)?;
        }
        let spec = self.output_spec;
        let mut vocoder = self
            .sovits
            .take()
            .expect("vocoder is available outside the pipeline");
        let playback = Mutex::new(PlaybackProgress::default());
        let playback = &playback;
        let result = std::thread::scope(|scope| {
            let (sender, receiver) = sync_channel::<RenderJob>(1);
            let reference = &reference;
            let cancelled = &cancelled;
            let enter_compute = &enter_compute;
            let prepare_condition = vocoder.has_sentence_condition();
            let renderer = &mut vocoder;
            let worker = scope.spawn(move || {
                let mut output = PrefixAudio::default();
                let mut history = renderer.supports_latent_history().then(empty_flow_history);
                for job in receiver {
                    if cancelled() {
                        break;
                    }
                    let Some(compute) = enter_compute() else {
                        break;
                    };
                    let Render {
                        opening_ready,
                        phones,
                        tokens,
                        start_token,
                        new_tokens,
                        final_chunk,
                        pause_samples,
                    } = match job {
                        RenderJob::Prepare(phones) => {
                            output.condition = renderer.prepare_sentence(&phones, reference)?;
                            continue;
                        }
                        RenderJob::Audio(render) => render,
                    };
                    let render_started = Instant::now();
                    let length = tokens.len();
                    let semantic = ArrayD::from_shape_vec(IxDyn(&[1, 1, length]), tokens)?;
                    let window_start = start_token * VITS_FRAMES_PER_TOKEN;
                    let emitted_frames = output.emitted / VITS_UPSAMPLE_RATE;
                    let lookahead = if final_chunk { 0 } else { LOOKAHEAD_TOKENS };
                    let retained = if renderer.windowed {
                        lookahead.min(OVERLAP_TOKENS)
                    } else {
                        lookahead
                    };
                    let (audio, audio_start) = if let Some(history) = &mut history {
                        let encoded_left =
                            emitted_frames.checked_sub(window_start).ok_or_else(|| {
                                GSVError::from("VITS window starts after emitted PCM")
                            })?;
                        let committed = (length.saturating_sub(lookahead) * VITS_FRAMES_PER_TOKEN)
                            .checked_sub(encoded_left)
                            .ok_or_else(|| GSVError::from("VITS window has no committed frames"))?;
                        let audio_start = emitted_frames
                            .saturating_sub(history.shape()[2].min(GENERATOR_HALO_FRAMES));
                        let audio = renderer.render_with_history(
                            &phones,
                            &semantic,
                            reference,
                            encoded_left,
                            committed,
                            history,
                        )?;
                        (audio, audio_start)
                    } else {
                        let start_frame =
                            emitted_frames.saturating_sub(GENERATOR_HALO_FRAMES + window_start);
                        // The generator sees the same latent context, but returns only
                        // new PCM and the overlap required by the next crossfade.
                        let left = if renderer.windowed {
                            emitted_frames
                                .checked_sub(window_start + start_frame)
                                .ok_or_else(|| {
                                    GSVError::from("VITS window starts after emitted PCM")
                                })?
                        } else {
                            0
                        };
                        let right = (lookahead - retained) * VITS_FRAMES_PER_TOKEN;
                        let audio = renderer.render_window(
                            &phones,
                            &semantic,
                            reference,
                            start_frame,
                            [left, right],
                            &mut output.condition,
                        )?;
                        (audio, window_start + start_frame + left)
                    };
                    let mut chunk = output.append(&audio, audio_start, retained)?;
                    drop(compute);
                    if final_chunk {
                        chunk.resize(chunk.len() + pause_samples, 0.0);
                        output = PrefixAudio::default();
                        if let Some(history) = &mut history {
                            *history = empty_flow_history();
                        }
                    }
                    let samples = chunk.len();
                    if cancelled() || (samples != 0 && !emit(spec, chunk)) {
                        break;
                    }
                    if let Some(ready) = opening_ready {
                        let _ = ready.send(());
                    }
                    playback.lock().unwrap().observe(
                        render_started,
                        Instant::now(),
                        samples,
                        spec.sample_rate,
                        new_tokens,
                        final_chunk,
                    );
                }
                Ok(())
            });
            let produce = || -> Result<(), GSVError> {
                let mut prepared = false;
                let mut submitted_tokens = 0;
                let mut sentences = sentences.into_iter();
                while let Some(sentence) = sentences.next() {
                    if cancelled() {
                        return Ok(());
                    }
                    let features = {
                        let Some(_compute) = enter_compute() else {
                            return Ok(());
                        };
                        self.text_processor.get_phone_and_bert_for_line(
                            &sentence.text,
                            lang,
                            sentence.line_lang,
                        )
                    };
                    let (_, phones, bert) = match features {
                        Ok(features) => features,
                        Err(error)
                            if sentence.line_lang == crate::Lang::Ja
                                || matches!(lang, LangId::Japanese) =>
                        {
                            return Err(error.into());
                        }
                        Err(_) => continue,
                    };
                    let phones: Arc<[i64]> = phones.into();
                    let pause_samples = sentence
                        .pause_after
                        .samples(spec.sample_rate, postprocess.fragment_interval);
                    let opening = !prepared;
                    let stream_sentence = options.stream_sentence(phones.len(), opening);
                    prepared = true;
                    let mut block_tokens = options.block_tokens;
                    let mut next_preview = block_tokens + LOOKAHEAD_TOKENS;
                    let mut sent_preview = false;
                    let mut prepare = prepare_condition;
                    let mut committed_tokens = 0usize;
                    let result = self.synthesize_semantic_with_progress(
                        &bert,
                        &phones,
                        reference,
                        sampling,
                        enter_compute,
                        |tokens, final_chunk| {
                            if cancelled() {
                                return false;
                            }
                            // Start after prefill, while T2S decodes the first block.
                            // A busy renderer can fill the cache on its first audio job.
                            if prepare {
                                prepare = false;
                                let _ = sender.try_send(RenderJob::Prepare(phones.clone()));
                            }
                            if final_chunk && !sent_preview {
                                return true;
                            }
                            let mut token_end = tokens.len();
                            if !final_chunk {
                                if !stream_sentence || tokens.len() < next_preview {
                                    return true;
                                }
                                let target = if sent_preview {
                                    playback.lock().unwrap().next_block(
                                        Instant::now(),
                                        options.block_tokens,
                                        block_tokens,
                                        submitted_tokens,
                                    )
                                } else {
                                    options.block_tokens
                                };
                                token_end = committed_tokens + target + LOOKAHEAD_TOKENS;
                                if tokens.len() < token_end {
                                    return true;
                                }
                                block_tokens = target;
                                next_preview = token_end + options.block_tokens;
                                sent_preview = true;
                            }
                            let start_token = options
                                .vits_left_context_tokens
                                .map_or(0, |left| committed_tokens.saturating_sub(left));
                            let previous = committed_tokens;
                            committed_tokens =
                                token_end - if final_chunk { 0 } else { LOOKAHEAD_TOKENS };
                            let new_tokens = committed_tokens - previous;
                            submitted_tokens += new_tokens;
                            sender
                                .send(RenderJob::Audio(Render {
                                    opening_ready: None,
                                    phones: phones.clone(),
                                    tokens: tokens[start_token..token_end].to_vec(),
                                    start_token,
                                    new_tokens,
                                    final_chunk,
                                    pause_samples,
                                }))
                                .is_ok()
                        },
                    )?;
                    let Some(semantic) = result else {
                        return Ok(());
                    };
                    if !sent_preview {
                        // Give a whole opening sentence the CPU before the next
                        // sentence starts BERT and prefill. Streamed openings keep
                        // decoding in parallel to fill the playback buffer.
                        let (opening_ready, wait) = if opening && !sentences.as_slice().is_empty() {
                            let (tx, rx) = sync_channel(1);
                            (Some(tx), Some(rx))
                        } else {
                            (None, None)
                        };
                        let new_tokens = semantic.len();
                        submitted_tokens += new_tokens;
                        if sender
                            .send(RenderJob::Audio(Render {
                                opening_ready,
                                phones,
                                tokens: semantic.into_raw_vec_and_offset().0,
                                start_token: 0,
                                new_tokens,
                                final_chunk: true,
                                pause_samples,
                            }))
                            .is_err()
                        {
                            return Ok(());
                        }
                        // Cancellation and renderer errors drop the sender.
                        if wait.is_some_and(|ready| ready.recv().is_err()) {
                            return Ok(());
                        }
                    }
                }
                if !prepared {
                    return Err(GSVError::from(
                        "No phonemes or BERT features could be generated for the text",
                    ));
                }
                Ok(())
            };
            let produced = produce();
            drop(sender);
            let rendered = worker
                .join()
                .map_err(|_| GSVError::from("VITS worker panicked"))?;
            rendered.and(produced)
        });
        self.sovits = Some(vocoder);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires GSV_TEST_BUNDLE with incremental v2Pro streaming"]
    fn conditioning_lives_for_one_sentence_and_resets_on_cancellation() -> Result<(), GSVError> {
        let path = std::path::PathBuf::from(std::env::var_os("GSV_TEST_BUNDLE").unwrap());
        let mut model = TTSModel::from_bundle_lazy_reference(&path)?;
        model.process_reference_sync(
            std::path::Path::new("doc/audio/reference.wav"),
            include_str!("../doc/audio/reference.txt").trim(),
            LangId::Auto,
        )?;
        let reference = model.encode_reference()?;
        let run = |model: &mut TTSModel, text: &str, cancel: bool| -> Result<usize, GSVError> {
            let mut chunks = 0;
            model.synthesize_token_chunks_sync(
                text,
                crate::InferParams {
                    seed: Some(42),
                    temperature: 0.6,
                    ..Default::default()
                }
                .to_sampling_params(),
                LangId::Auto,
                PostprocessParams::default(),
                TokenStreamOptions {
                    block_tokens: 8,
                    vits_left_context_tokens: None,
                },
                || false,
                |_, pcm| {
                    assert!(!pcm.is_empty() && pcm.iter().all(|x| x.is_finite()));
                    chunks += 1;
                    !cancel
                },
            )?;
            Ok(chunks)
        };
        assert_eq!(
            run(&mut model, "我会把这件事记下来，明天提醒你。", true)?,
            1
        );
        assert_eq!(model.sovits.as_ref().unwrap().condition_runs, 1);
        model.restore_reference(&reference)?;
        assert!(
            run(
                &mut model,
                "好的，我来看看。等一下，我把结果发给你。",
                false
            )? > 2
        );
        assert_eq!(model.sovits.as_ref().unwrap().condition_runs, 3);
        // A whole short opening waits for the renderer before sentence two.
        // Cancelling in its callback must release that wait and the next request.
        let short_opening = "嗯。等雨停下来以后，我们沿着河边走到灯塔。";
        assert_eq!(run(&mut model, short_opening, true)?, 1);
        assert_eq!(model.sovits.as_ref().unwrap().condition_runs, 4);
        assert!(run(&mut model, short_opening, false)? >= 2);
        assert_eq!(model.sovits.as_ref().unwrap().condition_runs, 6);
        Ok(())
    }

    #[test]
    fn short_preview_applies_only_to_the_opening_at_minimum_block_size() {
        let mut options = TokenStreamOptions {
            block_tokens: 8,
            vits_left_context_tokens: None,
        };
        assert!(!options.stream_sentence(11, true));
        assert!(options.stream_sentence(12, true));
        assert!(!options.stream_sentence(23, false));
        options.block_tokens = 16;
        assert!(!options.stream_sentence(23, true));
        assert!(options.stream_sentence(24, false));
    }

    #[test]
    fn growth_while_waiting_for_first_pcm_is_bounded() {
        let progress = PlaybackProgress::default();
        let now = Instant::now();
        assert_eq!(progress.next_block(now, 8, 8, 8), 12);
        assert_eq!(progress.next_block(now, 8, 12, 20), 8);
        assert_eq!(progress.next_block(now, 96, 96, 96), MAX_BLOCK_TOKENS);
    }

    #[test]
    fn adaptive_block_respects_playback_slack_and_pending_work() {
        let start = Instant::now();
        let mut progress = PlaybackProgress::default();
        assert_eq!(progress.next_block(start, 8, 8, 0), 8);

        let first = start + Duration::from_millis(80);
        progress.observe(start, first, vits_output_samples(8), 32_000, 8, false);
        assert_eq!(progress.next_block(first, 8, 8, 8), 12);
        assert_eq!(progress.next_block(first, 8, 8, 20), 8);
        let almost_empty = first + Duration::from_millis(250);
        assert_eq!(progress.next_block(almost_empty, 8, 8, 8), 8);

        let delayed = first + Duration::from_millis(420);
        progress.observe(first, delayed, vits_output_samples(8), 32_000, 8, false);
        assert_eq!(progress.next_block(delayed, 8, 12, 16), 8);
        assert_eq!(
            progress.playback_end,
            Some(delayed + Duration::from_millis(320))
        );
    }

    #[test]
    fn windowed_chunks_keep_the_same_crossfade_and_tail() {
        let mut full = PrefixAudio::default();
        let mut window = PrefixAudio::default();
        for (step, count) in [8, 12, 3].into_iter().enumerate() {
            let last = step == 2;
            let emitted = full.emitted;
            let start = (emitted / VITS_UPSAMPLE_RATE).saturating_sub(GENERATOR_HALO_FRAMES);
            let left = emitted - start * VITS_UPSAMPLE_RATE;
            let keep = if last { 0 } else { OVERLAP_TOKENS };
            let look = if last { 0 } else { LOOKAHEAD_TOKENS };
            let audio: Vec<_> = (0..left + vits_output_samples(count + look))
                .map(|i| (step + i) as f32 * 0.00001)
                .collect();
            let trimmed = &audio[left..left + vits_output_samples(count + keep)];
            assert_eq!(
                full.append(&audio, start, look).unwrap(),
                window
                    .append(trimmed, emitted / VITS_UPSAMPLE_RATE, keep)
                    .unwrap()
            );
            assert_eq!(full.emitted, window.emitted);
            assert_eq!(full.overlap, window.overlap);
        }
        assert_eq!(window.emitted, vits_output_samples(23));
    }

    #[test]
    fn prefix_join_preserves_length_and_crossfades_the_retained_audio() {
        let overlap = vits_output_samples(OVERLAP_TOKENS);
        let lookahead = vits_output_samples(LOOKAHEAD_TOKENS);
        let mut stream = PrefixAudio::default();
        assert_eq!(
            stream
                .append(&vec![0.25; overlap + lookahead], 0, LOOKAHEAD_TOKENS)
                .unwrap(),
            vec![0.25; overlap]
        );
        let tail = stream
            .append(&vec![0.75; overlap * 3 - VITS_UPSAMPLE_RATE], 1, 0)
            .unwrap();
        assert_eq!(tail.len(), overlap * 2);
        assert_eq!(tail[0], 0.25);
        assert_eq!(tail[overlap - 1], 0.75);
        assert_eq!(tail[overlap], 0.75);
    }
}
