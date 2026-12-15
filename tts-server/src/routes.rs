use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use qwen3_tts::{AudioBuffer, Language, Qwen3TTS, Speaker, StreamingSession, SynthesisOptions};

use crate::embedding::SerializablePrompt;
use crate::state::AppState;
use crate::streaming;
use crate::text_norm;

/// Size of each audio chunk in PCM bytes sent through the streaming protocol.
/// ~0.8s of 24kHz 16-bit mono audio = 24000 * 2 * 0.8 = 38400 bytes.
const STREAM_CHUNK_PCM_BYTES: usize = 38400;

// ── Request/Response types ──

#[derive(Deserialize)]
pub struct ExtractEmbeddingRequest {
    pub ref_audio_path: String,
    pub ref_text: Option<String>,
    pub output_path: String,
}

#[derive(Serialize)]
pub struct ExtractEmbeddingResponse {
    pub status: String,
    pub output_path: String,
}

#[derive(Deserialize)]
pub struct CloneStreamRequest {
    /// Reference audio path. Optional when `embedding_path` points to an existing `.bin` file
    /// (enables fast Emotion Bank switching by `embedding_path` alone).
    pub ref_audio_path: Option<String>,
    pub ref_text: Option<String>,
    pub text: String,
    pub language: Option<String>,
    pub embedding_path: Option<String>,
    /// Number of codec frames per streaming chunk (default: 10).
    /// Lower = faster TTFB, higher = better throughput.
    pub chunk_frames: Option<usize>,
    /// Optional per-request pronunciation overrides (`{"原词": "同音读法"}`).
    pub pronunciations: Option<HashMap<String, String>>,
}

#[derive(Serialize)]
pub struct HealthResponse {
    pub model_loaded: bool,
    pub custom_voice_loaded: bool,
    pub voice_design_loaded: bool,
    pub backend: String,
    pub cached_prompts: usize,
    pub queue_size: u32,
    pub uptime_s: u64,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

fn error_json(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::to_string(&ErrorBody {
        error: msg.to_string(),
    })
    .unwrap();
    Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .body(Body::from(body))
        .unwrap()
}

/// Extract X-Request-Id from headers (set by middleware).
fn request_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string()
}

// ── GET /health ──

pub async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let uptime = state.started_at.elapsed().as_secs();
    let cached = state.cache_size().await;
    let queue = state.get_queue_size().await;

    Json(HealthResponse {
        model_loaded: state.is_base_loaded(),
        custom_voice_loaded: state.is_custom_voice_loaded(),
        voice_design_loaded: state.is_voice_design_loaded(),
        backend: state.device_label.clone(),
        cached_prompts: cached,
        queue_size: queue,
        uptime_s: uptime,
    })
}

// ── POST /extract-embedding ──

pub async fn extract_embedding(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ExtractEmbeddingRequest>,
) -> Response {
    let start = Instant::now();
    let rid = request_id(&headers);
    tracing::info!(
        request_id = %rid,
        ref_audio = %req.ref_audio_path,
        ref_text = ?req.ref_text,
        output = %req.output_path,
        "extract_embedding_start"
    );

    // Load reference audio (IO-bound, do before acquiring lock)
    let ref_audio = match AudioBuffer::load(&req.ref_audio_path) {
        Ok(a) => a,
        Err(e) => {
            tracing::error!(request_id = %rid, error = %e, "Failed to load reference audio");
            return error_json(
                StatusCode::BAD_REQUEST,
                &format!("Failed to load reference audio: {}", e),
            );
        }
    };

    state.increment_queue().await;
    let ref_text_owned = req.ref_text.clone();
    let output_path_owned = req.output_path.clone();

    // Run extraction in a blocking task (model is behind std::sync::Mutex)
    let state_clone = Arc::clone(&state);
    let rid2 = rid.clone();
    let result = tokio::task::spawn_blocking(move || {
        let guard = state_clone.lock_base_model()?;
        let model = guard.as_ref().expect("base model loaded");
        let ref_text = ref_text_owned.as_deref().filter(|s| !s.trim().is_empty());
        tracing::info!(request_id = %rid2, "Extracting voice clone prompt...");
        let prompt = model.create_voice_clone_prompt(&ref_audio, ref_text)?;

        // Serialize
        let serializable = SerializablePrompt::from_prompt(&prompt, ref_text)?;
        let output_path = Path::new(&output_path_owned);
        if let Some(parent) = output_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        serializable.save(output_path)?;

        Ok::<SerializablePrompt, anyhow::Error>(serializable)
    })
    .await;

    state.decrement_queue().await;

    match result {
        Ok(Ok(serializable)) => {
            // Cache the serialized prompt
            state
                .cache_prompt(req.output_path.clone(), serializable)
                .await;

            let duration_ms = start.elapsed().as_millis() as u64;
            tracing::info!(
                request_id = %rid,
                duration_ms = duration_ms,
                "extract_embedding_complete"
            );

            Json(ExtractEmbeddingResponse {
                status: "ok".to_string(),
                output_path: req.output_path,
            })
            .into_response()
        }
        Ok(Err(e)) => {
            tracing::error!(request_id = %rid, error = %e, duration_ms = start.elapsed().as_millis() as u64, "Embedding extraction failed");
            error_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Embedding extraction failed: {}", e),
            )
        }
        Err(e) => {
            tracing::error!(request_id = %rid, error = %e, "Embedding task panicked");
            error_json(StatusCode::INTERNAL_SERVER_ERROR, "Internal error")
        }
    }
}

// ── POST /clone-stream ──

pub async fn clone_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CloneStreamRequest>,
) -> Response {
    let start = Instant::now();
    let rid = request_id(&headers);
    tracing::info!(
        request_id = %rid,
        text_len = req.text.len(),
        text_preview = %truncate_str(&req.text, 50),
        language = ?req.language,
        has_embedding = req.embedding_path.is_some(),
        "clone_stream_start"
    );

    let language = parse_language(req.language.as_deref());

    // Resolve voice clone prompt (may load from cache/disk/extract)
    let prompt_data = match resolve_prompt_data(&state, &req, &rid).await {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(request_id = %rid, error = %e, "Failed to resolve voice clone prompt");
            return error_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Prompt resolution failed: {}", e),
            );
        }
    };

    let text = text_norm::apply_pronunciations(
        &req.text,
        &state.pronunciations,
        req.pronunciations.as_ref(),
    );
    if text != req.text {
        tracing::info!(
            request_id = %rid,
            normalized_preview = %truncate_str(&text, 60),
            "Applied pronunciation overrides"
        );
    }
    let options = SynthesisOptions {
        chunk_frames: req.chunk_frames.filter(|&n| n > 0).unwrap_or(10),
        ..sampling_options()
    };
    stream_response(
        state,
        rid,
        start,
        "clone_stream",
        ModelKind::Base,
        move |model| {
            // Reconstruct VoiceClonePrompt from serializable data
            let prompt = prompt_data
                .to_prompt(model.device())
                .map_err(|e| anyhow::anyhow!("Failed to reconstruct prompt: {}", e))?;
            model.synthesize_voice_clone_streaming(&text, &prompt, language, options)
        },
    )
}

// ── GET /speakers ──

/// Preset speakers of the CustomVoice model: (id, display name, description),
/// descriptions from the official QwenLM/Qwen3-TTS README.
const SPEAKERS: &[(&str, &str, &str)] = &[
    (
        "serena",
        "Serena",
        "Warm, gentle young female voice. (Chinese)",
    ),
    (
        "vivian",
        "Vivian",
        "Bright, slightly edgy young female voice. (Chinese)",
    ),
    (
        "uncle_fu",
        "Uncle_Fu",
        "Seasoned male voice with a low, mellow timbre. (Chinese)",
    ),
    (
        "ryan",
        "Ryan",
        "Dynamic male voice with strong rhythmic drive. (English)",
    ),
    (
        "aiden",
        "Aiden",
        "Sunny American male voice with a clear midrange. (English)",
    ),
    (
        "ono_anna",
        "Ono_Anna",
        "Playful Japanese female voice with a light, nimble timbre. (Japanese)",
    ),
    (
        "sohee",
        "Sohee",
        "Warm Korean female voice with rich emotion. (Korean)",
    ),
    (
        "eric",
        "Eric",
        "Lively Chengdu male voice with a slightly husky brightness. (Sichuan dialect)",
    ),
    (
        "dylan",
        "Dylan",
        "Youthful Beijing male voice with a clear, natural timbre. (Beijing dialect)",
    ),
];

#[derive(Serialize)]
pub struct SpeakerInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// Whether `/tts-stream` honors `instruct` for this speaker.
    pub instruct: bool,
}

pub async fn speakers(State(state): State<Arc<AppState>>) -> Json<Vec<SpeakerInfo>> {
    if !state.is_custom_voice_enabled() {
        return Json(Vec::new());
    }
    Json(
        SPEAKERS
            .iter()
            .map(|&(id, name, description)| SpeakerInfo {
                id,
                name,
                description,
                instruct: state.custom_voice_instruct,
            })
            .collect(),
    )
}

// ── POST /tts-stream ──

#[derive(Deserialize)]
pub struct TtsStreamRequest {
    pub voice: String,
    pub text: String,
    pub language: Option<String>,
    /// Style instruction, e.g. "用特别愤怒的语气说" (1.7B CustomVoice only).
    pub instruct: Option<String>,
    /// Optional per-request pronunciation overrides (`{"原词": "同音读法"}`).
    pub pronunciations: Option<HashMap<String, String>>,
}

pub async fn tts_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<TtsStreamRequest>,
) -> Response {
    let start = Instant::now();
    let rid = request_id(&headers);
    tracing::info!(
        request_id = %rid,
        voice = %req.voice,
        text_len = req.text.len(),
        instruct = ?req.instruct,
        "tts_stream_start"
    );

    if !state.is_custom_voice_enabled() {
        return error_json(
            StatusCode::BAD_REQUEST,
            "Preset voices are disabled (no CustomVoice model loaded)",
        );
    }
    let speaker: Speaker = match req.voice.parse() {
        Ok(s) => s,
        Err(_) => {
            return error_json(
                StatusCode::BAD_REQUEST,
                &format!("Unknown voice: {}", req.voice),
            )
        }
    };
    // "Auto" means the speaker's native language, as in the official CustomVoice demo.
    let language = match req.language.as_deref() {
        None | Some("") => speaker.native_language(),
        Some(s) if s.eq_ignore_ascii_case("auto") => speaker.native_language(),
        explicit => parse_language(explicit),
    };

    let text = text_norm::apply_pronunciations(
        &req.text,
        &state.pronunciations,
        req.pronunciations.as_ref(),
    );
    if text != req.text {
        tracing::info!(
            request_id = %rid,
            normalized_preview = %truncate_str(&text, 60),
            "Applied pronunciation overrides"
        );
    }
    let instruct = req.instruct.unwrap_or_default();
    stream_response(
        state,
        rid,
        start,
        "tts_stream",
        ModelKind::CustomVoice,
        move |model| {
            model.synthesize_streaming_with_instruct(
                &text,
                speaker,
                language,
                &instruct,
                sampling_options(),
            )
        },
    )
}

// ── POST /voice-design & POST /voice-design-stream ──

#[derive(Deserialize)]
pub struct VoiceDesignRequest {
    pub text: String,
    /// Natural language voice description, e.g. "低沉沙哑的中年男性，语速缓慢沉稳"
    pub instruct: String,
    pub language: Option<String>,
    /// Number of codec frames per streaming chunk (default: 10, `/voice-design-stream` only).
    pub chunk_frames: Option<usize>,
    /// Optional RNG seed for reproducible voice sampling.
    pub seed: Option<u64>,
    /// Optional per-request pronunciation overrides (`{"原词": "同音读法"}`).
    pub pronunciations: Option<HashMap<String, String>>,
}

/// Shared validation for `/voice-design` and `/voice-design-stream`.
fn validate_voice_design(state: &AppState, req: &VoiceDesignRequest) -> Option<Response> {
    if !state.is_voice_design_enabled() {
        return Some(error_json(
            StatusCode::BAD_REQUEST,
            "VoiceDesign is disabled (start server with --voice-design-model <path>)",
        ));
    }
    if req.text.trim().is_empty() {
        return Some(error_json(StatusCode::BAD_REQUEST, "text must not be empty"));
    }
    if req.instruct.trim().is_empty() {
        return Some(error_json(
            StatusCode::BAD_REQUEST,
            "instruct must not be empty",
        ));
    }
    None
}

/// Non-streaming VoiceDesign endpoint returning a standard 24kHz 16-bit mono WAV (`audio/wav`).
pub async fn voice_design(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VoiceDesignRequest>,
) -> Response {
    let start = Instant::now();
    let rid = request_id(&headers);
    tracing::info!(
        request_id = %rid,
        text_len = req.text.len(),
        text_preview = %truncate_str(&req.text, 50),
        instruct_preview = %truncate_str(&req.instruct, 60),
        language = ?req.language,
        "voice_design_start"
    );

    if let Some(err_resp) = validate_voice_design(&state, &req) {
        return err_resp;
    }

    let language = parse_language(req.language.as_deref());
    let text = text_norm::apply_pronunciations(
        &req.text,
        &state.pronunciations,
        req.pronunciations.as_ref(),
    );
    if text != req.text {
        tracing::info!(
            request_id = %rid,
            normalized_preview = %truncate_str(&text, 60),
            "Applied pronunciation overrides"
        );
    }
    let instruct = req.instruct;
    let options = SynthesisOptions {
        seed: req.seed,
        ..sampling_options()
    };

    state.increment_queue().await;
    let state_clone = Arc::clone(&state);
    let rid2 = rid.clone();
    let result = tokio::task::spawn_blocking(move || {
        let guard = state_clone.lock_voice_design()?;
        let model = guard.as_ref().expect("voice design model loaded");

        let gen_start = Instant::now();
        let audio = model.synthesize_voice_design(&text, &instruct, language, Some(options))?;
        let wav_bytes = encode_wav_bytes(&audio)?;

        let gen_ms = gen_start.elapsed().as_millis() as u64;
        let audio_ms = (audio.samples.len() as f64 / audio.sample_rate as f64 * 1000.0) as u64;
        let rtf = if audio_ms > 0 {
            gen_ms as f64 / audio_ms as f64
        } else {
            0.0
        };
        tracing::info!(
            request_id = %rid2,
            gen_ms = gen_ms,
            audio_ms = audio_ms,
            rtf = format!("{:.2}", rtf),
            samples = audio.samples.len(),
            "voice_design_generation_complete"
        );
        Ok::<Vec<u8>, anyhow::Error>(wav_bytes)
    })
    .await;
    state.decrement_queue().await;

    match result {
        Ok(Ok(wav_bytes)) => {
            tracing::info!(
                request_id = %rid,
                total_ms = start.elapsed().as_millis() as u64,
                wav_bytes = wav_bytes.len(),
                "voice_design_complete"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header("Content-Type", "audio/wav")
                .body(Body::from(wav_bytes))
                .unwrap()
        }
        Ok(Err(e)) => {
            tracing::error!(request_id = %rid, error = %e, "VoiceDesign synthesis failed");
            error_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("VoiceDesign synthesis failed: {}", e),
            )
        }
        Err(e) => {
            tracing::error!(request_id = %rid, error = %e, "VoiceDesign task panicked");
            error_json(StatusCode::INTERNAL_SERVER_ERROR, "Internal error")
        }
    }
}

/// Streaming VoiceDesign endpoint using the shared binary frame protocol.
pub async fn voice_design_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VoiceDesignRequest>,
) -> Response {
    let start = Instant::now();
    let rid = request_id(&headers);
    tracing::info!(
        request_id = %rid,
        text_len = req.text.len(),
        text_preview = %truncate_str(&req.text, 50),
        instruct_preview = %truncate_str(&req.instruct, 60),
        language = ?req.language,
        "voice_design_stream_start"
    );

    if let Some(err_resp) = validate_voice_design(&state, &req) {
        return err_resp;
    }

    let language = parse_language(req.language.as_deref());
    let text = text_norm::apply_pronunciations(
        &req.text,
        &state.pronunciations,
        req.pronunciations.as_ref(),
    );
    if text != req.text {
        tracing::info!(
            request_id = %rid,
            normalized_preview = %truncate_str(&text, 60),
            "Applied pronunciation overrides"
        );
    }
    let instruct = req.instruct;
    let options = SynthesisOptions {
        chunk_frames: req.chunk_frames.filter(|&n| n > 0).unwrap_or(10),
        seed: req.seed,
        ..sampling_options()
    };

    stream_response(
        state,
        rid,
        start,
        "voice_design_stream",
        ModelKind::VoiceDesign,
        move |model| model.synthesize_voice_design_streaming(&text, &instruct, language, options),
    )
}

/// Encode an `AudioBuffer` into an in-memory 16-bit mono WAV payload.
fn encode_wav_bytes(audio: &AudioBuffer) -> anyhow::Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio.sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + audio.samples.len() * 2));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &s in &audio.samples {
            let clamped = s.max(-1.0).min(1.0);
            writer.write_sample((clamped * 32767.0) as i16)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

// ── Streaming generation ──

#[derive(Clone, Copy)]
enum ModelKind {
    Base,
    CustomVoice,
    VoiceDesign,
}

/// Sampling parameters shared by all streaming endpoints.
fn sampling_options() -> SynthesisOptions {
    SynthesisOptions {
        temperature: 0.9,
        top_k: 50,
        top_p: 0.9,
        repetition_penalty: 1.05,
        ..Default::default()
    }
}

/// Run a streaming session on a blocking thread and return its audio as a
/// chunked binary-frame response. `make_session` runs with the model locked.
fn stream_response<F>(
    state: Arc<AppState>,
    rid: String,
    start: Instant,
    label: &'static str,
    kind: ModelKind,
    make_session: F,
) -> Response
where
    F: for<'a> FnOnce(&'a Qwen3TTS) -> anyhow::Result<StreamingSession<'a>> + Send + 'static,
{
    // Channel for streaming binary frames to the HTTP response
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(32);

    // Spawn the generation task
    tokio::task::spawn(async move {
        state.increment_queue().await;

        let tx2 = tx.clone();
        let rid2 = rid.clone();
        let state_for_blocking = Arc::clone(&state);
        let result = tokio::task::spawn_blocking(move || {
            // Lock (and lazily load if needed) the model for the duration of generation
            let guard = match kind {
                ModelKind::Base => state_for_blocking.lock_base_model(),
                ModelKind::CustomVoice => state_for_blocking.lock_custom_voice(),
                ModelKind::VoiceDesign => state_for_blocking.lock_voice_design(),
            };
            let guard = match guard {
                Ok(g) => g,
                Err(e) => {
                    tracing::error!(request_id = %rid2, error = %e, "Failed to load TTS model");
                    let _ = tx2.blocking_send(Ok(streaming::build_error_frame(&format!(
                        "Failed to load TTS model: {}",
                        e
                    ))));
                    return Err(e);
                }
            };
            let model = guard.as_ref().expect("model loaded");

            tracing::info!(request_id = %rid2, "Generation starting...");
            let gen_start = Instant::now();
            let mut total_samples: usize = 0;
            let mut chunk_index: u32 = 0;
            let mut actual_sample_rate: u32 = 24000;

            // Use streaming session for true streaming
            let mut session = match make_session(&model) {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!(request_id = %rid2, error = %e, "Failed to create streaming session");
                    let _ = tx2.blocking_send(Ok(streaming::build_error_frame(
                        &format!("Failed to create streaming session: {}", e),
                    )));
                    return Err(e);
                }
            };

            // Stream chunks as they are generated
            while let Some(audio_result) = session.next() {
                match audio_result {
                    Ok(audio) => {
                        let pcm_bytes = streaming::samples_to_pcm_bytes(&audio.samples);
                        let sample_rate = audio.sample_rate as u32;
                        actual_sample_rate = sample_rate;
                        total_samples += audio.samples.len();

                        // Send audio chunk(s)
                        for chunk_data in pcm_bytes.chunks(STREAM_CHUNK_PCM_BYTES) {
                            let frame = streaming::build_audio_frame(chunk_index, sample_rate, chunk_data);
                            if tx2.blocking_send(Ok(frame)).is_err() {
                                tracing::warn!(request_id = %rid2, chunk = chunk_index, "Client disconnected");
                                return Ok(());
                            }
                        }
                        chunk_index += 1;
                    }
                    Err(e) => {
                        tracing::error!(request_id = %rid2, error = %e, "Streaming generation failed");
                        let _ = tx2.blocking_send(Ok(streaming::build_error_frame(
                            &format!("Generation failed: {}", e),
                        )));
                        return Err(e);
                    }
                }
            }

            let gen_ms = gen_start.elapsed().as_millis() as u64;
            let audio_duration_ms = (total_samples as f64 / actual_sample_rate as f64 * 1000.0) as u64;
            let rtf = if audio_duration_ms > 0 {
                gen_ms as f64 / audio_duration_ms as f64
            } else {
                0.0
            };

            tracing::info!(
                request_id = %rid2,
                gen_ms = gen_ms,
                audio_ms = audio_duration_ms,
                rtf = format!("{:.2}", rtf),
                samples = total_samples,
                chunks = chunk_index,
                "Generation complete"
            );

            // Send end frame
            let end_frame = streaming::build_end_frame(chunk_index);
            let _ = tx2.blocking_send(Ok(end_frame));

            Ok::<(), anyhow::Error>(())
        })
        .await;

        state.decrement_queue().await;

        match result {
            Ok(Ok(())) => {
                tracing::info!(
                    request_id = %rid,
                    total_ms = start.elapsed().as_millis() as u64,
                    "{}_complete", label
                );
            }
            Ok(Err(e)) => {
                tracing::error!(
                    request_id = %rid,
                    error = %e,
                    total_ms = start.elapsed().as_millis() as u64,
                    "{}_generation_failed", label
                );
            }
            Err(e) => {
                tracing::error!(request_id = %rid, error = %e, "{}_task_panicked", label);
                let _ = tx
                    .send(Ok(streaming::build_error_frame("Internal error")))
                    .await;
            }
        }
    });

    // Return the streaming response
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));

    Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "application/octet-stream")
        .header("Transfer-Encoding", "chunked")
        .body(body)
        .unwrap()
}

/// Resolve the voice clone prompt data from cache, disk, or by extracting from audio.
/// Returns a SerializablePrompt which can be sent to a blocking thread.
async fn resolve_prompt_data(
    state: &Arc<AppState>,
    req: &CloneStreamRequest,
    request_id: &str,
) -> anyhow::Result<SerializablePrompt> {
    // 1. Try cache by embedding path (disabled - causes Metal resource accumulation)
    // if let Some(path) = &req.embedding_path {
    //     if let Some(cached) = state.get_cached_prompt(path).await {
    //         tracing::info!(request_id = %request_id, source = "cache", path = %path, "Prompt resolved");
    //         return Ok(cached);
    //     }
    // }

    // 2. Always load from disk (avoid caching GPU tensors)
    if let Some(path) = &req.embedding_path {
        let disk_path = Path::new(path);
        if disk_path.exists() {
            tracing::info!(request_id = %request_id, source = "disk", path = %path, "Prompt resolved");
            let serializable = SerializablePrompt::load(disk_path)?;
            // Don't cache - always reload from disk to avoid Metal resource issues
            return Ok(serializable);
        }
    }

    // 3. Extract from reference audio
    let ref_audio_path = req
        .ref_audio_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "ref_audio_path is required when embedding_path is missing or does not exist"
            )
        })?
        .to_string();

    tracing::info!(
        request_id = %request_id,
        source = "extract",
        ref_audio = %ref_audio_path,
        "Extracting prompt from audio..."
    );

    let ref_text_owned = req.ref_text.clone();
    let state_clone = Arc::clone(state);

    let serializable = tokio::task::spawn_blocking(move || {
        let ref_audio = AudioBuffer::load(&ref_audio_path)?;
        let ref_text = ref_text_owned.as_deref().filter(|s| !s.trim().is_empty());
        let guard = state_clone.lock_base_model()?;
        let model = guard.as_ref().expect("base model loaded");
        let prompt = model.create_voice_clone_prompt(&ref_audio, ref_text)?;
        SerializablePrompt::from_prompt(&prompt, ref_text)
    })
    .await??;

    Ok(serializable)
}

// ── POST /cache/clear ──

pub async fn clear_cache(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let prev_size = state.cache_size().await;
    state.clear_cache().await;
    tracing::info!(cleared_entries = prev_size, "Prompt cache cleared");
    Json(serde_json::json!({ "status": "ok", "cleared": prev_size }))
}

// ── Helpers ──

fn parse_language(s: Option<&str>) -> Language {
    match s.map(|s| s.to_lowercase()).as_deref() {
        Some("en" | "english") => Language::English,
        Some("zh" | "chinese") => Language::Chinese,
        Some("ja" | "japanese") => Language::Japanese,
        Some("ko" | "korean") => Language::Korean,
        Some("de" | "german") => Language::German,
        Some("fr" | "french") => Language::French,
        Some("ru" | "russian") => Language::Russian,
        Some("pt" | "portuguese") => Language::Portuguese,
        Some("es" | "spanish") => Language::Spanish,
        Some("it" | "italian") => Language::Italian,
        // "auto" or unknown → default to Chinese (most common for Qwen3-TTS)
        _ => Language::Chinese,
    }
}

/// Truncate a string for preview logging.
fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let truncated: String = s.chars().take(max_chars).collect();
        format!("{}...", truncated)
    }
}
