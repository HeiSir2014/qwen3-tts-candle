use std::collections::HashMap;
use std::sync::{Mutex as StdMutex, MutexGuard};
use std::time::Instant;

use std::path::{Path, PathBuf};

use anyhow::Result;
use candle_core::Device;
use qwen3_tts::{
    auto_device, device_info, AudioBuffer, Language, ModelPaths, Qwen3TTS, Speaker,
    SynthesisOptions,
};
use tokio::sync::Mutex as TokioMutex;

use crate::embedding::SerializablePrompt;
use crate::text_norm;

/// Shared application state accessible from all route handlers.
///
/// The model uses a std::sync::Mutex because inference is CPU/GPU-bound
/// and must be held across blocking operations (spawn_blocking).
pub struct AppState {
    /// Base / VoiceClone model slot (loaded eagerly or lazily on first request).
    pub model: StdMutex<Option<Qwen3TTS>>,
    /// Configured Base model path.
    pub model_path: String,
    /// Optional CustomVoice model slot serving the preset speakers.
    pub custom_voice: StdMutex<Option<Qwen3TTS>>,
    /// Configured CustomVoice model path (`None` disables `/speakers` and `/tts-stream`).
    pub custom_voice_path: Option<String>,
    /// Whether the CustomVoice model follows style instructions (1.7B only).
    /// Cached so `/speakers` never waits on the model lock.
    pub custom_voice_instruct: bool,
    /// Optional VoiceDesign model slot serving text-described voices.
    pub voice_design: StdMutex<Option<Qwen3TTS>>,
    /// Configured VoiceDesign model path (`None` disables `/voice-design*`).
    pub voice_design_path: Option<String>,
    /// Compute device shared by lazily loaded models.
    pub device: Device,
    /// Global pronunciation override dictionary (`original -> homophone`).
    pub pronunciations: HashMap<String, String>,
    /// Cache of pre-computed voice clone prompts, keyed by embedding file path.
    pub prompt_cache: TokioMutex<HashMap<String, SerializablePrompt>>,
    /// Number of requests currently waiting for the model lock.
    pub queue_size: TokioMutex<u32>,
    /// Server startup time for uptime reporting.
    pub started_at: Instant,
    /// Device description string (e.g. "Metal", "CUDA", "CPU").
    pub device_label: String,
}

const MAX_CACHE_SIZE: usize = 50;

impl AppState {
    /// Create a new AppState. When `lazy` is `true`, no model weights are loaded at startup;
    /// each model slot is loaded on-demand on the first request that needs it.
    pub fn new(
        model_path: &str,
        custom_voice_path: Option<&str>,
        voice_design_path: Option<&str>,
        pronunciations_file: Option<&str>,
        device_str: &str,
        lazy: bool,
    ) -> Result<Self> {
        let device = if device_str == "auto" {
            auto_device()?
        } else {
            qwen3_tts::parse_device(device_str)?
        };

        let label = device_info(&device);
        tracing::info!("Device: {} (lazy={})", label, lazy);

        let pronunciations = match pronunciations_file {
            Some(path) => {
                let map = text_norm::load_pronunciations_file(Path::new(path))?;
                tracing::info!(entries = map.len(), path = %path, "Loaded global pronunciations dictionary");
                map
            }
            None => HashMap::new(),
        };

        if lazy {
            let custom_voice_instruct = custom_voice_path
                .is_some_and(|p| p.to_ascii_lowercase().contains("1.7b"));
            tracing::info!(
                "Lazy mode enabled: models will load on-demand on first request (0 VRAM used at startup)"
            );
            return Ok(Self {
                model: StdMutex::new(None),
                model_path: model_path.to_string(),
                custom_voice: StdMutex::new(None),
                custom_voice_path: custom_voice_path.map(str::to_string),
                custom_voice_instruct,
                voice_design: StdMutex::new(None),
                voice_design_path: voice_design_path.map(str::to_string),
                device,
                pronunciations,
                prompt_cache: TokioMutex::new(HashMap::new()),
                queue_size: TokioMutex::new(0),
                started_at: Instant::now(),
                device_label: label,
            });
        }

        let model = load_model(model_path, device.clone())?;
        // Warmup: run a short synthesis to JIT-compile Metal/CUDA kernels
        // so the first real request doesn't pay the compilation cost.
        tracing::info!("Warming up model (short synthesis)...");
        match model.synthesize("warmup", None) {
            Ok(audio) => {
                tracing::info!("Warmup complete");
                if model.supports_voice_cloning() {
                    match warm_up_clone(&model, &audio) {
                        Ok(()) => tracing::info!("Voice clone warmup complete"),
                        Err(e) => tracing::warn!("Voice clone warmup failed (non-fatal): {}", e),
                    }
                }
            }
            Err(e) => tracing::warn!("Warmup synthesis failed (non-fatal): {}", e),
        }

        let custom_voice = match custom_voice_path {
            Some(path) => {
                let cv = load_model(path, device.clone())?;
                if !cv.supports_preset_speakers() {
                    anyhow::bail!("{} is not a CustomVoice model", path);
                }
                match cv.synthesize_with_voice("warmup", Speaker::Serena, Language::Chinese, None) {
                    Ok(_) => tracing::info!("CustomVoice warmup complete"),
                    Err(e) => tracing::warn!("CustomVoice warmup failed (non-fatal): {}", e),
                }
                tracing::info!(instruct = cv.supports_instruct(), "CustomVoice model ready");
                Some(cv)
            }
            None => None,
        };

        let voice_design = match voice_design_path {
            Some(path) => {
                let vd = load_model(path, device.clone())?;
                if !vd.supports_voice_design() {
                    anyhow::bail!("{} is not a VoiceDesign model", path);
                }
                match vd.synthesize_voice_design(
                    "warmup",
                    "A calm neutral voice",
                    Language::Chinese,
                    None,
                ) {
                    Ok(_) => tracing::info!("VoiceDesign warmup complete"),
                    Err(e) => tracing::warn!("VoiceDesign warmup failed (non-fatal): {}", e),
                }
                tracing::info!("VoiceDesign model ready");
                Some(vd)
            }
            None => None,
        };

        let custom_voice_instruct = custom_voice.as_ref().is_some_and(|cv| cv.supports_instruct());

        Ok(Self {
            model: StdMutex::new(Some(model)),
            model_path: model_path.to_string(),
            custom_voice: StdMutex::new(custom_voice),
            custom_voice_path: custom_voice_path.map(str::to_string),
            custom_voice_instruct,
            voice_design: StdMutex::new(voice_design),
            voice_design_path: voice_design_path.map(str::to_string),
            device,
            pronunciations,
            prompt_cache: TokioMutex::new(HashMap::new()),
            queue_size: TokioMutex::new(0),
            started_at: Instant::now(),
            device_label: label,
        })
    }

    pub fn is_base_loaded(&self) -> bool {
        self.model.try_lock().map(|g| g.is_some()).unwrap_or(true)
    }

    pub fn is_custom_voice_enabled(&self) -> bool {
        self.custom_voice_path.is_some()
    }

    pub fn is_custom_voice_loaded(&self) -> bool {
        self.custom_voice.try_lock().map(|g| g.is_some()).unwrap_or(true)
    }

    pub fn is_voice_design_enabled(&self) -> bool {
        self.voice_design_path.is_some()
    }

    pub fn is_voice_design_loaded(&self) -> bool {
        self.voice_design.try_lock().map(|g| g.is_some()).unwrap_or(true)
    }

    /// Lock and lazily load the Base / VoiceClone model on first use.
    pub fn lock_base_model(&self) -> Result<MutexGuard<'_, Option<Qwen3TTS>>> {
        let mut guard = self.model.lock().unwrap();
        if guard.is_none() {
            tracing::info!(path = %self.model_path, "Lazy-loading Base model on first request...");
            let m = load_model(&self.model_path, self.device.clone())?;
            *guard = Some(m);
        }
        Ok(guard)
    }

    /// Lock and lazily load the CustomVoice model on first use.
    pub fn lock_custom_voice(&self) -> Result<MutexGuard<'_, Option<Qwen3TTS>>> {
        let path = self
            .custom_voice_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Preset voices are disabled (no CustomVoice model configured)"))?;
        let mut guard = self.custom_voice.lock().unwrap();
        if guard.is_none() {
            tracing::info!(path = %path, "Lazy-loading CustomVoice model on first request...");
            let cv = load_model(path, self.device.clone())?;
            if !cv.supports_preset_speakers() {
                anyhow::bail!("{} is not a CustomVoice model", path);
            }
            *guard = Some(cv);
        }
        Ok(guard)
    }

    /// Lock and lazily load the VoiceDesign model on first use.
    pub fn lock_voice_design(&self) -> Result<MutexGuard<'_, Option<Qwen3TTS>>> {
        let path = self
            .voice_design_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("VoiceDesign is disabled (start server with --voice-design-model <path>)"))?;
        let mut guard = self.voice_design.lock().unwrap();
        if guard.is_none() {
            tracing::info!(path = %path, "Lazy-loading VoiceDesign model on first request...");
            let vd = load_model(path, self.device.clone())?;
            if !vd.supports_voice_design() {
                anyhow::bail!("{} is not a VoiceDesign model", path);
            }
            *guard = Some(vd);
        }
        Ok(guard)
    }

    /// Insert a prompt into the cache, evicting oldest if at capacity.
    pub async fn cache_prompt(&self, key: String, serializable: SerializablePrompt) {
        let mut cache = self.prompt_cache.lock().await;
        if cache.len() >= MAX_CACHE_SIZE {
            if let Some(k) = cache.keys().next().cloned() {
                cache.remove(&k);
            }
        }
        cache.insert(key, serializable);
    }

    pub async fn cache_size(&self) -> usize {
        self.prompt_cache.lock().await.len()
    }

    pub async fn clear_cache(&self) {
        self.prompt_cache.lock().await.clear();
    }

    pub async fn increment_queue(&self) {
        let mut q = self.queue_size.lock().await;
        *q += 1;
    }

    pub async fn decrement_queue(&self) {
        let mut q = self.queue_size.lock().await;
        *q = q.saturating_sub(1);
    }

    pub async fn get_queue_size(&self) -> u32 {
        *self.queue_size.lock().await
    }
}

/// Run the /clone-stream path once (prompt extraction + first streamed chunk)
/// so the first real request doesn't pay its kernel compilation: the plain
/// warmup synthesis never touches the speaker/speech encoders or the ICL
/// decoder priming. `reference` is the warmup synthesis output.
fn warm_up_clone(model: &Qwen3TTS, reference: &AudioBuffer) -> Result<()> {
    let prompt = model.create_voice_clone_prompt(reference, Some("warmup"))?;
    let mut session = model.synthesize_voice_clone_streaming(
        "warmup",
        &prompt,
        Language::Chinese,
        SynthesisOptions::default(),
    )?;
    session.next().transpose()?;
    Ok(())
}

/// Resolve a model argument (local path or HuggingFace repo ID like `Qwen/Qwen3-TTS-...`)
/// to an existing local weights directory if present under `./models/` or `<repo>/models/`.
fn resolve_local_model_dir(model_path: &str) -> Option<PathBuf> {
    let direct = Path::new(model_path);
    if direct.join("model.safetensors").exists() {
        return Some(direct.to_path_buf());
    }

    let model_name = model_path.rsplit(['/', '\\']).next()?;
    if model_name.is_empty() {
        return None;
    }

    // 1. ./models/<model_name>
    let cwd_candidate = PathBuf::from("models").join(model_name);
    if cwd_candidate.join("model.safetensors").exists() {
        return Some(cwd_candidate);
    }

    // 2. <exe>/../../.. (repo root when binary is at target/release/tts-server.exe) -> models/<model_name>
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("models").join(model_name);
            if candidate.join("model.safetensors").exists() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Load a model from a local weights directory or a HuggingFace model ID.
fn load_model(model_path: &str, device: Device) -> Result<Qwen3TTS> {
    tracing::info!("Loading model from: {}", model_path);
    let model = if let Some(local_dir) = resolve_local_model_dir(model_path) {
        if local_dir.as_os_str() != model_path {
            tracing::info!(
                "Resolved '{}' to local directory: {}",
                model_path,
                local_dir.display()
            );
        } else {
            tracing::info!("Loading from local path...");
        }
        let local_str = local_dir.to_string_lossy();
        Qwen3TTS::from_pretrained(&local_str, device)?
    } else {
        tracing::info!("Downloading model from HuggingFace Hub...");
        let paths = ModelPaths::download(Some(model_path))?;
        Qwen3TTS::from_paths(&paths, device)?
    };
    tracing::info!("Model loaded successfully");
    Ok(model)
}
