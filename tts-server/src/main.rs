mod embedding;
mod routes;
mod server;
mod state;
mod streaming;
mod text_norm;

use std::sync::Arc;

use clap::Parser;
use tokio::signal;
use tracing_appender::rolling;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[derive(Parser)]
#[command(name = "tts-server", about = "Qwen3-TTS inference server")]
struct Args {
    /// Port to listen on.
    #[arg(long, default_value = "5001")]
    port: u16,

    /// Path to model weights directory (local or HuggingFace model ID).
    #[arg(long, default_value = "Qwen/Qwen3-TTS-12Hz-0.6B-Base")]
    model_path: String,

    /// CustomVoice model serving the preset speakers (local path or
    /// HuggingFace model ID). Pass an empty string to disable them.
    #[arg(long, default_value = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")]
    custom_voice_model: String,

    /// Optional VoiceDesign model serving text-described voices (local path or
    /// HuggingFace model ID). Empty string disables `/voice-design` endpoints.
    #[arg(long, default_value = "")]
    voice_design_model: String,

    /// Optional JSON file containing global pronunciation overrides (`{"原词": "同音读法"}`).
    #[arg(long, default_value = "")]
    pronunciations_file: String,

    /// Device to use: auto, cpu, cuda, cuda:N, metal.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Log directory for file output (default: ./logs).
    #[arg(long, default_value = "logs")]
    log_dir: String,

    /// Eagerly load all configured models at startup instead of on-demand lazy loading.
    #[arg(long, default_value_t = false)]
    eager: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // ── Logging: console + rolling file ──
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "tts_server=info,qwen3_tts=info,tower_http=info".into());

    // Rolling daily log file, kept up to 5 days
    let file_appender = rolling::daily(&args.log_dir, "tts-server.log");
    let (non_blocking, _guard) = tracing_appender::non_blocking(file_appender);

    tracing_subscriber::registry()
        .with(filter)
        // Console layer: human-readable with ANSI colors
        .with(
            fmt::layer()
                .with_target(true)
                .with_thread_ids(false)
                .with_ansi(true),
        )
        // File layer: structured, no ANSI escape codes
        .with(
            fmt::layer()
                .with_target(true)
                .with_thread_ids(true)
                .with_ansi(false)
                .with_writer(non_blocking),
        )
        .init();

    tracing::info!("Qwen3-TTS Server starting...");
    tracing::info!(
        model = %args.model_path,
        custom_voice_model = %args.custom_voice_model,
        voice_design_model = %args.voice_design_model,
        device = %args.device,
        port = args.port,
        log_dir = %args.log_dir,
        lazy = !args.eager
    );

    // Load models lazily on first request by default (or eagerly when --eager is set)
    let state = Arc::new(state::AppState::new(
        &args.model_path,
        Some(args.custom_voice_model.as_str()).filter(|p| !p.is_empty()),
        Some(args.voice_design_model.as_str()).filter(|p| !p.is_empty()),
        Some(args.pronunciations_file.as_str()).filter(|p| !p.is_empty()),
        &args.device,
        !args.eager,
    )?);

    // Build router
    let app = server::build_router(state);

    // Start server
    let addr = format!("0.0.0.0:{}", args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("TTS server listening on http://{}", addr);

    // Serve with graceful shutdown
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    tracing::info!("TTS server shut down.");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    tracing::info!("Shutdown signal received, stopping...");
}
