//! Model bootstrap with a strict fallback chain:
//!
//! 1. Local `.onnx` files (`MODEL_DIR`, read-only, used for development).
//! 2. Explicit base URLs (`MODEL_BASE_URLS`).
//! 3. Hugging Face Model Hub primary repo (`MODEL_REPO`).
//! 4. Hugging Face mirror repo (`MODEL_MIRROR_REPO`) — survives a broken/moved
//!    primary repository without redeploying.
//!
//! Execution providers fall back too: a GPU build first attempts CUDA /
//! DirectML / CoreML and transparently reverts to the CPU provider if the
//! driver or provider is unavailable.
//!
//! Weights are loaded straight from RAM via `commit_from_memory`; nothing is
//! written to disk and no patient data is ever involved.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ort::environment::Environment;
#[cfg(any(feature = "cuda", feature = "directml", feature = "coreml"))]
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;

pub const STAGE1_FILE: &str = "yolo26n_hand.onnx";
pub const STAGE2_FILE: &str = "bone_age_convnext.onnx";

/// Runtime configuration, all optional except a model source.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_dir: PathBuf,
    pub base_urls: Vec<String>,
    pub primary_repo: Option<String>,
    pub mirror_repo: Option<String>,
    pub intra_threads: usize,
    pub allow_local: bool,
}

impl ModelConfig {
    pub fn from_env() -> Self {
        let model_dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "../ml".to_owned());

        let base_urls = std::env::var("MODEL_BASE_URLS")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim_end_matches('/').to_owned())
                    .collect()
            })
            .unwrap_or_default();

        let primary_repo = std::env::var("MODEL_REPO")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let mirror_repo = std::env::var("MODEL_MIRROR_REPO")
            .ok()
            .filter(|s| !s.trim().is_empty());

        let intra_threads = std::env::var("ORT_INTRA_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(2)
            });

        let allow_local = std::env::var("MODEL_ALLOW_LOCAL")
            .map(|value| {
                !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no"
                )
            })
            .unwrap_or(true);

        Self {
            model_dir: PathBuf::from(model_dir),
            base_urls,
            primary_repo,
            mirror_repo,
            intra_threads,
            allow_local,
        }
    }

    fn local_path(&self, file: &str) -> PathBuf {
        self.model_dir.join(file)
    }

    fn remote_urls(&self, file: &str) -> Vec<String> {
        let mut urls = Vec::new();
        for base in &self.base_urls {
            urls.push(format!("{base}/{file}"));
        }
        if let Some(repo) = &self.primary_repo {
            urls.push(format!("https://huggingface.co/{repo}/resolve/main/{file}"));
        }
        if let Some(repo) = &self.mirror_repo {
            urls.push(format!("https://huggingface.co/{repo}/resolve/main/{file}"));
        }
        urls
    }

    pub fn has_source(&self) -> bool {
        self.allow_local || !self.remote_urls(STAGE1_FILE).is_empty()
    }
}

/// Both ONNX sessions plus the provider that was actually used.
pub struct Models {
    pub stage1: std::sync::Mutex<Session>,
    pub stage2: std::sync::Mutex<Session>,
    pub device: &'static str,
}

pub type SharedModels = Arc<Models>;

/// Load both models, trying local files then every configured remote source.
pub async fn load(env: Environment, config: ModelConfig) -> Result<SharedModels, String> {
    let client = reqwest::Client::builder()
        .user_agent(concat!("bone-age-api/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|error| format!("failed to build HTTP client: {error}"))?;

    let stage1_bytes = load_bytes(&client, &config, STAGE1_FILE).await?;
    let stage2_bytes = load_bytes(&client, &config, STAGE2_FILE).await?;

    let threads = config.intra_threads.max(1);
    let (stage1, stage1_device) = tokio::task::spawn_blocking({
        let env = env.clone();
        let bytes = stage1_bytes;
        move || create_session(&env, &bytes, threads)
    })
    .await
    .map_err(|error| format!("stage 1 load task failed: {error}"))??;

    let (stage2, stage2_device) = tokio::task::spawn_blocking({
        let env = env.clone();
        let bytes = stage2_bytes;
        move || create_session(&env, &bytes, threads)
    })
    .await
    .map_err(|error| format!("stage 2 load task failed: {error}"))??;

    // Report the provider that actually committed. A GPU build that fell back
    // on one stage reports "mixed" instead of claiming GPU.
    let device = if stage1_device == stage2_device {
        stage1_device
    } else {
        "mixed (per-stage fallback)"
    };

    tracing::info!(device, "models loaded");

    Ok(Arc::new(Models {
        stage1: std::sync::Mutex::new(stage1),
        stage2: std::sync::Mutex::new(stage2),
        device,
    }))
}

async fn load_bytes(
    client: &reqwest::Client,
    config: &ModelConfig,
    file: &str,
) -> Result<Vec<u8>, String> {
    if config.allow_local {
        let path = config.local_path(file);
        if path.is_file() {
            match tokio::fs::read(&path).await {
                Ok(bytes) if !bytes.is_empty() => {
                    tracing::info!(path = %path.display(), bytes = bytes.len(), "loaded local model");
                    return Ok(bytes);
                }
                Ok(_) => {
                    tracing::warn!(path = %path.display(), "local model is empty, trying remote sources")
                }
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "could not read local model")
                }
            }
        }
    }

    let urls = config.remote_urls(file);
    if urls.is_empty() {
        return Err(format!(
            "{file}: no model source configured (set MODEL_REPO, MODEL_BASE_URLS, or place the file in MODEL_DIR)"
        ));
    }

    let mut last_error = String::new();
    for url in urls {
        for attempt in 1..=3u32 {
            match client.get(&url).send().await {
                Ok(response) if response.status().is_success() => match response.bytes().await {
                    Ok(bytes) if !bytes.is_empty() => {
                        tracing::info!(url = %redact(&url), bytes = bytes.len(), "downloaded model");
                        return Ok(bytes.to_vec());
                    }
                    Ok(_) => last_error = format!("{url}: empty response body"),
                    Err(error) => last_error = format!("{url}: {error}"),
                },
                Ok(response) => {
                    last_error = format!("{url}: HTTP {}", response.status());
                }
                Err(error) => {
                    last_error = format!("{url}: {error}");
                }
            }
            tracing::warn!(source = %redact(&url), attempt, error = %last_error, "model download attempt failed");
            tokio::time::sleep(Duration::from_millis(500 * u64::from(attempt))).await;
        }
    }

    Err(format!(
        "{file}: all model sources failed; last error: {last_error}"
    ))
}

/// Strip query strings before logging a URL.
fn redact(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

#[cfg(any(feature = "cuda", feature = "directml", feature = "coreml"))]
fn gpu_providers() -> Vec<ExecutionProviderDispatch> {
    let mut providers: Vec<ExecutionProviderDispatch> = Vec::new();
    #[cfg(feature = "cuda")]
    providers.push(ort::ep::CUDA::default().build());
    #[cfg(feature = "directml")]
    providers.push(ort::ep::DirectML::default().build());
    #[cfg(feature = "coreml")]
    providers.push(ort::ep::CoreML::default().build());
    providers
}

/// Build a session, attempting GPU providers first and always falling back to
/// the CPU provider. Errors are returned as strings so they can be logged and
/// retried by the caller. The second tuple field is the provider that actually
/// committed.
fn create_session(
    env: &Environment,
    bytes: &[u8],
    threads: usize,
) -> Result<(Session, &'static str), String> {
    #[cfg(any(feature = "cuda", feature = "directml", feature = "coreml"))]
    {
        let providers = gpu_providers();
        if !providers.is_empty() {
            let attempt = (|| -> Result<Session, String> {
                let builder = Session::builder(env).map_err(|error| error.to_string())?;
                let builder = builder
                    .with_intra_threads(threads)
                    .map_err(|error| error.to_string())?;
                let mut builder = builder
                    .with_execution_providers(&providers)
                    .map_err(|error| error.to_string())?;
                builder
                    .commit_from_memory(bytes)
                    .map_err(|error| error.to_string())
            })();

            match attempt {
                Ok(session) => {
                    let device = gpu_device_label();
                    tracing::info!(device, "model committed with GPU execution provider");
                    return Ok((session, device));
                }
                Err(error) => {
                    tracing::warn!(%error, "GPU execution provider unavailable, falling back to CPU");
                }
            }
        }
    }

    let builder = Session::builder(env).map_err(|error| error.to_string())?;
    let mut builder = builder
        .with_intra_threads(threads)
        .map_err(|error| error.to_string())?;
    let session = builder
        .commit_from_memory(bytes)
        .map_err(|error| error.to_string())?;
    Ok((session, "cpu"))
}

#[cfg(any(feature = "cuda", feature = "directml", feature = "coreml"))]
fn gpu_device_label() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        return "cuda";
    }
    #[cfg(all(feature = "directml", not(feature = "cuda")))]
    {
        return "directml";
    }
    #[cfg(all(feature = "coreml", not(feature = "cuda"), not(feature = "directml")))]
    {
        return "coreml";
    }
    #[allow(unreachable_code)]
    "cpu"
}
