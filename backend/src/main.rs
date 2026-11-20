//! Pediatric bone age inference API.
//!
//! - `POST /predict` — multipart `image` + `sex` -> bone age estimate.
//! - `GET /health` — readiness + which compute device is in use.
//!
//! Deployment: the free Hugging Face Docker Space binds `0.0.0.0:7860`.
//! If the models cannot be loaded at startup the service still comes up,
//! reports `models_loaded: false`, and keeps retrying the model source in the
//! background — so a transient Hub outage never turns into a dead container.

mod clahe;
mod error;
mod inference;
mod models;

use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{HeaderValue, Method};
use axum::routing::{get, post};
use axum::{Json, Router};
use image::DynamicImage;
use serde::Serialize;
use serde_json::{json, Value};
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing_subscriber::EnvFilter;

use crate::error::AppError;
use crate::models::{ModelConfig, SharedModels};

const MAX_UPLOAD_BYTES: usize = 32 * 1024 * 1024;
const MODEL_RETRY_SECONDS: u64 = 60;

struct AppState {
    env: ort::environment::Environment,
    config: ModelConfig,
    models: RwLock<Option<SharedModels>>,
    load_error: Mutex<Option<String>>,
}

#[derive(Serialize)]
struct PredictResponse {
    bone_age_months: f32,
    bone_age_years: f32,
    hand_bbox_norm: [f32; 4],
    hand_confidence: f32,
    inference_ms: f32,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,tower_http=warn,ort=warn")),
        )
        .init();

    let environment = ort::init()
        .with_name("bone-age-api")
        .with_telemetry(false)
        .build()?;

    let config = ModelConfig::from_env();
    if !config.has_source() {
        tracing::warn!(
            "no model source configured; set MODEL_REPO / MODEL_BASE_URLS or place weights in MODEL_DIR"
        );
    }

    let state = Arc::new(AppState {
        env: environment.clone(),
        config: config.clone(),
        models: RwLock::new(None),
        load_error: Mutex::new(None),
    });

    let initial = models::load(environment.clone(), config.clone()).await;
    match initial {
        Ok(loaded) => {
            if let Ok(mut slot) = state.models.write() {
                *slot = Some(loaded);
            }
        }
        Err(error) => {
            tracing::error!(%error, "initial model load failed; serving degraded health and retrying");
            if let Ok(mut slot) = state.load_error.lock() {
                *slot = Some(error);
            }
            spawn_model_retry(state.clone());
        }
    }

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers(Any);

    let app = Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/predict", post(predict))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(7860);
    let bind = std::env::var("BIND_ADDR").unwrap_or_else(|_| "0.0.0.0".to_owned());
    let address = format!("{bind}:{port}");
    let listener = tokio::net::TcpListener::bind(&address).await?;

    tracing::info!(%address, "bone age API listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

fn spawn_model_retry(state: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(MODEL_RETRY_SECONDS)).await;
            match models::load(state.env.clone(), state.config.clone()).await {
                Ok(loaded) => {
                    if let Ok(mut slot) = state.models.write() {
                        *slot = Some(loaded);
                    }
                    if let Ok(mut slot) = state.load_error.lock() {
                        *slot = None;
                    }
                    tracing::info!("models loaded after retry");
                    break;
                }
                Err(error) => {
                    tracing::warn!(%error, "model retry failed");
                    if let Ok(mut slot) = state.load_error.lock() {
                        *slot = Some(error);
                    }
                }
            }
        }
    });
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

async fn index() -> Json<Value> {
    Json(json!({
        "service": "bone-age-api",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoints": ["GET /health", "POST /predict"],
    }))
}

async fn health(
    State(state): State<Arc<AppState>>,
) -> (
    axum::http::StatusCode,
    [(axum::http::header::HeaderName, HeaderValue); 1],
    Json<Value>,
) {
    let models = state.models.read().ok().and_then(|slot| slot.clone());
    let loaded = models.is_some();
    let device = models
        .as_ref()
        .map(|models| models.device)
        .unwrap_or("none");

    let body = json!({
        "status": if loaded { "ok" } else { "degraded" },
        "models_loaded": loaded,
        "device": device,
    });

    (
        axum::http::StatusCode::OK,
        [(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-store"),
        )],
        Json(body),
    )
}

async fn predict(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<PredictResponse>, AppError> {
    let models = state
        .models
        .read()
        .ok()
        .and_then(|slot| slot.clone())
        .ok_or_else(|| {
            AppError::unavailable("models are not loaded yet; retry in a few seconds")
        })?;

    let mut image_bytes: Option<Vec<u8>> = None;
    let mut sex: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| AppError::bad_request(format!("invalid multipart body: {error}")))?
    {
        match field.name() {
            Some("image") => {
                let bytes = field.bytes().await.map_err(|error| {
                    AppError::bad_request(format!("could not read image: {error}"))
                })?;
                if bytes.is_empty() {
                    return Err(AppError::bad_request("image file is empty"));
                }
                if bytes.len() > MAX_UPLOAD_BYTES {
                    return Err(AppError::bad_request("image exceeds the 32 MB limit"));
                }
                image_bytes = Some(bytes.to_vec());
            }
            Some("sex") => {
                let value = field.text().await.map_err(|error| {
                    AppError::bad_request(format!("could not read sex: {error}"))
                })?;
                if value.len() > 32 {
                    return Err(AppError::bad_request("invalid sex value"));
                }
                sex = Some(value);
            }
            _ => {
                // Unknown fields are drained so the multipart stream stays valid.
                let _ = field.bytes().await;
            }
        }
    }

    let image_bytes = image_bytes.ok_or_else(|| AppError::bad_request("missing 'image' field"))?;
    let sex = sex.ok_or_else(|| AppError::bad_request("missing 'sex' field"))?;
    let male = match sex.trim().to_ascii_lowercase().as_str() {
        "male" | "m" | "boy" => true,
        "female" | "f" | "girl" => false,
        _ => return Err(AppError::bad_request("'sex' must be 'male' or 'female'")),
    };

    let image = decode_image(&image_bytes)?;
    let started = Instant::now();

    let result = tokio::task::spawn_blocking(move || inference::predict(&models, &image, male))
        .await
        .map_err(|error| AppError::internal(format!("inference task failed: {error}")))??;

    let inference_ms = started.elapsed().as_secs_f64() * 1000.0;

    tracing::info!(
        inference_ms,
        confidence = result.hand_confidence,
        width = image_width(&image_bytes),
        "prediction complete"
    );

    Ok(Json(PredictResponse {
        bone_age_months: round2(result.bone_age_months),
        bone_age_years: round2(result.bone_age_months / 12.0),
        hand_bbox_norm: result.hand_bbox_norm.map(round4),
        hand_confidence: round4(result.hand_confidence),
        inference_ms: round2(inference_ms as f32),
    }))
}

fn decode_image(bytes: &[u8]) -> Result<DynamicImage, AppError> {
    let image = image::load_from_memory(bytes).map_err(|_| {
        AppError::bad_request("unsupported or corrupt image (use png, jpg, jpeg or webp)")
    })?;
    if image.width() < 32 || image.height() < 32 {
        return Err(AppError::bad_request(
            "image is too small for hand detection",
        ));
    }
    Ok(image)
}

/// Width is read from the already-decoded payload only for logging; failures
/// just yield 0 and never affect the response.
fn image_width(bytes: &[u8]) -> u32 {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()
        .and_then(|reader| reader.into_dimensions().ok())
        .map(|(width, _)| width)
        .unwrap_or(0)
}

fn round2(value: f32) -> f32 {
    (value * 100.0).round() / 100.0
}

fn round4(value: f32) -> f32 {
    (value * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_is_stable() {
        assert_eq!(round2(134.456), 134.46);
        assert_eq!(round4(0.98234), 0.9823);
    }
}
