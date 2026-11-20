//! Browser upload client.
//!
//! Endpoint fallback chain (first reachable wins):
//! 1. `localStorage["boneage.backendUrls"]` — runtime override, comma separated.
//! 2. `<meta name="bone-age-backend">` — primary deployment URL (CI-injected).
//! 3. `<meta name="bone-age-backend-fallback">` — mirror / second Space.
//! 4. `http://127.0.0.1:7860` when developing on localhost.
//!
//! Only uploads happen here; the radiograph is never persisted client-side
//! (the File handle stays in memory for the lifetime of the tab).

use js_sys::Uint8Array;
use serde::Deserialize;
use wasm_bindgen::JsCast;
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Document, File, FormData, Request, RequestInit, Response, Url};

#[derive(Debug, Clone, Deserialize)]
pub struct PredictResponse {
    pub bone_age_months: f32,
    pub bone_age_years: f32,
    pub hand_bbox_norm: [f32; 4],
    pub hand_confidence: f32,
    pub inference_ms: f32,
}

#[derive(Debug, Clone)]
pub struct Prediction {
    pub response: PredictResponse,
    pub endpoint: String,
}

const STORAGE_KEY: &str = "boneage.backendUrls";
const PRIMARY_META: &str = "bone-age-backend";
const FALLBACK_META: &str = "bone-age-backend-fallback";
const LOCAL_DEV_ENDPOINT: &str = "http://127.0.0.1:7860";

/// Resolve the ordered list of `/predict` URLs to try.
pub fn endpoints(document: &Document) -> Vec<String> {
    let mut bases: Vec<String> = Vec::new();

    if let Some(storage) =
        web_sys::window().and_then(|window| window.local_storage().ok().flatten())
    {
        if let Ok(Some(raw)) = storage.get_item(STORAGE_KEY) {
            bases.extend(
                raw.split(',')
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(ToOwned::to_owned),
            );
        }
    }

    for name in [PRIMARY_META, FALLBACK_META] {
        if let Ok(Some(element)) = document.query_selector(&format!("meta[name=\"{name}\"]")) {
            if let Some(content) = element.get_attribute("content") {
                let content = content.trim();
                if !content.is_empty() && !content.contains("__") {
                    bases.push(content.to_owned());
                }
            }
        }
    }

    if is_localhost() {
        bases.push(LOCAL_DEV_ENDPOINT.to_owned());
    }

    let mut urls: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for base in bases {
        if let Some(url) = resolve_predict_url(&base) {
            if !seen.contains(&url) {
                seen.push(url.clone());
                urls.push(url);
            }
        }
    }

    // Same-origin reverse proxy (`/api`), useful for self-hosting the Space
    // behind a domain without CORS. It is tried last so a missing proxy only
    // costs one failed request.
    if let Some(url) = resolve_predict_url("/api") {
        if !seen.contains(&url) {
            urls.push(url);
        }
    }

    urls
}

fn resolve_predict_url(base: &str) -> Option<String> {
    let location = web_sys::window()?.location().href().ok()?;
    let parsed = Url::new_with_base(base, &location).ok()?;
    let protocol = parsed.protocol();
    if protocol != "http:" && protocol != "https:" {
        return None;
    }
    let mut href = parsed.href();
    while href.ends_with('/') {
        href.pop();
    }
    if href.ends_with("/predict") {
        Some(href)
    } else {
        Some(format!("{href}/predict"))
    }
}

fn is_localhost() -> bool {
    web_sys::window()
        .and_then(|window| window.location().hostname().ok())
        .map(|host| matches!(host.as_str(), "localhost" | "127.0.0.1" | "[::1]"))
        .unwrap_or(false)
}

/// POST the radiograph to the first endpoint that answers without a
/// transport / server failure.
pub async fn predict(file: &File, sex: &str, endpoints: &[String]) -> Result<Prediction, String> {
    if endpoints.is_empty() {
        return Err(
            "No inference endpoint configured. Set <meta name=\"bone-age-backend\"> or run \
             localStorage.setItem(\"boneage.backendUrls\", \"https://your-space.hf.space\")."
                .to_owned(),
        );
    }

    let mut failures: Vec<String> = Vec::new();

    for endpoint in endpoints {
        match post_predict(file, sex, endpoint).await {
            Ok(response) => {
                return Ok(Prediction {
                    response,
                    endpoint: endpoint.clone(),
                });
            }
            Err(PredictError::Client(message)) => {
                // 4xx means the request itself was bad: retrying other
                // endpoints would not help and would double the wait.
                return Err(message);
            }
            Err(PredictError::Retryable(message)) => {
                failures.push(format!("{endpoint}: {message}"));
            }
        }
    }

    let detail = failures
        .last()
        .cloned()
        .unwrap_or_else(|| "unknown error".to_owned());
    Err(format!(
        "Could not reach the inference API (tried {} endpoint{}).\n{detail}\n\
         The free Space may be waking up — try again in ~30 seconds.",
        failures.len(),
        if failures.len() == 1 { "" } else { "s" }
    ))
}

enum PredictError {
    /// Do not retry: invalid input (400) or a contract error.
    Client(String),
    /// Try the next endpoint: network error, 404, 5xx, 503 cold start.
    Retryable(String),
}

async fn post_predict(
    file: &File,
    sex: &str,
    endpoint: &str,
) -> Result<PredictResponse, PredictError> {
    let form = FormData::new().map_err(|error| PredictError::Retryable(js_error(&error)))?;
    form.append_with_blob("image", file)
        .map_err(|error| PredictError::Retryable(js_error(&error)))?;
    form.append_with_str("sex", sex)
        .map_err(|error| PredictError::Retryable(js_error(&error)))?;

    let init = RequestInit::new();
    init.set_method("POST");
    init.set_body(&form);
    init.set_mode(web_sys::RequestMode::Cors);

    let request = Request::new_with_str_and_init(endpoint, &init)
        .map_err(|error| PredictError::Retryable(js_error(&error)))?;

    let window =
        web_sys::window().ok_or_else(|| PredictError::Retryable("no window".to_owned()))?;
    let response_value = JsFuture::from(window.fetch_with_request(&request))
        .await
        .map_err(|error| PredictError::Retryable(js_error(&error)))?;
    let response: Response = response_value
        .dyn_into()
        .map_err(|error| PredictError::Retryable(js_error(&error)))?;

    let status = response.status();
    let body = JsFuture::from(
        response
            .text()
            .map_err(|error| PredictError::Retryable(js_error(&error)))?,
    )
    .await
    .map_err(|error| PredictError::Retryable(js_error(&error)))?;
    let body = body.as_string().unwrap_or_default();

    if response.ok() && (200..300).contains(&status) {
        if body.is_empty() {
            return Err(PredictError::Retryable("empty response body".to_owned()));
        }
        return serde_json::from_str::<PredictResponse>(&body)
            .map_err(|error| PredictError::Retryable(format!("invalid JSON response: {error}")));
    }

    let message = parse_error(&body, status);
    if (400..500).contains(&status) && status != 404 && status != 429 {
        Err(PredictError::Client(message))
    } else {
        Err(PredictError::Retryable(message))
    }
}

fn parse_error(body: &str, status: u16) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(message) = value.get("error").and_then(|error| error.as_str()) {
            return format!("HTTP {status}: {message}");
        }
    }
    if body.is_empty() {
        format!("HTTP {status}")
    } else {
        format!(
            "HTTP {status}: {}",
            body.chars().take(240).collect::<String>()
        )
    }
}

fn js_error(value: &JsValue) -> String {
    if let Some(text) = value.as_string() {
        return text;
    }
    if let Some(error) = value.dyn_ref::<js_sys::Error>() {
        return String::from(error.message());
    }
    format!("{value:?}")
}

/// Previewing uses the same bytes, so the upload never needs a second read.
#[allow(dead_code)]
pub fn bytes_from_buffer(buffer: &JsValue) -> Vec<u8> {
    Uint8Array::new(buffer).to_vec()
}
