//! Typed HTTP errors. No request handler is allowed to panic.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// Every failure path in the API funnels through this enum so that clients
/// always receive `{"error": "<message>"}` instead of a panic or an HTML page.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    /// Invalid upload, missing/invalid `sex`, or an out-of-distribution image.
    #[error("{0}")]
    BadRequest(String),

    /// Models are still loading (or failed to load) — the caller may retry.
    #[error("{0}")]
    ServiceUnavailable(String),

    /// ONNX Runtime / preprocessing failure. Details are logged, not leaked.
    #[error("inference failed")]
    Internal(String),
}

impl AppError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::BadRequest(message.into())
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::Internal(message.into())
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::ServiceUnavailable(message.into())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, message) = match &self {
            AppError::BadRequest(message) => (StatusCode::BAD_REQUEST, message.clone()),
            AppError::ServiceUnavailable(message) => {
                (StatusCode::SERVICE_UNAVAILABLE, message.clone())
            }
            AppError::Internal(detail) => {
                // Internal details stay in server logs; never in the response.
                tracing::error!(error = %detail, "internal inference error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "inference failed".to_owned(),
                )
            }
        };

        (status, Json(json!({ "error": message }))).into_response()
    }
}
