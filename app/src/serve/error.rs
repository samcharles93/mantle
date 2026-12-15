//! HTTP error types and OpenAI-compatible JSON error envelopes.

use axum::Json;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// Structured API error rendered as `{"error": {"type", "code", "message"}}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ApiError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
    pub retry_after: Option<u64>,
}

#[derive(Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    #[serde(rename = "type")]
    error_type: &'a str,
    code: &'a str,
    message: &'a str,
}

impl ApiError {
    pub(crate) fn invalid_request(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code,
            message: message.into(),
            retry_after: None,
        }
    }

    pub(crate) fn context_length_exceeded(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "context_length_exceeded",
            message: message.into(),
            retry_after: None,
        }
    }

    pub(crate) fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "invalid_request_error",
            code,
            message: message.into(),
            retry_after: None,
        }
    }

    pub(crate) fn rate_limited(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            error_type: "rate_limit_error",
            code: "server_busy",
            message: message.into(),
            retry_after: Some(1),
        }
    }

    pub(crate) fn service_unavailable(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code,
            message: message.into(),
            retry_after: None,
        }
    }

    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error_type: "server_error",
            code: "internal_error",
            message: message.into(),
            retry_after: None,
        }
    }

    /// Maps an engine execution error string to an HTTP error, preserving
    /// `context_length_exceeded` on `400`.
    pub(crate) fn from_engine_error(message: impl Into<String>) -> Self {
        let message = message.into();
        let lower = message.to_ascii_lowercase();
        if lower.contains("context full") || lower.contains("context length exceeded") {
            Self::context_length_exceeded(message)
        } else if lower.contains("no audio tower")
            || lower.contains("audio tower declared")
            || lower.contains("cannot take images, video or audio")
        {
            Self::invalid_request("unsupported_media", message)
        } else if lower.starts_with("audio clip ") || lower.contains("audio placeholder(s)") {
            Self::invalid_request("invalid_audio", message)
        } else {
            Self::internal(message)
        }
    }

    /// Maps a model loading or VRAM allocation failure to `503`.
    pub(crate) fn from_load_error(message: impl Into<String>) -> Self {
        Self::service_unavailable("model_load_failed", message)
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.code, self.status, self.message)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorEnvelope {
            error: ErrorBody {
                error_type: self.error_type,
                code: self.code,
                message: &self.message,
            },
        };
        let mut response = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            response.headers_mut().insert(header::RETRY_AFTER, val);
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(fut)
    }

    async fn read_json(resp: Response) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        (status, headers, json)
    }

    #[test]
    fn rate_limited_sets_retry_after_and_envelope() {
        block_on(async {
            let err = ApiError::rate_limited("queue full");
            let (status, headers, json) = read_json(err.into_response()).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                headers
                    .get(header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()),
                Some("1")
            );
            assert_eq!(json["error"]["type"], "rate_limit_error");
            assert_eq!(json["error"]["code"], "server_busy");
            assert_eq!(json["error"]["message"], "queue full");
        });
    }

    #[test]
    fn engine_context_errors_map_to_400_context_length_exceeded() {
        block_on(async {
            let err = ApiError::from_engine_error(
                "context full: the conversation is 5120 tokens and the limit is 4096",
            );
            let (status, _, json) = read_json(err.into_response()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(json["error"]["type"], "invalid_request_error");
            assert_eq!(json["error"]["code"], "context_length_exceeded");
            assert!(
                json["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("5120 tokens")
            );
        });
    }

    #[test]
    fn not_found_and_service_unavailable_envelopes() {
        block_on(async {
            let (status, _, json) =
                read_json(ApiError::not_found("model_not_found", "no such model").into_response())
                    .await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            assert_eq!(json["error"]["code"], "model_not_found");

            let (status, _, json) =
                read_json(ApiError::from_load_error("out of memory").into_response()).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(json["error"]["type"], "server_error");
            assert_eq!(json["error"]["code"], "model_load_failed");
        });
    }
}
