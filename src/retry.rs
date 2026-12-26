//! Pre-delta retry and event-gating adapters for `oms-provider-openai` built directly on the
//! shared [`oms_provider_support::retry`] implementation (`CS-85`, RFC-0001 §4.4 Slot 1, R9, R13).

use std::{collections::BTreeMap, future::Future};

use oms_contracts::{
    ConnectionEpoch, HttpBrokerRequest, ModelRequestOptions, ProviderEvent, ProviderRequestPlan,
    ProviderTurnResult,
};
pub(crate) use oms_provider_support::retry::{
    EventGate, PendingTurnCommit, TurnAckTracker, classify_turn_completion,
};
pub use oms_provider_support::retry::{RetrySleeper, TokioRetrySleeper};
use oms_provider_support::{
    JsonErrorFormat, ResponseBody,
    retry::{
        PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy, RetryableHttpOutcome,
        classify_http_response, is_retryable_sdk_error,
        run_pre_delta_turn as run_shared_pre_delta_turn,
    },
};
use oms_sdk::{CancelSignal, Clock, HttpCredentialBroker, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::EpochSnapshot,
    error::{OpenAiError, is_openai_context_overflow},
};

/// The values that all requests of one turn share.
pub(crate) struct Turn<'a> {
    pub(crate) plan: &'a ProviderRequestPlan,
    pub(crate) request_options: &'a ModelRequestOptions,
    pub(crate) connection_epoch: ConnectionEpoch,
    pub(crate) epochs: EpochSnapshot,
    pub(crate) event_tx: &'a mpsc::Sender<ProviderEvent>,
}

/// Classify a non-2xx HTTP response using [`classify_http_response`] into a
/// [`PreDeltaAttemptOutcome`] carrying the structured [`OpenAiError::HttpStatus`].
///
/// A context overflow and an exhausted quota are final, whatever the status and the headers say.
pub(crate) fn classify_http_error_outcome<T>(
    status: u16,
    headers: &BTreeMap<String, String>,
    provider_code: Option<String>,
    body_excerpt: String,
    now_unix_ms: u64,
) -> PreDeltaAttemptOutcome<T, OpenAiError> {
    let is_final = provider_code.as_deref() == Some("insufficient_quota")
        || is_openai_context_overflow(Some(status), provider_code.as_deref(), &body_excerpt);
    match classify_http_response(status, headers, now_unix_ms) {
        RetryableHttpOutcome::Retryable { retry_after, .. } if !is_final => {
            PreDeltaAttemptOutcome::RetryableError {
                error: OpenAiError::HttpStatus {
                    status,
                    provider_code,
                    body_excerpt,
                    retryable: true,
                    retry_after,
                },
                emitted_any_delta: false,
                retry_after,
            }
        }
        RetryableHttpOutcome::Retryable { .. }
        | RetryableHttpOutcome::Success
        | RetryableHttpOutcome::NonRetryable { .. } => {
            PreDeltaAttemptOutcome::FatalError(OpenAiError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                retryable: false,
                retry_after: None,
            })
        }
    }
}

/// Execute one brokered HTTP request and apply the provider's common transport, body-reading, and
/// status classification path. Successful responses retain their streaming body for the caller.
pub(crate) async fn send_and_classify_http<T>(
    broker: &dyn HttpCredentialBroker,
    request: HttpBrokerRequest,
    error_format: &JsonErrorFormat,
    now_unix_ms: u64,
    record_response: impl FnOnce(&BTreeMap<String, String>, u16),
) -> Result<ResponseBody, PreDeltaAttemptOutcome<T, OpenAiError>> {
    let response = broker
        .execute_http_stream(request)
        .await
        .map_err(|error| classify_pre_response_error::<T>(error))?;
    let status = response.status;
    record_response(&response.headers, status);
    if (200..300).contains(&status) {
        return Ok(ResponseBody::new(response));
    }
    let headers = response.headers.clone();
    let body = ResponseBody::new(response);
    let (provider_code, body_excerpt) = error_format.read_http_error(&body.read_error_body().await);
    Err(classify_http_error_outcome(
        status,
        &headers,
        provider_code,
        body_excerpt,
        now_unix_ms,
    ))
}

/// Classify a pre-response transport error into a [`PreDeltaAttemptOutcome`] using the shared
/// [`is_retryable_sdk_error`] policy (`CS-85`).
///
/// Only pre-response connection drops (never timeouts, cancellations, auth/epoch denials, or
/// post-200 stream errors) are marked retryable.
pub(crate) fn classify_pre_response_error<T>(
    sdk_err: SdkError,
) -> PreDeltaAttemptOutcome<T, OpenAiError> {
    let retryable = is_retryable_sdk_error(&sdk_err);
    let error = OpenAiError::Broker(sdk_err);
    if retryable {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta: false,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

/// Run a streaming provider turn under the shared [`oms_provider_support::retry::run_pre_delta_turn`]
/// executor with cross-attempt acknowledgement deduplication and receiver-close-aware backoff.
pub(crate) async fn run_pre_delta_turn<F, Fut>(
    policy: &RetryPolicy,
    cancel: &CancelSignal,
    clock: &dyn Clock,
    sleeper: &dyn RetrySleeper,
    event_tx: &mpsc::Sender<ProviderEvent>,
    attempt: F,
) -> Result<ProviderTurnResult, OpenAiError>
where
    F: FnMut(u32, TurnAckTracker) -> Fut,
    Fut: Future<Output = PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError>>,
{
    run_shared_pre_delta_turn(
        policy,
        cancel,
        clock,
        sleeper,
        event_tx,
        map_retry_error,
        OpenAiError::from,
        attempt,
    )
    .await
}

/// Map a [`PreDeltaRetryError`] into [`OpenAiError`].
pub(crate) fn map_retry_error(error: PreDeltaRetryError<OpenAiError>) -> OpenAiError {
    match error {
        PreDeltaRetryError::Cancelled => {
            OpenAiError::Broker(SdkError::Cancelled("provider retry cancelled".to_owned()))
        }
        PreDeltaRetryError::Attempt(inner) => inner,
    }
}
