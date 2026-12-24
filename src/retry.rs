//! Shared pre-delta retry execution helpers and pre-delta event gating for `oms-provider-openai`
//! (RFC-0001 §4.4 Slot 1, R9, R13, `CS-37`).
//!
//! All `OpenAI` providers in this crate route streaming turns through
//! [`oms_provider_support::retry::execute_pre_delta_with_retry`], guaranteeing:
//! - Bounded pre-delta retry on transient HTTP status codes (`408`, `424`, `429`, `500`, `502`,
//!   `503`, `504`, `529`, honoring `Retry-After`, `retry-after-ms`, `x-should-retry`, and
//!   zero-quota `429` headers) and transient pre-delta transport errors (`TimedOut`,
//!   `ConnectionLost`).
//! - Bounded pre-delta retry on benign empty completions with zero duplicate `RequestAcknowledged`
//!   or `Completed` events delivered downstream.
//! - Zero retries once any observable assistant output delta (`TextDelta`, `ReasoningDelta`,
//!   `ToolCallArgumentsDelta`, `ToolCallProposed`, or `RefusalDiagnostic`) has been delivered
//!   downstream (`R9`, `R13`).

use std::{collections::BTreeMap, future::Future, time::Duration};

use async_trait::async_trait;
use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::retry::{
    PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy, RetryableHttpOutcome,
    classify_http_response, evaluate_empty_completion_retry, execute_pre_delta_with_retry,
};
use oms_sdk::{CancelSignal, Clock, SdkError};
use tokio::sync::mpsc;

use crate::error::OpenAiError;

/// Upper bound on pre-delta lifecycle events staged before the first observable delta or turn
/// commit (`CS-37`). A turn emits at most a handful of lifecycle events (`RequestAcknowledged`,
/// `UsageUpdate`, `ReplayAttachmentProduced`, `ContinuationUpdated`, `Completed`).
const MAX_STAGED_PRE_DELTA_EVENTS: usize = 64;

/// Async sleep abstraction used between pre-delta retry attempts so production uses
/// `tokio::time::sleep` while deterministic tests can inject instant or recording sleepers.
#[async_trait]
pub trait RetrySleeper: Send + Sync {
    /// Wait for `duration` before the next retry attempt.
    async fn sleep(&self, duration: Duration);
}

/// Default [`RetrySleeper`] backed by [`tokio::time::sleep`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioRetrySleeper;

#[async_trait]
impl RetrySleeper for TokioRetrySleeper {
    async fn sleep(&self, duration: Duration) {
        if !duration.is_zero() {
            tokio::time::sleep(duration).await;
        }
    }
}

/// Event delivery sink that either passes events directly downstream (for standalone parsers) or
/// stages pre-delta lifecycle events until the first observable assistant delta arrives so
/// pre-delta retries and empty-completion retries never emit duplicate lifecycle or `Completed`
/// events downstream.
pub(crate) struct EventGate<'a> {
    downstream: &'a mpsc::Sender<ProviderEvent>,
    stage_pre_delta: bool,
    buffered: Vec<ProviderEvent>,
    emitted_any_delta: bool,
}

impl<'a> EventGate<'a> {
    /// Create a direct pass-through sink used by standalone parser entry points.
    pub(crate) const fn passthrough(downstream: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            downstream,
            stage_pre_delta: false,
            buffered: Vec::new(),
            emitted_any_delta: false,
        }
    }

    /// Create a pre-delta gating sink used by retry-capable provider turns.
    ///
    /// Lifecycle events prior to the first observable assistant delta are held briefly in a
    /// bounded buffer and flushed immediately when the first delta arrives (preserving real-time
    /// streaming) or when the attempt commits.
    pub(crate) const fn pre_delta(downstream: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            downstream,
            stage_pre_delta: true,
            buffered: Vec::new(),
            emitted_any_delta: false,
        }
    }

    /// Returns `true` once any observable assistant output event has been forwarded downstream.
    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    /// Send an event, flushing any staged pre-delta lifecycle events immediately upon the first
    /// observable delta so downstream callers observe live streaming with zero duplication.
    pub(crate) async fn send(&mut self, event: ProviderEvent) -> Result<(), OpenAiError> {
        if self.downstream.is_closed() {
            return Err(OpenAiError::StreamReceiverClosed);
        }

        if !self.stage_pre_delta || self.emitted_any_delta {
            if is_observable_delta(&event) {
                self.emitted_any_delta = true;
            }
            return send_direct(self.downstream, event).await;
        }

        if is_observable_delta(&event) {
            self.emitted_any_delta = true;
            for staged in self.buffered.drain(..) {
                send_direct(self.downstream, staged).await?;
            }
            return send_direct(self.downstream, event).await;
        }

        if self.buffered.len() < MAX_STAGED_PRE_DELTA_EVENTS {
            self.buffered.push(event);
            Ok(())
        } else {
            // Bounded staging cap reached: flush staged events and transition to live pass-through
            // (and mark output as emitted so we never duplicate already-sent events).
            self.emitted_any_delta = true;
            for staged in self.buffered.drain(..) {
                send_direct(self.downstream, staged).await?;
            }
            send_direct(self.downstream, event).await
        }
    }

    /// Consume this gate and return any remaining staged events awaiting final commit.
    pub(crate) fn into_staged(self) -> (bool, Vec<ProviderEvent>) {
        (self.emitted_any_delta, self.buffered)
    }
}

/// Completed attempt payload carrying any remaining staged lifecycle events to flush once the
/// retry executor commits this attempt.
pub(crate) struct PendingTurnCommit {
    pub(crate) result: ProviderTurnResult,
    pub(crate) staged_events: Vec<ProviderEvent>,
}

/// Returns `true` when `event` represents observable assistant output that forbids retrying
/// (`R9`, `R13`).
const fn is_observable_delta(event: &ProviderEvent) -> bool {
    matches!(
        event,
        ProviderEvent::TextDelta { .. }
            | ProviderEvent::ReasoningDelta { .. }
            | ProviderEvent::ToolCallArgumentsDelta { .. }
            | ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::RefusalDiagnostic { .. }
    )
}

async fn send_direct(
    downstream: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), OpenAiError> {
    downstream
        .send(event)
        .await
        .map_err(|_| OpenAiError::StreamReceiverClosed)
}

/// Classify a non-2xx HTTP response using [`classify_http_response`] into a
/// [`PreDeltaAttemptOutcome`].
pub(crate) fn classify_http_error_outcome<T>(
    status: u16,
    headers: &BTreeMap<String, String>,
    error: OpenAiError,
    now_unix_ms: u64,
    policy: &RetryPolicy,
) -> PreDeltaAttemptOutcome<T, OpenAiError> {
    match classify_http_response(status, headers, now_unix_ms, policy) {
        RetryableHttpOutcome::Retryable { retry_after, .. } => {
            PreDeltaAttemptOutcome::RetryableError {
                error,
                emitted_any_delta: false,
                retry_after,
            }
        }
        RetryableHttpOutcome::Success | RetryableHttpOutcome::NonRetryable { .. } => {
            PreDeltaAttemptOutcome::FatalError(error)
        }
    }
}

/// Classify a transport or stream-parsing error into a [`PreDeltaAttemptOutcome`].
///
/// Transient transport errors (`SdkError::TimedOut`, `SdkError::ConnectionLost`) are marked
/// retryable **only** when `emitted_any_delta` is `false`; all semantic, auth, cancellation,
/// correlation, and post-delta failures fail immediately without retrying.
pub(crate) fn classify_attempt_error<T>(
    error: OpenAiError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<T, OpenAiError> {
    let is_transient_transport = matches!(
        error,
        OpenAiError::Broker(SdkError::TimedOut(_) | SdkError::ConnectionLost(_))
    );
    if is_transient_transport && !emitted_any_delta {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta: false,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

/// Classify a parsed turn result into [`PreDeltaAttemptOutcome::Completed`] or
/// [`PreDeltaAttemptOutcome::EmptyCompletion`] using [`evaluate_empty_completion_retry`].
pub(crate) fn classify_turn_completion(
    result: ProviderTurnResult,
    gate: EventGate<'_>,
    policy: &RetryPolicy,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
    let (emitted_any_delta, staged_events) = gate.into_staged();
    let is_benign_empty =
        evaluate_empty_completion_retry(&result, emitted_any_delta, 0, Duration::ZERO, policy, 1.0)
            .should_retry();
    let commit = PendingTurnCommit {
        result,
        staged_events,
    };
    if is_benign_empty {
        PreDeltaAttemptOutcome::EmptyCompletion {
            result: commit,
            emitted_any_delta,
        }
    } else {
        PreDeltaAttemptOutcome::Completed(commit)
    }
}

/// Run a streaming provider turn under [`execute_pre_delta_with_retry`] and flush any staged
/// lifecycle events once the final attempt commits.
pub(crate) async fn run_pre_delta_turn<F, Fut>(
    policy: &RetryPolicy,
    cancel: &CancelSignal,
    clock: &dyn Clock,
    sleeper: &dyn RetrySleeper,
    event_tx: &mpsc::Sender<ProviderEvent>,
    attempt: F,
) -> Result<ProviderTurnResult, OpenAiError>
where
    F: FnMut(u32) -> Fut,
    Fut: Future<Output = PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError>>,
{
    let commit =
        execute_pre_delta_with_retry(policy, cancel, clock, |delay| sleeper.sleep(delay), attempt)
            .await
            .map_err(map_retry_error)?;

    for staged in commit.staged_events {
        send_direct(event_tx, staged).await?;
    }
    Ok(commit.result)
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
