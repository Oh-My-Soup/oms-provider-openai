//! Integration tests for pre-delta transient HTTP and empty-completion retry,
//! post-delta non-retry (`R9`/`R13`), multimodal `ImageRef` resolution & wire encoding for both
//! `OpenAI` Responses and Chat Completions, and `Provider::stream_turn_with_options` honoring
//! `ServiceTier`, `CacheRetention`, and `SamplingParams`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ConnectionEpoch, ContentBlock, ContentDigest, Continuation, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LogicalCallId, MessageRole, ModelRequestOptions, ModuleId, PolicyEpoch,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ReplayAttachment, ReplayMode, RunId, SamplingParams,
    SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, ChatCompletionsCompat, Clock, CodexCompactionOptions, CodexResponsesConfig,
    CodexResponsesProvider, DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT,
    DEFAULT_OPENAI_RESPONSES_ENDPOINT, EncodeOptions, EncodedResponsesRequest, EpochProvider,
    EpochSnapshot, FallbackReason, FixedClock, ImageDetail, ImageEncodeError, ImagePayloadLookup,
    ImagePayloadResolver, InMemoryImagePayloadResolver, InMemoryReplayPayloadStore, MaxTokensField,
    ModelProvider, OpenAiChatCompletionsConfig, OpenAiChatCompletionsProvider, OpenAiError,
    OpenAiResponsesConfig, OpenAiResponsesProvider, PROVIDER_MODULE_ID, RequestReplayStrategy,
    ResponsesCompactionOptions, RetryPolicy, RetrySleeper, SignedReasoningPayload,
    compute_projection_digest, encode_chat_completions_request_with_options,
    encode_codex_responses_request_with_options, encode_responses_request_with_options,
    map_openai_cache_retention, map_openai_cache_retention_for_model, map_openai_service_tier,
};
use oms_provider_support::store_verified_payload;
use oms_sdk::{CancelSignal, HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type StreamChunk = Result<Vec<u8>, SdkError>;

struct RecordingSleeper {
    clock: Arc<FixedClock>,
    delays: Mutex<Vec<Duration>>,
}

impl RecordingSleeper {
    fn new(clock: Arc<FixedClock>) -> Self {
        Self {
            clock,
            delays: Mutex::new(Vec::new()),
        }
    }

    fn recorded(&self) -> Vec<Duration> {
        self.delays.lock().unwrap().clone()
    }
}

#[async_trait]
impl RetrySleeper for RecordingSleeper {
    async fn sleep(&self, duration: Duration) {
        self.delays.lock().unwrap().push(duration);
        self.clock
            .advance_ms(u64::try_from(duration.as_millis()).unwrap_or(0));
    }
}

struct PendingCancelSleeper {
    cancel_tx: tokio::sync::watch::Sender<bool>,
}

#[async_trait]
impl RetrySleeper for PendingCancelSleeper {
    async fn sleep(&self, _duration: Duration) {
        self.cancel_tx.send(true).unwrap();
        std::future::pending::<()>().await;
    }
}

enum QueuedStreamOutcome {
    Response {
        status: u16,
        headers: BTreeMap<String, String>,
        chunks: Vec<StreamChunk>,
    },
    Error(SdkError),
}

struct StreamingMockBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    outcomes: Mutex<VecDeque<QueuedStreamOutcome>>,
}

impl StreamingMockBroker {
    fn new(outcomes: Vec<QueuedStreamOutcome>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            outcomes: Mutex::new(outcomes.into()),
        }
    }

    fn captured_requests(&self) -> Vec<HttpBrokerRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn captured_bodies(&self) -> Vec<Value> {
        self.captured_requests()
            .into_iter()
            .map(|req| serde_json::from_slice(&req.body).unwrap())
            .collect()
    }
}

#[async_trait]
impl HttpCredentialBroker for StreamingMockBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "streaming provider must use execute_http_stream".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        let outcome = self
            .outcomes
            .lock()
            .unwrap()
            .pop_front()
            .expect("StreamingMockBroker ran out of queued responses");
        match outcome {
            QueuedStreamOutcome::Error(sdk_err) => Err(sdk_err),
            QueuedStreamOutcome::Response {
                status,
                headers,
                chunks,
            } => {
                let (tx, rx) = mpsc::channel(chunks.len().max(1));
                for chunk in chunks {
                    tx.try_send(chunk).unwrap();
                }
                Ok(HttpBrokerStreamResponse {
                    status,
                    headers,
                    final_url,
                    redirect_count: 0,
                    chunks: rx,
                })
            }
        }
    }
}

fn sse_response(body: &str) -> QueuedStreamOutcome {
    QueuedStreamOutcome::Response {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        chunks: vec![Ok(body.as_bytes().to_vec())],
    }
}

fn error_response(
    status: u16,
    headers: BTreeMap<String, String>,
    body: &str,
) -> QueuedStreamOutcome {
    let mut merged = BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
    merged.extend(headers);
    QueuedStreamOutcome::Response {
        status,
        headers: merged,
        chunks: vec![Ok(body.as_bytes().to_vec())],
    }
}

fn responses_config() -> OpenAiResponsesConfig {
    OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-primary").unwrap(),
        SecretHandleId::new("openai-api-key-handle").unwrap(),
    )
    .with_max_output_tokens(1024)
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(4)
            .with_base_delay(Duration::from_millis(200))
            .with_max_delay(Duration::from_secs(5))
            .with_max_total_wait(Duration::from_secs(20))
            .with_empty_completion_retries(2),
    )
}

fn chat_config() -> OpenAiChatCompletionsConfig {
    OpenAiChatCompletionsConfig::new(
        DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT,
        "gpt-4.1",
        ProviderAccountAffinity::new("acct-primary").unwrap(),
        SecretHandleId::new("openai-api-key-handle").unwrap(),
    )
    .with_max_output_tokens(1024)
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(4)
            .with_base_delay(Duration::from_millis(200))
            .with_max_delay(Duration::from_secs(5))
            .with_max_total_wait(Duration::from_secs(20))
            .with_empty_completion_retries(2),
    )
}

fn sample_message(
    entry_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn sample_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("cache-key-retry-options").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan-retry-options"),
    }
}

fn simple_user_plan() -> ProviderRequestPlan {
    sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Hello!".to_owned(),
        }],
    )])
}

fn responses_text_sse(response_id: &str, text: &str) -> String {
    format!(
        "event: response.created\n\
data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"{response_id}\",\"status\":\"in_progress\"}}}}\n\n\
event: response.output_text.delta\n\
data: {{\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"{text}\"}}\n\n\
event: response.completed\n\
data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{response_id}\",\"status\":\"completed\",\"usage\":{{\"input_tokens\":10,\"output_tokens\":4}}}}}}\n\n"
    )
}

fn responses_empty_sse(response_id: &str) -> String {
    format!(
        "event: response.created\n\
data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"{response_id}\",\"status\":\"in_progress\"}}}}\n\n\
event: response.completed\n\
data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{response_id}\",\"status\":\"completed\",\"output\":[],\"usage\":{{\"input_tokens\":10,\"output_tokens\":0}}}}}}\n\n"
    )
}

fn chat_text_sse(response_id: &str, text: &str) -> String {
    format!(
        "data: {{\"id\":\"{response_id}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n\
data: {{\"id\":\"{response_id}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":5}}}}\n\n\
data: [DONE]\n\n"
    )
}

fn chat_empty_sse(response_id: &str) -> String {
    format!(
        "data: {{\"id\":\"{response_id}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":0}}}}\n\n\
data: [DONE]\n\n"
    )
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// Pre-Delta Retry & Empty-Completion Retry (Responses + Chat Completions)
// ============================================================================

#[tokio::test]
async fn responses_retries_pre_delta_transient_http_and_honors_retry_after() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            429,
            BTreeMap::from([("retry-after-ms".to_owned(), "1250".to_owned())]),
            r#"{"error":{"code":"rate_limit_exceeded","message":"Slow down"}}"#,
        ),
        error_response(
            503,
            BTreeMap::new(),
            r#"{"error":{"code":"server_error","message":"Temporarily overloaded"}}"#,
        ),
        sse_response(&responses_text_sse("resp_recovered", "Recovered cleanly")),
    ]));

    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(sleeper.clone());

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(broker.captured_requests().len(), 3);
    assert_eq!(result.response_id.as_deref(), Some("resp_recovered"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered cleanly".to_owned()
        }]
    );

    let delays = sleeper.recorded();
    assert_eq!(delays.len(), 2);
    assert_eq!(delays[0], Duration::from_millis(1_250));
    assert!(delays[1] >= Duration::from_millis(300) && delays[1] <= Duration::from_millis(400));

    let ack_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);
}

#[tokio::test]
async fn responses_respects_should_retry_false_and_zero_quota_rate_limit() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));

    let no_retry_broker = Arc::new(StreamingMockBroker::new(vec![error_response(
        503,
        BTreeMap::from([("X-Should-Retry".to_owned(), "false".to_owned())]),
        r#"{"error":{"message":"Do not retry"}}"#,
    )]));
    let provider = OpenAiResponsesProvider::new(responses_config(), no_retry_broker.clone())
        .unwrap()
        .with_clock(clock.clone())
        .with_retry_sleeper(sleeper.clone());
    let (tx, _rx) = mpsc::channel(8);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("x-should-retry: false must stop immediately");
    assert!(matches!(err, OpenAiError::HttpStatus { status: 503, .. }));
    assert_eq!(no_retry_broker.captured_requests().len(), 1);
    assert_eq!(sleeper.recorded(), Vec::<Duration>::new());

    let zero_quota_broker = Arc::new(StreamingMockBroker::new(vec![error_response(
        429,
        BTreeMap::from([("x-ratelimit-limit-requests".to_owned(), "0".to_owned())]),
        r#"{"error":{"message":"Quota exhausted"}}"#,
    )]));
    let provider_quota =
        OpenAiResponsesProvider::new(responses_config(), zero_quota_broker.clone())
            .unwrap()
            .with_clock(clock)
            .with_retry_sleeper(sleeper.clone());
    let (tx_quota, _rx_quota) = mpsc::channel(8);
    let err_quota = provider_quota
        .stream_turn_typed(simple_user_plan(), tx_quota)
        .await
        .expect_err("zero-quota 429 must not retry");
    assert!(matches!(
        err_quota,
        OpenAiError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(zero_quota_broker.captured_requests().len(), 1);
    assert_eq!(sleeper.recorded(), Vec::<Duration>::new());
}

#[tokio::test]
async fn responses_retries_benign_empty_completion_without_duplicate_lifecycle_events() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(&responses_empty_sse("resp_empty_attempt")),
        sse_response(&responses_text_sse("resp_real_attempt", "Visible answer")),
    ]));

    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(sleeper.clone());

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(broker.captured_requests().len(), 2);
    assert_eq!(sleeper.recorded().len(), 1);
    assert_eq!(result.response_id.as_deref(), Some("resp_real_attempt"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible answer".to_owned()
        }]
    );

    // First attempt acknowledges the turn promptly; retries deduplicate RequestAcknowledged,
    // and only the committed attempt emits Completed.
    let acks: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => response_id.clone(),
            _ => None,
        })
        .collect();
    assert_eq!(acks, vec!["resp_empty_attempt".to_owned()]);
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(completed_count, 1);
}

#[tokio::test]
async fn responses_never_retries_after_first_text_delta_is_emitted() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let partial_delta = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_midstream\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Partial\"}\n\n"
    );
    let broker = Arc::new(StreamingMockBroker::new(vec![
        QueuedStreamOutcome::Response {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            chunks: vec![
                Ok(partial_delta.as_bytes().to_vec()),
                Err(SdkError::connection_lost("upstream TCP reset mid-stream")),
            ],
        },
        // Must NEVER be consumed!
        sse_response(&responses_text_sse("resp_should_not_run", "Never sent")),
    ]));

    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(sleeper.clone());

    let (tx, rx) = mpsc::channel(32);
    let error = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("mid-stream connection drop after TextDelta must fail without retry");
    let events = drain_events(rx).await;

    assert!(matches!(
        error,
        OpenAiError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(
        broker.captured_requests().len(),
        1,
        "post-delta failure must never replay the request"
    );
    assert_eq!(sleeper.recorded(), Vec::<Duration>::new());
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Partial"
    )));
}

#[tokio::test]
async fn responses_cancels_retry_cleanly_during_backoff_sleep() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let (cancel_tx, cancel_signal) = CancelSignal::channel();
    let broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            503,
            BTreeMap::new(),
            r#"{"error":{"message":"overloaded"}}"#,
        ),
        sse_response(&responses_text_sse("resp_unused", "Should not run")),
    ]));

    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_cancel_signal(cancel_signal)
        .with_retry_sleeper(Arc::new(PendingCancelSleeper { cancel_tx }));

    let (tx, _rx) = mpsc::channel(8);
    let error = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("cancelled retry sleep must return Cancelled");
    assert!(matches!(error, OpenAiError::Broker(SdkError::Cancelled(_))));
    assert_eq!(broker.captured_requests().len(), 1);
}

#[tokio::test]
async fn chat_completions_retries_pre_delta_http_and_empty_completion_but_not_post_delta() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let broker = Arc::new(StreamingMockBroker::new(vec![
        QueuedStreamOutcome::Error(SdkError::connection_lost("pre-response connection reset")),
        error_response(
            502,
            BTreeMap::new(),
            r#"{"error":{"message":"Bad gateway"}}"#,
        ),
        sse_response(&chat_empty_sse("chat_empty_attempt")),
        sse_response(&chat_text_sse("chat_ok", "Chat recovered")),
    ]));

    let provider = OpenAiChatCompletionsProvider::new(chat_config(), broker.clone())
        .unwrap()
        .with_clock(clock.clone())
        .with_retry_sleeper(sleeper.clone());

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(broker.captured_requests().len(), 4);
    assert_eq!(sleeper.recorded().len(), 3);
    assert_eq!(result.response_id.as_deref(), Some("chat_ok"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Chat recovered".to_owned()
        }]
    );
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(completed_count, 1);

    // Post-delta drop after ReasoningDelta must NOT retry.
    let post_delta_chunk = "data: {\"id\":\"chat_partial\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Thinking...\"}}]}\n\n";
    let post_broker = Arc::new(StreamingMockBroker::new(vec![
        QueuedStreamOutcome::Response {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            chunks: vec![
                Ok(post_delta_chunk.as_bytes().to_vec()),
                Err(SdkError::connection_lost(
                    "stream cut after reasoning delta",
                )),
            ],
        },
        sse_response(&chat_text_sse("chat_never", "Never")),
    ]));
    let post_sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let post_provider = OpenAiChatCompletionsProvider::new(chat_config(), post_broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(post_sleeper.clone());

    let (tx_post, rx_post) = mpsc::channel(16);
    let post_err = post_provider
        .stream_turn_typed(simple_user_plan(), tx_post)
        .await
        .expect_err("post-delta drop must not retry");
    let post_events = drain_events(rx_post).await;
    assert!(matches!(
        post_err,
        OpenAiError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(post_broker.captured_requests().len(), 1);
    assert_eq!(post_sleeper.recorded(), Vec::<Duration>::new());
    assert!(post_events.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta == "Thinking..."
    )));
}

// ============================================================================
// Multimodal `ImageRef` Wire Payloads (Responses + Chat Completions)
// ============================================================================

#[test]
fn responses_and_chat_encode_multimodal_image_refs_as_native_data_uris() {
    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload";
    let png_digest = ContentDigest::sha256_of(png_bytes);
    let png_ref = BlobRef::new(format!("blob:sha256:{}", png_digest.as_hex())).unwrap();

    let webp_bytes = b"RIFFWEBP";
    let webp_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(webp_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.to_vec());
    resolver.insert(webp_ref.clone(), webp_bytes.to_vec());

    let call_spec = ToolCallSpec {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_img_1").unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "capture_screen".to_owned(),
        arguments_json: json!({}),
    };
    let tool_result = ToolResultBlock {
        logical_call_id: LogicalCallId::new(1),
        provider_call_id: Some(ProviderCallId::new("call_img_1").unwrap()),
        provider_item_id: None,
        tool_name: "capture_screen".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![
                    ContentBlock::Text {
                        text: "Captured screenshot".to_owned(),
                    },
                    ContentBlock::ImageRef {
                        blob_ref: webp_ref,
                        media_type: "image/webp".to_owned(),
                    },
                ],
                details_json: Value::Null,
                is_error: false,
                artifacts: Vec::new(),
            },
        },
    };

    let plan = sample_plan(vec![
        sample_message(
            1,
            MessageRole::User,
            vec![
                ContentBlock::Text {
                    text: "Describe this diagram:".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "image/png".to_owned(),
                },
                ContentBlock::Text {
                    text: "Focus on labels.".to_owned(),
                },
            ],
        ),
        sample_message(
            2,
            MessageRole::Assistant,
            vec![ContentBlock::ToolCall(call_spec)],
        ),
        sample_message(
            3,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(tool_result)],
        ),
    ]);

    let encode_opts = EncodeOptions::new(1_700_000_000_000)
        .with_image_resolver(&resolver)
        .with_image_detail(ImageDetail::High);

    // 1. Responses API -> `input_image` data URI in user message AND in `function_call_output.output`.
    let encoded_resp =
        encode_responses_request_with_options(&responses_config(), &plan, &encode_opts).unwrap();
    let input_items = encoded_resp.body["input"].as_array().unwrap();
    let user_content = input_items[0]["content"].as_array().unwrap();
    assert_eq!(user_content.len(), 3);
    assert_eq!(user_content[0]["type"], "input_text");
    assert_eq!(user_content[0]["text"], "Describe this diagram:");
    assert_eq!(user_content[1]["type"], "input_image");
    assert_eq!(user_content[1]["detail"], "high");
    let resp_uri = user_content[1]["image_url"].as_str().unwrap();
    assert!(resp_uri.starts_with("data:image/png;base64,"));
    assert_eq!(user_content[2]["text"], "Focus on labels.");

    let fn_output_item = input_items
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .expect("function_call_output must be emitted");
    let fn_output_parts = fn_output_item["output"].as_array().unwrap();
    assert_eq!(fn_output_parts[0]["type"], "input_text");
    assert_eq!(fn_output_parts[0]["text"], "Captured screenshot");
    assert_eq!(fn_output_parts[1]["type"], "input_image");
    assert_eq!(
        fn_output_parts[1]["image_url"],
        "data:image/webp;base64,UklGRldFQlA="
    );
    assert_eq!(fn_output_parts[1]["detail"], "high");

    // 2. Chat Completions API -> multipart `image_url` data URI in user message AND trailing user
    //    image message after the `role: "tool"` result.
    let encoded_chat =
        encode_chat_completions_request_with_options(&chat_config(), &plan, &encode_opts).unwrap();
    let chat_messages = encoded_chat.body["messages"].as_array().unwrap();
    let chat_user_content = chat_messages[0]["content"].as_array().unwrap();
    assert_eq!(chat_user_content.len(), 3);
    assert_eq!(
        chat_user_content[0],
        json!({"type": "text", "text": "Describe this diagram:"})
    );
    assert_eq!(chat_user_content[1]["type"], "image_url");
    assert_eq!(chat_user_content[1]["image_url"]["url"], resp_uri);
    assert_eq!(chat_user_content[1]["image_url"]["detail"], "high");
    assert_eq!(
        chat_user_content[2],
        json!({"type": "text", "text": "Focus on labels."})
    );

    assert_eq!(chat_messages[2]["role"], "tool");
    assert_eq!(chat_messages[2]["content"], "Captured screenshot");
    assert_eq!(chat_messages[3]["role"], "user");
    let trailing_parts = chat_messages[3]["content"].as_array().unwrap();
    assert_eq!(trailing_parts.len(), 2);
    assert_eq!(trailing_parts[0]["type"], "text");
    assert_eq!(trailing_parts[1]["type"], "image_url");
    assert_eq!(
        trailing_parts[1]["image_url"]["url"],
        "data:image/webp;base64,UklGRldFQlA="
    );
}

#[tokio::test]
async fn responses_does_not_retry_timeout_or_post_200_transport_drop_before_first_delta() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));

    // 1. Pre-response timeout must fail immediately without retrying.
    let timeout_broker = Arc::new(StreamingMockBroker::new(vec![
        QueuedStreamOutcome::Error(SdkError::TimedOut("request timed out".to_owned())),
        sse_response(&responses_text_sse("resp_unused", "Never sent")),
    ]));
    let provider = OpenAiResponsesProvider::new(responses_config(), timeout_broker.clone())
        .unwrap()
        .with_clock(clock.clone())
        .with_retry_sleeper(sleeper.clone());
    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("timeout must not be retried");
    assert!(matches!(err, OpenAiError::Broker(SdkError::TimedOut(_))));
    assert_eq!(timeout_broker.captured_requests().len(), 1);
    assert_eq!(sleeper.recorded(), [] as [Duration; 0]);

    // 2. Post-200 transport drop after `response.created` (before first delta) must NOT retry.
    let created_only = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_ack_then_drop\",\"status\":\"in_progress\"}}\n\n";
    let drop_broker = Arc::new(StreamingMockBroker::new(vec![
        QueuedStreamOutcome::Response {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            chunks: vec![
                Ok(created_only.as_bytes().to_vec()),
                Err(SdkError::connection_lost(
                    "stream dropped while model was thinking",
                )),
            ],
        },
        sse_response(&responses_text_sse("resp_unused_2", "Never sent")),
    ]));
    let drop_provider = OpenAiResponsesProvider::new(responses_config(), drop_broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(sleeper.clone());
    let (tx2, _rx2) = mpsc::channel(16);
    let drop_err = drop_provider
        .stream_turn_typed(simple_user_plan(), tx2)
        .await
        .expect_err("post-200 connection drop must not be retried");
    assert!(matches!(
        drop_err,
        OpenAiError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(drop_broker.captured_requests().len(), 1);
    assert_eq!(sleeper.recorded(), [] as [Duration; 0]);
}

#[test]
fn image_ref_degrades_unresolvable_images_to_placeholder_and_fails_closed_on_digest_mismatch() {
    let valid_ref = BlobRef::new("blob:missing").unwrap();
    let plan_missing = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: valid_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);

    // Missing resolver preserves the text placeholder instead of breaking the session.
    let resp_placeholder = encode_responses_request_with_options(
        &responses_config(),
        &plan_missing,
        &EncodeOptions::new(1_700_000_000_000),
    )
    .expect("Responses must fall back to text placeholder without ImagePayloadResolver");
    assert_eq!(
        resp_placeholder.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": "[image_ref: image/png blob:missing]" })
    );

    let chat_placeholder = encode_chat_completions_request_with_options(
        &chat_config(),
        &plan_missing,
        &EncodeOptions::new(1_700_000_000_000),
    )
    .expect("Chat Completions must fall back to text placeholder without ImagePayloadResolver");
    assert_eq!(
        chat_placeholder.body["messages"][0]["content"],
        "[image_ref: image/png blob:missing]"
    );

    // Configured resolver missing a deleted blob also falls back to placeholder text.
    let empty_resolver = InMemoryImagePayloadResolver::new();
    let resp_missing_blob = encode_responses_request_with_options(
        &responses_config(),
        &plan_missing,
        &EncodeOptions::new(1_700_000_000_000).with_image_resolver(&empty_resolver),
    )
    .expect("missing blob must fall back to text placeholder");
    assert_eq!(
        resp_missing_blob.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": "[image_ref: image/png blob:missing]" })
    );

    // Unsupported MIME types (e.g. SVG or imported application/octet-stream), empty payloads,
    // and oversized (> 20 MiB) payloads degrade to text placeholders so imported or historical
    // images never wedge a session.
    let svg_bytes = b"<svg/>".to_vec();
    let svg_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&svg_bytes));
    let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b""));
    let oversized_bytes = vec![0u8; 20 * 1024 * 1024 + 1];
    let oversized_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&oversized_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(svg_ref.clone(), svg_bytes);
    resolver.insert(empty_ref.clone(), Vec::new());
    resolver.insert(oversized_ref.clone(), oversized_bytes);

    for (blob_ref, media_type) in [
        (svg_ref.clone(), "image/svg+xml"),
        (svg_ref, "application/octet-stream"),
        (empty_ref, "image/png"),
        (oversized_ref, "image/png"),
    ] {
        let plan = sample_plan(vec![sample_message(
            1,
            MessageRole::User,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: media_type.to_owned(),
            }],
        )]);
        let expected_text = format!("[image_ref: {media_type} {blob_ref}]");
        let resp_encoded = encode_responses_request_with_options(
            &responses_config(),
            &plan,
            &EncodeOptions::new(1_700_000_000_000).with_image_resolver(&resolver),
        )
        .expect("unresolvable image must degrade to placeholder on Responses");
        assert_eq!(
            resp_encoded.body["input"][0]["content"][0],
            json!({ "type": "input_text", "text": expected_text })
        );
        let chat_encoded = encode_chat_completions_request_with_options(
            &chat_config(),
            &plan,
            &EncodeOptions::new(1_700_000_000_000).with_image_resolver(&resolver),
        )
        .expect("unresolvable image must degrade to placeholder on Chat Completions");
        assert_eq!(chat_encoded.body["messages"][0]["content"], expected_text);
    }

    // Corrupted SHA-256 content-addressed blob MUST stay fail-closed.
    let expected_digest = ContentDigest::sha256_of(b"expected-png");
    let tampered_ref = BlobRef::new(format!("blob:sha256:{}", expected_digest.as_hex())).unwrap();
    resolver.insert(tampered_ref.clone(), b"tampered-png".to_vec());
    let plan_tampered = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: tampered_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let digest_err = encode_chat_completions_request_with_options(
        &chat_config(),
        &plan_tampered,
        &EncodeOptions::new(1_700_000_000_000).with_image_resolver(&resolver),
    )
    .expect_err("tampered SHA-256 blob must be rejected");
    assert!(matches!(
        digest_err,
        OpenAiError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));
}

#[test]
fn gif_resolver_payload_over_limit_degrades_before_digest_or_frame_parsing() {
    struct OversizedResolver;

    impl ImagePayloadResolver for OversizedResolver {
        fn resolve_image_bytes(
            &self,
            _blob_ref: &BlobRef,
            _media_type: &str,
            max_bytes: usize,
        ) -> ImagePayloadLookup {
            ImagePayloadLookup::Found(vec![0; max_bytes.saturating_add(1)])
        }
    }

    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"different bytes"));
    let plan = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: blob_ref.clone(),
            media_type: "image/gif".to_owned(),
        }],
    )]);
    let encoded = encode_responses_request_with_options(
        &responses_config(),
        &plan,
        &EncodeOptions::new(1_700_000_000_000).with_image_resolver(&OversizedResolver),
    )
    .expect("an oversized custom resolver result must degrade to a placeholder");
    assert_eq!(
        encoded.body["input"][0]["content"][0],
        json!({
            "type": "input_text",
            "text": format!("[image_ref: image/gif {blob_ref}]")
        })
    );
}

#[test]
fn animated_gifs_degrade_to_placeholders_on_both_apis() {
    let frame = [
        0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, // image descriptor
        2, 1, 0, 0, // LZW data and terminator
    ];
    let mut static_gif = b"GIF89a\x01\x00\x01\x00\x00\x00\x00".to_vec();
    static_gif.extend_from_slice(&frame);
    static_gif.push(0x3B);
    let mut animated_gif = static_gif.clone();
    assert_eq!(animated_gif.pop(), Some(0x3B));
    animated_gif.extend_from_slice(&frame);
    animated_gif.push(0x3B);
    let static_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&static_gif));
    let animated_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&animated_gif));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(static_ref.clone(), static_gif);
    resolver.insert(animated_ref.clone(), animated_gif);
    let image_plan = |blob_ref: BlobRef, media_type: &str| {
        sample_plan(vec![sample_message(
            1,
            MessageRole::User,
            vec![ContentBlock::ImageRef {
                blob_ref,
                media_type: media_type.to_owned(),
            }],
        )])
    };
    let options = EncodeOptions::new(1_700_000_000_000).with_image_resolver(&resolver);

    let static_encoded = encode_responses_request_with_options(
        &responses_config(),
        &image_plan(static_ref, "image/gif"),
        &options,
    )
    .unwrap();
    assert_eq!(
        static_encoded.body["input"][0]["content"][0]["type"],
        "input_image"
    );

    let expected = format!("[image_ref: image/gif; charset=binary {animated_ref}]");
    let plan = image_plan(animated_ref, "image/gif; charset=binary");
    let responses =
        encode_responses_request_with_options(&responses_config(), &plan, &options).unwrap();
    assert_eq!(
        responses.body["input"][0]["content"][0],
        json!({ "type": "input_text", "text": expected })
    );
    let chat =
        encode_chat_completions_request_with_options(&chat_config(), &plan, &options).unwrap();
    assert_eq!(chat.body["messages"][0]["content"], expected);
}

// ============================================================================
// `Provider::stream_turn_with_options` (`ModelRequestOptions`)
// ============================================================================

#[tokio::test]
async fn stream_turn_with_options_maps_service_tier_cache_retention_and_sampling_on_both_apis() {
    assert_eq!(map_openai_service_tier(ServiceTier::Default), None);
    assert_eq!(map_openai_service_tier(ServiceTier::Fast), Some("priority"));
    assert_eq!(
        map_openai_service_tier(ServiceTier::UltraFast),
        Some("ultrafast")
    );
    assert_eq!(map_openai_service_tier(ServiceTier::Slow), Some("flex"));
    assert_eq!(map_openai_cache_retention(CacheRetention::Default), None);
    assert_eq!(
        map_openai_cache_retention(CacheRetention::Ephemeral),
        Some("in_memory")
    );
    assert_eq!(
        map_openai_cache_retention(CacheRetention::Persistent),
        Some("24h")
    );
    assert_eq!(
        map_openai_cache_retention_for_model(CacheRetention::Ephemeral, "gpt-5.5"),
        None
    );
    assert_eq!(
        map_openai_cache_retention_for_model(CacheRetention::Persistent, "gpt-5.5"),
        Some("24h")
    );
    assert_eq!(
        map_openai_cache_retention_for_model(CacheRetention::Ephemeral, "gpt-6"),
        None
    );

    let sampling = SamplingParams::new()
        .with_temperature(0.25)
        .unwrap()
        .with_top_p(0.9)
        .unwrap()
        .with_max_output_tokens(2048)
        .unwrap();
    let options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(sampling)
        .unwrap();

    // 1. Responses API via `dyn Provider::stream_turn_with_options`.
    let resp_broker = Arc::new(StreamingMockBroker::new(vec![sse_response(
        &responses_text_sse("resp_opts", "OK"),
    )]));
    let resp_provider = AnyOpenAiProvider::from(
        OpenAiResponsesProvider::new(responses_config(), resp_broker.clone()).unwrap(),
    )
    .into_arc_provider();

    let (tx_resp, _rx_resp) = mpsc::channel(16);
    let resp_result = resp_provider
        .stream_turn_with_options(simple_user_plan().with_options(options.clone()), tx_resp)
        .await
        .unwrap();
    assert_eq!(resp_result.finish_reason, ProviderFinishReason::Stop);

    let resp_body = &resp_broker.captured_bodies()[0];
    assert_eq!(resp_body["service_tier"], "priority");
    assert_eq!(resp_body["prompt_cache_retention"], "24h");
    assert_eq!(resp_body["temperature"], 0.25);
    assert_eq!(resp_body["top_p"], 0.9);
    assert_eq!(resp_body["max_output_tokens"], 2048);
    assert!(resp_body.get("top_k").is_none());
    assert!(resp_body.get("stop").is_none());

    // 2. Chat Completions API via `dyn Provider::stream_turn_with_options` (with `max_completion_tokens`).
    let chat_broker = Arc::new(StreamingMockBroker::new(vec![sse_response(
        &chat_text_sse("chat_opts", "OK"),
    )]));
    let chat_cfg = chat_config().with_compat(
        ChatCompletionsCompat::default()
            .with_max_tokens_field(MaxTokensField::MaxCompletionTokens)
            .with_supports_openai_request_fields(true),
    );
    let chat_provider = AnyOpenAiProvider::from(
        OpenAiChatCompletionsProvider::new(chat_cfg, chat_broker.clone()).unwrap(),
    )
    .into_arc_provider();

    let chat_sampling = options
        .sampling
        .clone()
        .unwrap()
        .with_stop_sequences(vec![
            "STOP1".to_owned(),
            "STOP2".to_owned(),
            "STOP3".to_owned(),
            "STOP4".to_owned(),
        ])
        .unwrap();
    let slow_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_sampling(chat_sampling)
        .unwrap();
    let (tx_chat, _rx_chat) = mpsc::channel(16);
    let chat_result = chat_provider
        .stream_turn_with_options(simple_user_plan().with_options(slow_options), tx_chat)
        .await
        .unwrap();
    assert_eq!(chat_result.finish_reason, ProviderFinishReason::Stop);

    let chat_body = &chat_broker.captured_bodies()[0];
    assert_eq!(chat_body["service_tier"], "flex");
    assert_eq!(chat_body["prompt_cache_retention"], "in_memory");
    assert_eq!(chat_body["temperature"], 0.25);
    assert_eq!(chat_body["top_p"], 0.9);
    assert_eq!(chat_body["max_completion_tokens"], 2048);
    assert!(chat_body.get("max_tokens").is_none());
    assert_eq!(
        chat_body["stop"],
        json!(["STOP1", "STOP2", "STOP3", "STOP4"])
    );
}

#[test]
fn openai_specific_fields_are_gated_and_cache_retention_is_model_aware() {
    let options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent);
    let encode_options = EncodeOptions::new(1_700_000_000_000).with_request_options(&options);

    let mut compatible_responses = responses_config();
    compatible_responses.endpoint_url = "https://compatible.example/v1/responses".to_owned();
    let encoded = encode_responses_request_with_options(
        &compatible_responses,
        &simple_user_plan(),
        &encode_options,
    )
    .unwrap();
    assert!(encoded.body.get("service_tier").is_none());
    assert!(encoded.body.get("prompt_cache_retention").is_none());

    let mut compatible_chat = chat_config();
    compatible_chat.endpoint_url = "https://compatible.example/v1/chat/completions".to_owned();
    let encoded = encode_chat_completions_request_with_options(
        &compatible_chat,
        &simple_user_plan(),
        &encode_options,
    )
    .unwrap();
    assert!(encoded.body.get("service_tier").is_none());
    assert!(encoded.body.get("prompt_cache_retention").is_none());

    let ephemeral = ModelRequestOptions::new().with_cache_retention(CacheRetention::Ephemeral);
    let mut new_model = responses_config();
    new_model.model = "gpt-5.5".to_owned();
    let mut new_model_plan = simple_user_plan();
    new_model_plan.model = "gpt-5.5".to_owned();
    let encoded = encode_responses_request_with_options(
        &new_model,
        &new_model_plan,
        &EncodeOptions::new(1_700_000_000_000).with_request_options(&ephemeral),
    )
    .unwrap();
    assert!(encoded.body.get("prompt_cache_retention").is_none());
}

#[tokio::test]
async fn unsupported_sampling_parameters_are_rejected_before_sending() {
    let cases = [
        (
            AnyOpenAiProvider::from(
                OpenAiResponsesProvider::new(
                    responses_config(),
                    Arc::new(StreamingMockBroker::new(Vec::new())),
                )
                .unwrap(),
            )
            .into_arc_provider(),
            SamplingParams::new()
                .with_stop_sequences(vec!["STOP".to_owned()])
                .unwrap(),
            "stop_sequences",
        ),
        (
            AnyOpenAiProvider::from(
                OpenAiChatCompletionsProvider::new(
                    chat_config(),
                    Arc::new(StreamingMockBroker::new(Vec::new())),
                )
                .unwrap(),
            )
            .into_arc_provider(),
            SamplingParams::new().with_top_k(4).unwrap(),
            "top_k",
        ),
        (
            AnyOpenAiProvider::from(
                CodexResponsesProvider::new(
                    codex_config(),
                    Arc::new(StreamingMockBroker::new(Vec::new())),
                )
                .unwrap(),
            )
            .into_arc_provider(),
            SamplingParams::new().with_temperature(0.5).unwrap(),
            "temperature",
        ),
    ];
    for (provider, sampling, expected_parameter) in cases {
        let options = ModelRequestOptions::new().with_sampling(sampling).unwrap();
        let (tx, _rx) = mpsc::channel(4);
        let error = provider
            .stream_turn_with_options(simple_user_plan().with_options(options), tx)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, SdkError::InvalidArgument(message) if message.contains(expected_parameter)),
            "{error:?}"
        );
    }

    let responses_top_k = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_top_k(8).unwrap())
        .unwrap();
    let error = encode_responses_request_with_options(
        &responses_config(),
        &simple_user_plan(),
        &EncodeOptions::new(1).with_request_options(&responses_top_k),
    )
    .unwrap_err();
    assert!(matches!(
        &error,
        OpenAiError::InvalidConfig(message) if message.contains("top_k")
    ));

    let codex_cases = [
        (
            SamplingParams::new().with_temperature(0.5).unwrap(),
            "temperature",
        ),
        (SamplingParams::new().with_top_p(0.5).unwrap(), "top_p"),
        (SamplingParams::new().with_top_k(8).unwrap(), "top_k"),
        (
            SamplingParams::new().with_max_output_tokens(64).unwrap(),
            "max_output_tokens",
        ),
        (
            SamplingParams::new()
                .with_stop_sequences(vec!["STOP".to_owned()])
                .unwrap(),
            "stop_sequences",
        ),
    ];
    for (sampling, parameter) in codex_cases {
        let options = ModelRequestOptions::new().with_sampling(sampling).unwrap();
        let error = encode_codex_responses_request_with_options(
            &codex_config(),
            &simple_user_plan(),
            &EncodeOptions::new(1).with_request_options(&options),
        )
        .unwrap_err();
        assert!(
            matches!(&error, OpenAiError::InvalidConfig(message) if message.contains(parameter)),
            "{error:?}"
        );
    }

    let too_many_stops = SamplingParams::new()
        .with_stop_sequences(
            ["1", "2", "3", "4", "5"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        )
        .unwrap();
    let options = ModelRequestOptions::new()
        .with_sampling(too_many_stops)
        .unwrap();
    let provider = OpenAiChatCompletionsProvider::new(
        chat_config(),
        Arc::new(StreamingMockBroker::new(Vec::new())),
    )
    .unwrap();
    let (tx, _rx) = mpsc::channel(4);
    let error = provider
        .stream_turn_with_options_typed(simple_user_plan(), options, tx)
        .await
        .unwrap_err();
    assert!(matches!(
        &error,
        OpenAiError::InvalidConfig(message) if message.contains("at most 4")
    ));
}

#[tokio::test]
async fn provider_with_image_resolver_streams_multimodal_user_turn_end_to_end() {
    let png_bytes = b"\x89PNG\r\n\x1a\nhello-vision";
    let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(png_bytes));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), png_bytes.to_vec());

    let broker = Arc::new(StreamingMockBroker::new(vec![sse_response(
        &responses_text_sse("resp_vision", "I see a PNG"),
    )]));
    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_image_resolver(Arc::new(resolver));

    let plan = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn_typed(plan, tx).await.unwrap();
    assert_eq!(result.response_id.as_deref(), Some("resp_vision"));
    let body = &broker.captured_bodies()[0];
    assert_eq!(body["input"][0]["content"][0]["type"], "input_image");
    assert!(
        body["input"][0]["content"][0]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
}

#[tokio::test]
async fn chat_provider_with_image_resolver_streams_multimodal_turn_and_degrades_empty_image() {
    let jpeg_bytes = b"\xFF\xD8\xFF\xE0fake-jpeg";
    let jpeg_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(jpeg_bytes));
    let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b""));
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(jpeg_ref.clone(), jpeg_bytes.to_vec());
    resolver.insert(empty_ref.clone(), Vec::new());

    let broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(&chat_text_sse("chat_vision", "I see a JPEG")),
        sse_response(&chat_text_sse("chat_empty_ok", "Saw placeholder")),
    ]));
    let provider = OpenAiChatCompletionsProvider::new(chat_config(), broker.clone())
        .unwrap()
        .with_image_resolver(Arc::new(resolver))
        .with_image_detail(ImageDetail::Low);

    let plan = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![
            ContentBlock::Text {
                text: "What is shown?".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: jpeg_ref,
                media_type: "image/jpeg".to_owned(),
            },
        ],
    )]);

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn_typed(plan, tx).await.unwrap();
    assert_eq!(result.response_id.as_deref(), Some("chat_vision"));
    let body = &broker.captured_bodies()[0];
    let parts = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(parts[0], json!({"type": "text", "text": "What is shown?"}));
    assert_eq!(parts[1]["type"], "image_url");
    assert_eq!(parts[1]["image_url"]["detail"], "low");
    assert!(
        parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/jpeg;base64,")
    );

    let empty_plan = sample_plan(vec![sample_message(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: empty_ref.clone(),
            media_type: "image/jpeg".to_owned(),
        }],
    )]);
    let (tx_empty, _rx_empty) = mpsc::channel(16);
    let empty_result = provider
        .stream_turn_typed(empty_plan, tx_empty)
        .await
        .expect("empty image payload must degrade to placeholder text");
    assert_eq!(empty_result.response_id.as_deref(), Some("chat_empty_ok"));
    assert_eq!(
        broker.captured_bodies()[1]["messages"][0]["content"],
        format!("[image_ref: image/jpeg {empty_ref}]")
    );
}

#[tokio::test]
async fn responses_returns_last_empty_completion_once_when_empty_retry_budget_is_exhausted() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock.clone()));
    let broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(&responses_empty_sse("resp_empty_first")),
        sse_response(&responses_empty_sse("resp_empty_second")),
        sse_response(&responses_empty_sse("resp_empty_final")),
    ]));

    let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_sleeper(sleeper.clone());

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    // 1 initial attempt + 2 empty-completion retries = 3 total attempts.
    assert_eq!(broker.captured_requests().len(), 3);
    assert_eq!(sleeper.recorded().len(), 2);
    assert_eq!(result.response_id.as_deref(), Some("resp_empty_final"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);

    let acks: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => response_id.clone(),
            _ => None,
        })
        .collect();
    assert_eq!(acks, vec!["resp_empty_first".to_owned()]);
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(completed_count, 1);
}

#[tokio::test]
async fn responses_store_false_never_emits_continuation_when_response_completed_omits_store_flag() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let broker = Arc::new(StreamingMockBroker::new(vec![sse_response(
        &responses_text_sse("resp_unstored_proxy", "No continuation"),
    )]));
    let config = responses_config()
        .with_store_responses(Some(false))
        .with_continuation_ttl_ms(Some(60_000));
    let provider = OpenAiResponsesProvider::new(config, broker.clone())
        .unwrap()
        .with_clock(clock);

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    assert_eq!(broker.captured_bodies()[0]["store"], json!(false));
    assert_eq!(result.response_id.as_deref(), Some("resp_unstored_proxy"));
    assert_eq!(result.continuation, None);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ContinuationUpdated(_))),
        "store_responses == Some(false) must suppress ContinuationUpdated even when server omits store: false"
    );
    let completed: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::Completed(done) => Some(done),
            _ => None,
        })
        .collect();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].continuation, None);
}

fn valid_continuation_plan(config: &OpenAiResponsesConfig) -> ProviderRequestPlan {
    let mut plan = sample_plan(vec![
        sample_message(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "First turn".to_owned(),
            }],
        ),
        sample_message(
            2,
            MessageRole::Assistant,
            vec![ContentBlock::Text {
                text: "First reply".to_owned(),
            }],
        ),
        sample_message(
            3,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Follow-up".to_owned(),
            }],
        ),
    ]);
    plan.turn_id = TurnId::new(2);
    let prefix_digest = compute_projection_digest(config, &plan, &[1, 2]);
    plan.continuation = Some(Continuation {
        connection_epoch: ConnectionEpoch::initial(),
        remote_conversation_id: None,
        previous_response_id: Some("resp_prev_turn".to_owned()),
        acknowledged_input: vec![1, 2],
        projection_digest: prefix_digest,
        delivered_injection_ids: Some(BTreeSet::new()),
        expires_at_unix_ms: Some(1_700_003_600_000),
    });
    plan
}

#[tokio::test]
async fn responses_forbids_continuation_fallback_after_observable_delta_on_in_band_lost_response() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let config = responses_config();

    for (event_frame, expected_code) in [
        (
            "event: response.failed\n\
data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"previous_response_not_found\",\"message\":\"lost mid-stream\"}}}\n\n",
            "previous_response_not_found",
        ),
        (
            "event: error\n\
data: {\"type\":\"error\",\"error\":{\"code\":\"response_not_found\",\"message\":\"expired mid-stream\"}}\n\n",
            "response_not_found",
        ),
    ] {
        let post_delta_failure_sse = format!(
            "event: response.created\n\
data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_midfail\",\"status\":\"in_progress\"}}}}\n\n\
event: response.output_text.delta\n\
data: {{\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Partial\"}}\n\n\
{event_frame}"
        );
        let broker = Arc::new(StreamingMockBroker::new(vec![
            sse_response(&post_delta_failure_sse),
            // Must NEVER be consumed because a delta was already delivered downstream!
            sse_response(&responses_text_sse("resp_replayed", "Duplicate replay")),
        ]));
        let provider = OpenAiResponsesProvider::new(config.clone(), broker.clone())
            .unwrap()
            .with_clock(clock.clone());

        let (tx, rx) = mpsc::channel(32);
        let err = provider
            .stream_turn_typed(valid_continuation_plan(&config), tx)
            .await
            .expect_err("post-delta in-band lost-response error must fail without replaying");
        let events = drain_events(rx).await;

        assert!(
            matches!(
                err,
                OpenAiError::ProviderResponseFailed { ref code, .. }
                    if code.as_deref() == Some(expected_code)
            ),
            "expected ProviderResponseFailed({expected_code}), got {err:?}"
        );
        assert_eq!(
            broker.captured_requests().len(),
            1,
            "R9/R13: continuation fallback must never replay after an observable delta"
        );
        assert_eq!(
            broker.captured_bodies()[0]["previous_response_id"],
            json!("resp_prev_turn")
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::TextDelta { delta } if delta == "Partial"
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(_)))
        );
    }
}

#[tokio::test]
async fn responses_forbids_reasoning_fallback_after_observable_delta_on_in_band_invalid_encrypted_content()
 {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let post_delta_reasoning_failure_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_reason_mid\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Partial\"}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"invalid_encrypted_content\",\"message\":\"rejected mid-stream\"}}}\n\n"
    );
    let broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(post_delta_reasoning_failure_sse),
        // Must NEVER be consumed!
        sse_response(&responses_text_sse("resp_replayed", "Duplicate replay")),
    ]));
    let provider = OpenAiResponsesProvider::new(
        responses_config().with_reasoning_effort("medium"),
        broker.clone(),
    )
    .unwrap()
    .with_clock(clock)
    .with_replay_store(Arc::new(InMemoryReplayPayloadStore::new()));

    let (tx, rx) = mpsc::channel(32);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("post-delta invalid_encrypted_content must fail without replaying");
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        OpenAiError::ProviderResponseFailed { ref code, .. }
            if code.as_deref() == Some("invalid_encrypted_content")
    ));
    assert_eq!(
        broker.captured_requests().len(),
        1,
        "R9/R13: reasoning fallback must never replay after an observable delta"
    );
    assert_eq!(
        broker.captured_bodies()[0]["include"],
        json!(["reasoning.encrypted_content"])
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Partial"
    )));
}

#[tokio::test]
async fn responses_allows_pre_delta_in_band_lost_response_fallback_without_duplicate_lifecycle_events()
 {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let config = responses_config();
    let pre_delta_lost_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_failed_early\",\"status\":\"in_progress\"}}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"previous_response_not_found\",\"message\":\"previous response missing\"}}}\n\n"
    );
    let broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(pre_delta_lost_sse),
        sse_response(&responses_text_sse("resp_full_history", "Recovered")),
    ]));
    let provider = OpenAiResponsesProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_clock(clock);

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(valid_continuation_plan(&config), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    let bodies = broker.captured_bodies();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["previous_response_id"], json!("resp_prev_turn"));
    assert!(bodies[1].get("previous_response_id").is_none());
    assert_eq!(result.response_id.as_deref(), Some("resp_full_history"));

    let acks: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => response_id.clone(),
            _ => None,
        })
        .collect();
    assert_eq!(acks, vec!["resp_failed_early".to_owned()]);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn responses_chat_and_codex_stream_turn_map_http_and_stream_failures_to_provider_rejected() {
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    // 1. Responses API: HTTP 429 + Retry-After -> ProviderRejected { status: 429, retryable: true, retry_after }.
    let resp_429_broker = Arc::new(StreamingMockBroker::new(vec![error_response(
        429,
        BTreeMap::from([("retry-after".to_owned(), "7".to_owned())]),
        r#"{"error":{"type":"rate_limit_error","code":"rate_limit_exceeded","message":"Rate limit reached"}}"#,
    )]));
    let resp_429_provider = OpenAiResponsesProvider::new(
        responses_config().with_retry_policy(RetryPolicy::no_retry()),
        resp_429_broker,
    )
    .unwrap()
    .with_clock(Arc::clone(&clock));
    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&resp_429_provider, simple_user_plan(), tx)
        .await
        .expect_err("429 must map to SdkError::ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(7)
    ));

    // 2. Responses API: HTTP 400 context_length_exceeded -> context_overflow: true, retryable: false.
    let resp_400_broker = Arc::new(StreamingMockBroker::new(vec![error_response(
        400,
        BTreeMap::new(),
        r#"{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Your input exceeds the context window of this model."}}"#,
    )]));
    let resp_400_provider = OpenAiResponsesProvider::new(
        responses_config().with_retry_policy(RetryPolicy::no_retry()),
        resp_400_broker,
    )
    .unwrap()
    .with_clock(Arc::clone(&clock));
    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&resp_400_provider, simple_user_plan(), tx)
        .await
        .expect_err("400 overflow must map to SdkError::ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    // 3. Responses API: HTTP 200 in-stream `response.failed` with `rate_limit_exceeded`,
    //    `context_length_exceeded`, and non-retryable `insufficient_quota`.
    let resp_stream_rl = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_rl\",\"status\":\"in_progress\"}}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"Rate limit exceeded in stream\"}}}\n\n"
    );
    let resp_stream_overflow = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_ovf\",\"status\":\"in_progress\"}}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"Context window exceeded\"}}}\n\n"
    );
    let resp_stream_quota = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_quota\",\"status\":\"in_progress\"}}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"Quota exceeded\"}}}\n\n"
    );
    let resp_stream_broker = Arc::new(StreamingMockBroker::new(vec![
        sse_response(resp_stream_rl),
        sse_response(resp_stream_overflow),
        sse_response(resp_stream_quota),
    ]));
    let resp_stream_provider = OpenAiResponsesProvider::new(
        responses_config().with_retry_policy(RetryPolicy::no_retry()),
        resp_stream_broker,
    )
    .unwrap()
    .with_clock(Arc::clone(&clock));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&resp_stream_provider, simple_user_plan(), tx)
        .await
        .expect_err("in-stream rate_limit_exceeded must map to retryable ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&resp_stream_provider, simple_user_plan(), tx)
        .await
        .expect_err("in-stream context_length_exceeded must map to overflow ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&resp_stream_provider, simple_user_plan(), tx)
        .await
        .expect_err("in-stream insufficient_quota must map to non-retryable 429 ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: false,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 4. Chat Completions API: HTTP 429 + Retry-After, HTTP 400 overflow, and in-stream server_error.
    let chat_broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            429,
            BTreeMap::from([("retry-after".to_owned(), "5".to_owned())]),
            r#"{"error":{"code":"rate_limit_exceeded","message":"Slow down"}}"#,
        ),
        error_response(
            400,
            BTreeMap::new(),
            r#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens."}}"#,
        ),
        sse_response(
            "data: {\"error\":{\"code\":\"server_error\",\"message\":\"Upstream failure\"}}\n\n",
        ),
    ]));
    let chat_provider = OpenAiChatCompletionsProvider::new(
        chat_config().with_retry_policy(RetryPolicy::no_retry()),
        chat_broker,
    )
    .unwrap()
    .with_clock(Arc::clone(&clock));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&chat_provider, simple_user_plan(), tx)
        .await
        .expect_err("Chat 429 must map to ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(5)
    ));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&chat_provider, simple_user_plan(), tx)
        .await
        .expect_err("Chat 400 overflow must map to ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&chat_provider, simple_user_plan(), tx)
        .await
        .expect_err("Chat in-stream server_error must map to retryable 500 ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 500,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 5. Codex Responses backend: HTTP 429 + Retry-After and in-stream context_length_exceeded.
    let codex_broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            429,
            BTreeMap::from([("retry-after".to_owned(), "11".to_owned())]),
            r#"{"error":{"code":"rate_limit_exceeded","message":"Codex rate limited"}}"#,
        ),
        sse_response(resp_stream_overflow),
    ]));
    let codex_cfg = CodexResponsesConfig::new(
        "gpt-5.3-codex",
        ProviderAccountAffinity::new("acct-codex").unwrap(),
        SecretHandleId::new("openai-codex-oauth").unwrap(),
    )
    .with_retry_policy(RetryPolicy::no_retry());
    let codex_provider = CodexResponsesProvider::new(codex_cfg, codex_broker)
        .unwrap()
        .with_clock(clock);

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&codex_provider, simple_user_plan(), tx)
        .await
        .expect_err("Codex 429 must map to ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(11)
    ));

    let (tx, _rx) = mpsc::channel(8);
    let err = ModelProvider::stream_turn(&codex_provider, simple_user_plan(), tx)
        .await
        .expect_err("Codex in-stream overflow must map to ProviderRejected");
    assert!(matches!(
        err,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));
}

/// A policy that allows one wait of the time that [`busy_response`] asks for, but not two.
fn one_wait_policy() -> RetryPolicy {
    RetryPolicy::default()
        .with_base_delay(Duration::from_millis(200))
        .with_max_delay(Duration::from_secs(5))
        .with_max_total_wait(Duration::from_secs(1))
}

fn busy_response() -> QueuedStreamOutcome {
    error_response(
        503,
        BTreeMap::from([("retry-after-ms".to_owned(), "1000".to_owned())]),
        r#"{"error":{"code":"server_error","message":"busy"}}"#,
    )
}

/// Run a turn whose server is busy, refuses a part of the request with `code`, and is busy again.
async fn assert_one_wait(
    code: &str,
    plan: ProviderRequestPlan,
    build: impl FnOnce(Arc<StreamingMockBroker>, Arc<RecordingSleeper>) -> Box<dyn ModelProvider>,
) {
    let refusal = json!({"error": {"code": code, "message": "refused"}}).to_string();
    let broker = Arc::new(StreamingMockBroker::new(vec![
        busy_response(),
        error_response(400, BTreeMap::new(), &refusal),
        busy_response(),
        sse_response(&responses_text_sse("resp_late", "Too late")),
    ]));
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let sleeper = Arc::new(RecordingSleeper::new(clock));
    let provider = build(broker.clone(), sleeper.clone());

    let (tx, _rx) = mpsc::channel(32);
    let error = provider.stream_turn(plan, tx).await.unwrap_err();
    assert!(
        matches!(error, SdkError::ProviderRejected { status: 503, .. }),
        "code={code} got={error:?}"
    );
    assert_eq!(broker.captured_requests().len(), 3, "code={code}");
    assert_eq!(sleeper.recorded(), [Duration::from_secs(1)], "code={code}");
}

#[tokio::test]
async fn a_responses_fallback_does_not_renew_the_retry_budget() {
    let config = responses_config()
        .with_reasoning_effort("medium")
        .with_retry_policy(one_wait_policy());

    for code in ["previous_response_not_found", "invalid_encrypted_content"] {
        let plan = valid_continuation_plan(&config);
        assert_one_wait(code, plan, |broker, sleeper| {
            let provider = OpenAiResponsesProvider::new(config.clone(), broker)
                .unwrap()
                .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)))
                .with_retry_sleeper(sleeper);
            Box::new(provider)
        })
        .await;
    }
}
#[tokio::test]
async fn codex_compaction_retries_without_rejected_encrypted_content() {
    let compacted = json!({
        "output": [{"type": "compaction", "id": "cmp_fallback", "encrypted_content": "enc"}]
    });
    let broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            400,
            BTreeMap::new(),
            r#"{"error":{"code":"invalid_encrypted_content","message":"unsupported"}}"#,
        ),
        sse_response(&compacted.to_string()),
    ]));
    let provider = CodexResponsesProvider::new(
        codex_config()
            .with_responses_lite(true)
            .with_retry_policy(RetryPolicy::no_retry()),
        broker.clone(),
    )
    .unwrap();

    provider
        .compact_remote(&simple_user_plan(), &CodexCompactionOptions::new())
        .await
        .unwrap();

    let bodies = broker.captured_bodies();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(bodies[1]["include"], json!([]));
}

#[tokio::test]
async fn responses_compaction_retries_without_rejected_encrypted_content() {
    let config = responses_config()
        .with_reasoning_effort("high")
        .with_retry_policy(RetryPolicy::no_retry());
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let payload = SignedReasoningPayload {
        response_id: None,
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        items: vec![
            json!({
                "type": "reasoning",
                "id": "rs_compact",
                "summary": [],
                "encrypted_content": "enc-compact"
            })
            .to_string(),
        ],
    };
    let payload_ref =
        store_verified_payload(Some(store.as_ref()), serde_json::to_vec(&payload).unwrap())
            .unwrap();
    let assistant = sample_message(
        2,
        MessageRole::Assistant,
        vec![
            ContentBlock::Reasoning {
                text: String::new(),
                signature: Some("enc-compact".to_owned()),
            },
            ContentBlock::Text {
                text: "Prior answer".to_owned(),
            },
        ],
    );
    let mut plan = sample_plan(vec![
        sample_message(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ask".to_owned(),
            }],
        ),
        assistant,
        sample_message(
            3,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Continue".to_owned(),
            }],
        ),
    ]);
    plan.replay_attachments = vec![ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_reasoning".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"projection"),
        compatibility_key: config.compatibility_key(),
        payload_ref,
        replay_mode: ReplayMode::SignedBlock,
    }];
    let compacted = json!({
        "output": [{"type": "compaction", "id": "cmp_fallback", "encrypted_content": "enc"}]
    });
    let broker = Arc::new(StreamingMockBroker::new(vec![
        error_response(
            400,
            BTreeMap::new(),
            r#"{"error":{"code":"invalid_encrypted_content","message":"unsupported"}}"#,
        ),
        sse_response(&compacted.to_string()),
    ]));
    let provider = OpenAiResponsesProvider::new(config, broker.clone())
        .unwrap()
        .with_replay_store(store);

    provider
        .compact_remote(&plan, &ResponsesCompactionOptions::new())
        .await
        .unwrap();

    let bodies = broker.captured_bodies();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].to_string().contains("enc-compact"));
    assert!(!bodies[1].to_string().contains("enc-compact"));
}

fn codex_config() -> CodexResponsesConfig {
    CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-codex").unwrap(),
        SecretHandleId::new("openai-codex-oauth").unwrap(),
    )
    .with_retry_policy(one_wait_policy())
}

#[tokio::test]
async fn a_codex_fallback_does_not_renew_the_retry_budget() {
    assert_one_wait(
        "invalid_encrypted_content",
        simple_user_plan(),
        |broker, sleeper| {
            let provider = CodexResponsesProvider::new(codex_config(), broker)
                .unwrap()
                .with_retry_sleeper(sleeper);
            Box::new(provider)
        },
    )
    .await;
}

/// Epochs that change each time somebody reads them.
#[derive(Default)]
struct ChangingEpochs(AtomicU64);

impl EpochProvider for ChangingEpochs {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            policy_epoch: PolicyEpoch::new(self.0.fetch_add(1, Ordering::Relaxed) + 1),
            ..EpochSnapshot::default()
        }
    }
}

#[tokio::test]
async fn a_repeated_codex_compaction_keeps_its_epochs() {
    let compacted = json!({
        "output": [{"type": "compaction", "id": "cmp_1", "encrypted_content": "enc"}]
    });
    let broker = Arc::new(StreamingMockBroker::new(vec![
        busy_response(),
        sse_response(&compacted.to_string()),
    ]));
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = CodexResponsesProvider::new(codex_config(), broker.clone())
        .unwrap()
        .with_epoch_provider(Arc::new(ChangingEpochs::default()))
        .with_retry_sleeper(Arc::new(RecordingSleeper::new(clock)));

    provider
        .compact_remote(&simple_user_plan(), &CodexCompactionOptions::new())
        .await
        .unwrap();

    let epochs: Vec<PolicyEpoch> = broker
        .captured_requests()
        .iter()
        .map(|request| request.policy_epoch)
        .collect();
    assert_eq!(epochs, [PolicyEpoch::new(1), PolicyEpoch::new(1)]);
}

#[tokio::test]
async fn an_exhausted_quota_is_not_retried() {
    for (code, request_count) in [("insufficient_quota", 1), ("rate_limit_exceeded", 2)] {
        let body = json!({"error": {"code": code, "message": "limit"}}).to_string();
        let broker = Arc::new(StreamingMockBroker::new(vec![
            error_response(429, BTreeMap::new(), &body),
            sse_response(&responses_text_sse("resp_1", "Done")),
        ]));
        let clock = Arc::new(FixedClock::new(1_700_000_000_000));
        let provider = OpenAiResponsesProvider::new(responses_config(), broker.clone())
            .unwrap()
            .with_retry_sleeper(Arc::new(RecordingSleeper::new(clock)));

        let (tx, _rx) = mpsc::channel(32);
        let result = provider.stream_turn_typed(simple_user_plan(), tx).await;
        assert_eq!(result.is_ok(), request_count == 2, "code={code}");
        assert_eq!(
            broker.captured_requests().len(),
            request_count,
            "code={code}"
        );
    }
}

fn text_block(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn image_block(blob_ref: &BlobRef) -> ContentBlock {
    ContentBlock::ImageRef {
        blob_ref: blob_ref.clone(),
        media_type: "image/png".to_owned(),
    }
}

fn tool_call(number: u64, native_id: &str) -> ContentBlock {
    ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: Some(ProviderCallId::new(native_id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: "screenshot".to_owned(),
        arguments_json: json!({}),
    })
}

fn tool_result(number: u64, native_id: &str, content_blocks: Vec<ContentBlock>) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: Some(ProviderCallId::new(native_id).unwrap()),
        provider_item_id: None,
        tool_name: "screenshot".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks,
                details_json: Value::Null,
                is_error: false,
                artifacts: Vec::new(),
            },
        },
    })
}

/// The plan after a reply to `encoded`, which was the request of `plan`.
fn next_plan(plan: &ProviderRequestPlan, encoded: &EncodedResponsesRequest) -> ProviderRequestPlan {
    let mut next = plan.clone();
    let reply_id = u64::try_from(plan.messages.len()).unwrap() + 1;
    next.messages.extend([
        sample_message(reply_id, MessageRole::Assistant, vec![text_block("Done")]),
        sample_message(reply_id + 1, MessageRole::User, vec![text_block("Next")]),
    ]);
    next.continuation = Some(Continuation {
        connection_epoch: ConnectionEpoch::initial(),
        remote_conversation_id: None,
        previous_response_id: Some("resp_previous".to_owned()),
        acknowledged_input: encoded.covered_entries.clone(),
        projection_digest: encoded.next_projection_digest.clone(),
        delivered_injection_ids: Some(BTreeSet::new()),
        expires_at_unix_ms: None,
    });
    next
}

#[test]
fn an_image_that_became_available_replaces_its_placeholder() {
    let png = b"\x89PNG\r\n\x1a\nlate".to_vec();
    let late_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png));
    let lost_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"lost"));
    let without_images = InMemoryImagePayloadResolver::new();
    let mut with_image = InMemoryImagePayloadResolver::new();
    with_image.insert(late_ref.clone(), png);

    let images = vec![image_block(&late_ref), image_block(&lost_ref)];
    let user_images = vec![sample_message(1, MessageRole::User, images.clone())];
    let tool_images = vec![
        sample_message(1, MessageRole::User, vec![text_block("Look")]),
        sample_message(2, MessageRole::Assistant, vec![tool_call(1, "call_1")]),
        sample_message(3, MessageRole::Tool, vec![tool_result(1, "call_1", images)]),
    ];
    let config = responses_config();
    let encode = |plan: &ProviderRequestPlan, options: &EncodeOptions<'_>| {
        encode_responses_request_with_options(&config, plan, options).unwrap()
    };
    let changed = RequestReplayStrategy::CanonicalFullHistoryFallback {
        reason: FallbackReason::ProjectionDigestMismatch,
    };

    for messages in [user_images, tool_images] {
        let first_plan = sample_plan(messages);
        let first = encode(&first_plan, &EncodeOptions::new(1));
        let second_plan = next_plan(&first_plan, &first);

        let still_missing = EncodeOptions::new(1).with_image_resolver(&without_images);
        let unchanged = encode(&second_plan, &still_missing);
        assert_eq!(unchanged.strategy, RequestReplayStrategy::Continuation);

        let available = EncodeOptions::new(1).with_image_resolver(&with_image);
        let second = encode(&second_plan, &available);
        assert_eq!(second.strategy, changed);
        assert!(second.body.to_string().contains("data:image/png;base64,"));

        let third_plan = next_plan(&second_plan, &second);
        let third = encode(&third_plan, &available);
        assert_eq!(third.strategy, RequestReplayStrategy::Continuation);
        assert!(!third.body.to_string().contains("data:image/png;base64,"));

        let other_detail = available.with_image_detail(ImageDetail::High);
        assert_eq!(encode(&third_plan, &other_detail).strategy, changed);
    }
}

#[test]
fn chat_sends_tool_images_after_the_last_reply_with_their_call() {
    let mut resolver = InMemoryImagePayloadResolver::new();
    let mut add_image = |bytes: &[u8]| {
        let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(bytes));
        resolver.insert(blob_ref.clone(), bytes.to_vec());
        image_block(&blob_ref)
    };
    let first_result = tool_result(1, "call_a", vec![add_image(b"one"), add_image(b"two")]);
    let second_result = tool_result(2, "call_b", vec![add_image(b"three")]);
    let plan = sample_plan(vec![
        sample_message(1, MessageRole::User, vec![text_block("Look")]),
        sample_message(
            2,
            MessageRole::Assistant,
            vec![tool_call(1, "call_a"), tool_call(2, "call_b")],
        ),
        sample_message(3, MessageRole::User, vec![first_result]),
        sample_message(4, MessageRole::User, vec![second_result]),
    ]);

    let options = EncodeOptions::new(1).with_image_resolver(&resolver);
    let encoded =
        encode_chat_completions_request_with_options(&chat_config(), &plan, &options).unwrap();
    let messages = encoded.body["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "user"]);

    let image_types: Vec<&str> = messages[4]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| part["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        image_types,
        ["text", "image_url", "image_url", "text", "image_url"]
    );
    let label = |index: usize| messages[4]["content"][index]["text"].as_str().unwrap();
    assert!(label(0).contains("call_a"));
    assert!(label(3).contains("call_b"));
}
