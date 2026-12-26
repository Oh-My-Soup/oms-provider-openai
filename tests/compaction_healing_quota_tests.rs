//! Comprehensive tests for `OpenAI` Responses remote compaction (`/v1/responses/compact`),
//! `ServiceTier` & `CacheRetention` wire mapping across Responses and Codex, streaming markup
//! healing (`StreamMarkupHealer`) & degenerate thinking-loop detection (`ThinkingLoopDetector`),
//! and `OpenAiQuotaFetcher` / `ProviderQuotaSnapshot` (`x-ratelimit-*` headers and Codex
//! `ChatGPT` `OAuth` usage/reset endpoints).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CacheRetention, CanonicalMessage, ContentBlock,
    ContentDigest, CredentialScope, HttpBrokerRequest, HttpBrokerResponse, MessageRole,
    ModelRequestOptions, PromptCacheRoutingKey, ProviderAccountAffinity, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult, RedirectPolicy, ReplayMode,
    RunId, SecretHandleId, ServiceTier, SessionId, TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, ChatGptAccountId, CodexResponsesConfig, CodexResponsesProvider,
    ContinuationPolicy, DEFAULT_CODEX_BASE_URL, DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT,
    DEFAULT_OPENAI_RESPONSES_ENDPOINT, EncodeOptions, FixedClock, HarmonySurface,
    InMemoryReplayPayloadStore, LogicalCallIdAllocator, MAX_OPENAI_PROMPT_CACHE_KEY_LEN,
    MAX_QUOTA_RESPONSE_BYTES, OpenAiChatCompletionsConfig, OpenAiChatCompletionsProvider,
    OpenAiError, OpenAiQuotaFetcher, OpenAiQuotaFetcherConfig, OpenAiResponsesConfig,
    OpenAiResponsesProvider, PROVIDER_MODULE_ID, ParseContext, QuotaSource, QuotaStatus, QuotaUnit,
    ReplayPayloadStore, ResponsesCompactionItem, ResponsesCompactionOptions,
    ResponsesCompactionReplayPayload, RetryPolicy, RetrySleeper, StreamGuardConfig,
    StreamHealConfig, ThinkingLoopConfig, ThinkingLoopKind, codex_headers,
    encode_codex_responses_request_with_options, encode_responses_compaction_request,
    encode_responses_request_with_options, map_openai_cache_retention, map_openai_service_tier,
    normalize_canonical_codex_usage_base_url, normalize_openai_prompt_cache_key,
    parse_chat_completions_body_with_guard, parse_chat_completions_stream_with_guard,
    parse_codex_reset_credits_json, parse_codex_usage_json, parse_openai_cache_retention,
    parse_openai_duration_ms, parse_openai_service_tier, parse_rate_limit_headers,
    parse_responses_body_with_guard, parse_responses_compaction_response, parse_responses_stream,
    parse_responses_stream_with_guard, pick_soonest_expiring_credit,
    resolve_codex_reset_credits_consume_endpoint, resolve_codex_reset_credits_endpoint,
    resolve_codex_usage_endpoint, resolve_responses_compact_endpoint,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};

// ============================================================================
// Self-Contained Scoped Loopback Broker Fixture
// ============================================================================

#[derive(Clone)]
struct RegisteredTestSecret {
    value: String,
    allowed_origins: Vec<String>,
    allowed_paths: Vec<String>,
    scope: Option<CredentialScope>,
    allowed_methods: Vec<String>,
}

#[derive(Default)]
struct LoopbackCredentialBroker {
    secrets: Mutex<BTreeMap<SecretHandleId, RegisteredTestSecret>>,
}

impl LoopbackCredentialBroker {
    fn new() -> Self {
        Self::default()
    }

    fn register_secret(
        &self,
        handle: SecretHandleId,
        value: impl Into<String>,
        allowed_origins: Vec<String>,
        allowed_paths: Vec<String>,
        scope: CredentialScope,
        allowed_methods: &[&str],
    ) {
        self.secrets.lock().unwrap().insert(
            handle,
            RegisteredTestSecret {
                value: value.into(),
                allowed_origins,
                allowed_paths,
                scope: Some(scope),
                allowed_methods: allowed_methods
                    .iter()
                    .map(|method| (*method).to_owned())
                    .collect(),
            },
        );
    }
}

fn split_http_url(url: &str) -> Result<(String, String, String), SdkError> {
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        SdkError::InvalidArgument(format!("loopback broker requires http://: {url}"))
    })?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (
            rest.get(..idx).unwrap_or_default().to_owned(),
            rest.get(idx..).unwrap_or("/").to_owned(),
        ),
        None => (rest.to_owned(), "/".to_owned()),
    };
    let origin = format!("http://{host_port}");
    Ok((origin, host_port, path))
}

#[async_trait]
impl HttpCredentialBroker for LoopbackCredentialBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "LoopbackCredentialBroker only supports streaming requests".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let (origin, host_port, path) = split_http_url(&req.url)?;
        let mut headers = req.headers.clone();

        if let Some(ref handle) = req.secret_handle {
            let entry = self
                .secrets
                .lock()
                .unwrap()
                .get(handle)
                .cloned()
                .ok_or_else(|| SdkError::NotFound(format!("unknown secret handle: {handle}")))?;
            if !entry
                .allowed_origins
                .iter()
                .any(|allowed| allowed == &origin)
            {
                return Err(SdkError::CapabilityDenied(format!(
                    "origin `{origin}` not allowed"
                )));
            }
            if !entry
                .allowed_paths
                .iter()
                .any(|prefix| path.starts_with(prefix))
            {
                return Err(SdkError::CapabilityDenied(format!(
                    "path `{path}` not allowed"
                )));
            }
            if !entry
                .allowed_methods
                .iter()
                .any(|method| method.eq_ignore_ascii_case(&req.method))
            {
                return Err(SdkError::CapabilityDenied(format!(
                    "method `{}` not allowed",
                    req.method
                )));
            }
            if req.redirect_policy != RedirectPolicy::DenyAll {
                return Err(SdkError::CapabilityDenied(
                    "redirect policy exceeds DenyAll".to_owned(),
                ));
            }
            if entry.scope.as_ref() != req.credential_scope.as_ref() {
                return Err(SdkError::CapabilityDenied(
                    "credential scope mismatch".to_owned(),
                ));
            }
            if let Some(ref header_name) = req.credential_header {
                let prefix = req.credential_prefix.as_deref().unwrap_or("");
                headers.insert(header_name.clone(), format!("{prefix}{}", entry.value));
            }
        }

        let mut stream = TcpStream::connect(&host_port)
            .await
            .map_err(|err| SdkError::connection_lost(err.to_string()))?;

        let mut wire = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            req.method,
            path,
            host_port,
            req.body.len()
        );
        for (name, value) in &headers {
            wire.push_str(name);
            wire.push_str(": ");
            wire.push_str(value);
            wire.push_str("\r\n");
        }
        wire.push_str("\r\n");
        stream
            .write_all(wire.as_bytes())
            .await
            .map_err(|err| SdkError::connection_lost(err.to_string()))?;
        stream
            .write_all(&req.body)
            .await
            .map_err(|err| SdkError::connection_lost(err.to_string()))?;
        stream
            .flush()
            .await
            .map_err(|err| SdkError::connection_lost(err.to_string()))?;

        let mut raw_response = Vec::new();
        stream
            .read_to_end(&mut raw_response)
            .await
            .map_err(|err| SdkError::connection_lost(err.to_string()))?;

        let header_end = raw_response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .ok_or_else(|| SdkError::Internal("malformed mock HTTP response".to_owned()))?;
        let head = String::from_utf8_lossy(raw_response.get(..header_end).unwrap_or_default());
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap_or_default();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or(500);
        let mut resp_headers = BTreeMap::new();
        for line in lines {
            if let Some((name, val)) = line.split_once(':') {
                resp_headers.insert(name.trim().to_ascii_lowercase(), val.trim().to_owned());
            }
        }

        if (300..400).contains(&status) && req.redirect_policy == RedirectPolicy::DenyAll {
            return Err(SdkError::CapabilityDenied(format!(
                "redirect HTTP {status} denied by RedirectPolicy::DenyAll"
            )));
        }

        let body_bytes = raw_response
            .get(header_end.saturating_add(4)..)
            .unwrap_or_default()
            .to_vec();
        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            if !body_bytes.is_empty() {
                drop(tx.send(Ok(body_bytes)).await);
            }
        });

        Ok(HttpBrokerStreamResponse {
            status,
            headers: resp_headers,
            final_url: req.url,
            redirect_count: 0,
            chunks: rx,
        })
    }
}

// ============================================================================
// Local TCP Loopback HTTP/1.1 Mock Server Fixture
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct MockHttpReply {
    status_line: &'static str,
    headers: Vec<(&'static str, &'static str)>,
    body: Vec<u8>,
}

struct LocalMockServer {
    base_url: String,
    captured: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl LocalMockServer {
    async fn start(replies: Vec<MockHttpReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://127.0.0.1:{}", addr.port());
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        let queue = Arc::new(Mutex::new(VecDeque::from(replies)));

        let handle = tokio::spawn(async move {
            loop {
                let next_reply = queue.lock().unwrap().pop_front();
                let Some(reply) = next_reply else {
                    break;
                };
                let Ok((mut socket, _peer)) = listener.accept().await else {
                    break;
                };
                let captured_req = read_http_request(&mut socket).await;
                captured_clone.lock().unwrap().push(captured_req);

                let mut head = format!("HTTP/1.1 {}\r\n", reply.status_line);
                for (name, value) in &reply.headers {
                    head.push_str(name);
                    head.push_str(": ");
                    head.push_str(value);
                    head.push_str("\r\n");
                }
                write!(
                    head,
                    "Content-Length: {}\r\nConnection: close\r\n\r\n",
                    reply.body.len()
                )
                .unwrap();
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.write_all(&reply.body).await.unwrap();
                socket.flush().await.unwrap();
            }
        });

        Self {
            base_url,
            captured,
            handle,
        }
    }

    fn captured(&self) -> Vec<CapturedHttpRequest> {
        self.captured.lock().unwrap().clone()
    }

    async fn finish(self) {
        self.handle.await.unwrap();
    }
}

async fn read_http_request(socket: &mut TcpStream) -> CapturedHttpRequest {
    let mut raw = Vec::new();
    let mut scratch = [0u8; 4096];
    let header_end = loop {
        let bytes_read = socket.read(&mut scratch).await.unwrap();
        assert!(bytes_read > 0, "unexpected EOF while reading HTTP headers");
        raw.extend_from_slice(&scratch[..bytes_read]);
        if let Some(pos) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos;
        }
    };

    let header_text = std::str::from_utf8(&raw[..header_end]).unwrap();
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().unwrap();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap().to_owned();
    let path = parts.next().unwrap().to_owned();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
        }
    }

    let content_length: usize = headers
        .get("content-length")
        .and_then(|val| val.parse().ok())
        .unwrap_or(0);
    let body_start = header_end + 4;
    while raw.len().saturating_sub(body_start) < content_length {
        let bytes_read = socket.read(&mut scratch).await.unwrap();
        if bytes_read == 0 {
            break;
        }
        raw.extend_from_slice(&scratch[..bytes_read]);
    }
    let body = raw[body_start..body_start + content_length].to_vec();

    CapturedHttpRequest {
        method,
        path,
        headers,
        body,
    }
}

struct InstantSleeper;

#[async_trait]
impl RetrySleeper for InstantSleeper {
    async fn sleep(&self, _duration: Duration) {}
}

type QueuedHttpReply = (u16, BTreeMap<String, String>, Vec<u8>);

struct QueuedBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<QueuedHttpReply>>,
}

impl QueuedBroker {
    fn new(responses: Vec<QueuedHttpReply>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("expected streaming path".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        let (status, headers, body) = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("QueuedBroker ran out of responses");
        let (tx, rx) = mpsc::channel(1);
        if !body.is_empty() {
            tx.try_send(Ok(body)).unwrap();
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

fn user_message(entry_id: u64, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn assistant_message(entry_id: u64, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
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
        cache_routing_key: Some(PromptCacheRoutingKey::new("session-cache-key-main").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-main").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan-main"),
    }
}

fn sample_parse_ctx(config: &OpenAiResponsesConfig) -> ParseContext {
    ParseContext {
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"digest"),
        compatibility_key: config.compatibility_key(),
        delivered_injection_ids: std::collections::BTreeSet::new(),
        now_unix_ms: 1_700_000_000_000,
        continuation_policy: ContinuationPolicy::Enabled {
            ttl_ms: Some(60_000),
        },
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// 1. OpenAI Responses Remote Compaction (`/v1/responses/compact`)
// ============================================================================

#[test]
fn responses_compact_endpoint_resolution_handles_bases_v1_responses_and_queries() {
    assert_eq!(resolve_responses_compact_endpoint(""), "");
    assert_eq!(resolve_responses_compact_endpoint("   "), "");
    assert_eq!(
        resolve_responses_compact_endpoint("https://api.openai.com"),
        DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://api.openai.com/v1/"),
        DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://api.openai.com/v1/responses"),
        DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://api.openai.com/v1/responses/compact"),
        DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT
    );
    assert_eq!(
        resolve_responses_compact_endpoint(
            "https://proxy.example.com/v1/responses?api-version=2025-04-01"
        ),
        "https://proxy.example.com/v1/responses/compact?api-version=2025-04-01"
    );

    let affinity = ProviderAccountAffinity::new("acct-compact").unwrap();
    let handle = SecretHandleId::new("openai-compact-handle").unwrap();
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    );
    assert_eq!(
        cfg.effective_compact_endpoint(),
        DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT
    );

    let custom_cfg = cfg
        .clone()
        .with_compact_endpoint_url("https://gateway.example.com/custom/compact");
    assert_eq!(
        custom_cfg.effective_compact_endpoint(),
        "https://gateway.example.com/custom/compact"
    );
    assert!(custom_cfg.validate().is_ok());

    for bad_compact_url in [
        "",
        "   ",
        "ftp://api.openai.com/v1/responses/compact",
        "https://api.openai.com/v1/responses/compact\r\nX-Evil: 1",
    ] {
        let invalid = cfg.clone().with_compact_endpoint_url(bad_compact_url);
        assert!(
            matches!(invalid.validate(), Err(OpenAiError::InvalidConfig(_))),
            "expected invalid compact_endpoint_url `{bad_compact_url:?}` to fail closed"
        );
    }
}

#[tokio::test]
async fn responses_remote_compaction_roundtrips_over_scoped_broker_and_replays_encrypted_item_verbatim()
 {
    let raw_secret = "sk-responses-compact-isolated-secret";
    let verbatim_compaction_item = r#"{"type":"compaction", "id":"cmp_opaque_1", "created_by":"openai", "encrypted_content":"enc_compact_payload_\u0041"}"#;
    let compact_reply_json = format!(
        r#"{{"id":"resp_cmp_01","object":"response.compaction","output":[{verbatim_compaction_item},{{"type":"message","role":"assistant","content":[{{"type":"output_text","text":"Retained context summary."}}]}},{{"type":"reasoning","id":"rs_ignored","summary":[]}}],"usage":{{"input_tokens":1200,"output_tokens":250,"input_tokens_details":{{"cached_tokens":800}}}}}}"#
    );
    let follow_up_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_after_compact\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Continued cleanly.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_after_compact\",\"status\":\"completed\",\"usage\":{\"input_tokens\":300,\"output_tokens\":20}}}\n\n"
    );

    let server = LocalMockServer::start(vec![
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![
                ("Content-Type", "application/json"),
                ("X-RateLimit-Limit-Requests", "500"),
                ("X-RateLimit-Remaining-Requests", "499"),
                ("X-RateLimit-Reset-Requests", "120ms"),
            ],
            body: compact_reply_json.into_bytes(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            body: follow_up_sse.as_bytes().to_vec(),
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("acct-responses-compact").unwrap();
    let secret_handle = SecretHandleId::new("openai-responses-compact-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        raw_secret,
        vec![server.base_url.clone()],
        vec![
            "/v1/responses".to_owned(),
            "/v1/responses/compact".to_owned(),
        ],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
        &["POST"],
    );

    // Even if config allows SameOriginOnly on turns, compaction requests MUST enforce DenyAll.
    let cfg = OpenAiResponsesConfig::new(
        format!("{}/v1/responses", server.base_url),
        "gpt-5.4",
        affinity.clone(),
        secret_handle.clone(),
    )
    .with_instructions_override("Base system instructions.")
    .with_redirect_policy(RedirectPolicy::SameOriginOnly);

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = OpenAiResponsesProvider::new(cfg.clone(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_replay_store(replay_store.clone());

    let plan = sample_plan(vec![
        user_message(1, "Original long history message"),
        assistant_message(2, "Original detailed answer"),
    ]);
    let compact_opts = ResponsesCompactionOptions::new()
        .with_extra_instructions("Preserve design decisions.")
        .with_operation_id("op-responses-compact");

    // Verify `build_compaction_http_request` strictly sets `RedirectPolicy::DenyAll`.
    let encoded_check = encode_responses_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(replay_store.as_ref()),
        &compact_opts,
    )
    .unwrap();
    let built_http = provider
        .build_compaction_http_request(&encoded_check, &plan)
        .unwrap();
    assert_eq!(built_http.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(built_http.method, "POST");
    assert_eq!(
        built_http.url,
        format!("{}/v1/responses/compact", server.base_url)
    );
    assert!(!built_http.headers.contains_key("authorization"));

    let compacted = provider.compact_remote(&plan, &compact_opts).await.unwrap();

    assert!(!format!("{cfg:?}").contains(raw_secret));
    assert!(!format!("{compacted:?}").contains(raw_secret));
    assert_eq!(compacted.response_id.as_deref(), Some("resp_cmp_01"));
    assert_eq!(compacted.replacement_history.len(), 2);
    assert_eq!(
        compacted.compaction_item,
        ResponsesCompactionItem::EncryptedCompaction {
            id: Some("cmp_opaque_1".to_owned()),
            encrypted_content: "enc_compact_payload_A".to_owned(),
            created_by: Some("openai".to_owned()),
        }
    );
    assert_eq!(
        compacted.verbatim_items.get(&0).map(String::as_str),
        Some(verbatim_compaction_item)
    );
    let usage = compacted.usage.expect("compaction usage must be parsed");
    assert_eq!(usage.input_tokens, 1200);
    assert_eq!(usage.output_tokens, 250);
    assert_eq!(usage.cached_input_tokens, 800);

    // Rate-limit headers from `/v1/responses/compact` were captured into `last_quota_snapshot`.
    let quota = provider
        .last_quota_snapshot()
        .expect("compaction rate-limit headers must populate last_quota_snapshot");
    let req_window = quota.window("requests").expect("requests quota window");
    assert_eq!(req_window.limit, Some(500.0));
    assert_eq!(req_window.remaining, Some(499.0));
    assert_eq!(req_window.resets_at_unix_ms, Some(1_700_000_000_120));

    let attachment = compacted
        .replay_attachment
        .expect("NativeCompaction ReplayAttachment must be persisted");
    assert_eq!(attachment.replay_mode, ReplayMode::NativeCompaction);
    assert_eq!(attachment.covered_entries, vec![1, 2]);
    let stored_bytes = replay_store.load_bytes(&attachment.payload_ref).unwrap();
    let decoded_payload: ResponsesCompactionReplayPayload =
        serde_json::from_slice(&stored_bytes).unwrap();
    assert_eq!(
        decoded_payload.operation_id.as_deref(),
        Some("op-responses-compact")
    );

    // Next full-history turn (under DenyAll) replaces compacted prefix `[1, 2]` with verbatim
    // compaction item and encodes only the new follow-up message `3`.
    let turn_two_cfg = cfg.clone().with_redirect_policy(RedirectPolicy::DenyAll);
    let turn_two_provider = OpenAiResponsesProvider::new(turn_two_cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_500)))
        .with_replay_store(replay_store.clone());

    let mut turn_two_plan = sample_plan(vec![
        user_message(1, "Original long history message"),
        assistant_message(2, "Original detailed answer"),
        user_message(3, "Follow-up after compaction"),
    ]);
    turn_two_plan.turn_id = TurnId::new(2);
    turn_two_plan.replay_attachments = vec![attachment.clone()];

    let constraints = turn_two_provider.compute_projection_constraints(&turn_two_plan);
    assert!(
        !constraints.protected_spans.is_empty(),
        "NativeCompaction attachment must register a protected span"
    );

    let (tx, _rx) = mpsc::channel(16);
    let turn_two_res = turn_two_provider
        .stream_turn_typed(turn_two_plan, tx)
        .await
        .unwrap();
    assert_eq!(
        turn_two_res.response_id.as_deref(),
        Some("resp_after_compact")
    );

    let captured = server.captured();
    server.finish().await;

    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0].method, "POST");
    assert_eq!(captured[0].path, "/v1/responses/compact");
    assert_eq!(
        captured[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-responses-compact-isolated-secret")
    );
    assert_eq!(
        captured[0]
            .headers
            .get("x-client-request-id")
            .map(String::as_str),
        Some("op-responses-compact")
    );
    let compact_req_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(compact_req_body["model"], "gpt-5.4");
    assert_eq!(
        compact_req_body["instructions"],
        "Base system instructions.\n\nPreserve design decisions."
    );
    assert_eq!(
        compact_req_body["prompt_cache_key"],
        "session-cache-key-main"
    );
    assert!(compact_req_body.get("stream").is_none());

    // Turn 2 wire bytes must preserve the encrypted compaction JSON verbatim and omit entry 1.
    let turn_two_raw = String::from_utf8(captured[1].body.clone()).unwrap();
    assert!(
        turn_two_raw.contains(verbatim_compaction_item),
        "turn 2 must replay encrypted compaction item verbatim: {turn_two_raw}"
    );
    assert!(
        !turn_two_raw.contains("Original long history message"),
        "compacted prefix messages must not be duplicated when NativeCompaction applies"
    );
    assert!(turn_two_raw.contains("Follow-up after compaction"));

    // Pruned transcript (only entry 3 chaining off parent_entry_id = 2) prepends verbatim item.
    let mut pruned_plan = sample_plan(vec![user_message(3, "After pruned prefix")]);
    pruned_plan.replay_attachments = vec![attachment.clone()];
    let pruned_encoded = encode_responses_request_with_options(
        &cfg,
        &pruned_plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(replay_store.as_ref()),
    )
    .unwrap();
    let pruned_raw = String::from_utf8(pruned_encoded.body_bytes().unwrap()).unwrap();
    assert!(pruned_raw.contains(verbatim_compaction_item));
    assert!(pruned_raw.contains("After pruned prefix"));

    // Cross-account / cross-model isolation: incompatible key must NEVER replay encrypted
    // compaction ciphertext or downgrade it to plaintext; falls back cleanly to canonical history.
    let mut other_account_cfg = cfg;
    other_account_cfg.account_affinity = ProviderAccountAffinity::new("acct-other").unwrap();
    let mut cross_plan = sample_plan(vec![
        user_message(1, "Original long history message"),
        assistant_message(2, "Original detailed answer"),
        user_message(3, "Follow-up after compaction"),
    ]);
    cross_plan.replay_attachments = vec![attachment];
    let cross_encoded = encode_responses_request_with_options(
        &other_account_cfg,
        &cross_plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(replay_store.as_ref()),
    )
    .unwrap();
    let cross_raw = String::from_utf8(cross_encoded.body_bytes().unwrap()).unwrap();
    assert!(!cross_raw.contains("enc_compact_payload"));
    assert!(cross_raw.contains("Original long history message"));
}

#[tokio::test]
async fn responses_remote_compaction_supports_summary_opaque_items_retries_and_denies_redirects() {
    let opaque_json =
        r#"{"type":"compaction_checkpoint","id":"chk_9","opaque_payload":"opaque_state_v2"}"#;
    let summary_body = json!({
        "id": "cmp_sum_1",
        "output": [
            { "type": "compaction_summary", "id": "sum_1", "summary": "Condensed thread", "encrypted_content": "enc_s1" }
        ]
    });
    let opaque_body = format!(r#"{{"id":"cmp_opq_1","output":[{opaque_json}]}}"#);

    let server = LocalMockServer::start(vec![
        MockHttpReply {
            status_line: "503 Service Unavailable",
            headers: vec![("Content-Type", "application/json")],
            body: br#"{"error":{"code":"server_overloaded","message":"retry"}}"#.to_vec(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: serde_json::to_vec(&summary_body).unwrap(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: opaque_body.into_bytes(),
        },
        MockHttpReply {
            status_line: "302 Found",
            headers: vec![("Location", "https://evil.example/steal")],
            body: Vec::new(),
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("acct-compact-variants").unwrap();
    let secret_handle = SecretHandleId::new("openai-compact-variants-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "sk-compact-variants-secret",
        vec![server.base_url.clone()],
        vec!["/v1/responses/compact".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
        &["POST"],
    );

    let cfg = OpenAiResponsesConfig::new(
        format!("{}/v1/responses", server.base_url),
        "gpt-5.4",
        affinity,
        secret_handle,
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(3));
    let provider = OpenAiResponsesProvider::new(cfg.clone(), broker)
        .unwrap()
        .with_retry_sleeper(Arc::new(InstantSleeper));

    let plan = sample_plan(vec![user_message(1, "Compact me")]);

    // 503 retries cleanly and returns CompactionSummary.
    let summary_res = provider
        .compact_remote(
            &plan,
            &ResponsesCompactionOptions::new().with_previous_response_id("resp_prev_7"),
        )
        .await
        .unwrap();
    assert_eq!(
        summary_res.compaction_item,
        ResponsesCompactionItem::CompactionSummary {
            id: Some("sum_1".to_owned()),
            summary: Some("Condensed thread".to_owned()),
            encrypted_content: Some("enc_s1".to_owned()),
        }
    );

    // Forward-compatible opaque compaction item preserves exact raw JSON.
    let opaque_res = provider
        .compact_remote(&plan, &ResponsesCompactionOptions::new())
        .await
        .unwrap();
    assert_eq!(
        opaque_res.compaction_item,
        ResponsesCompactionItem::Opaque {
            item_type: "compaction_checkpoint".to_owned(),
            id: Some("chk_9".to_owned()),
            raw_json: opaque_json.to_owned(),
        }
    );

    // HTTP 302 redirect fails closed under RedirectPolicy::DenyAll!
    let redirect_err = provider
        .compact_remote(&plan, &ResponsesCompactionOptions::new())
        .await
        .expect_err("302 redirect on /v1/responses/compact must be denied");
    assert!(matches!(redirect_err, OpenAiError::Broker(_)));

    let captured = server.captured();
    server.finish().await;
    assert_eq!(captured.len(), 4);
    let first_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(first_body["previous_response_id"], "resp_prev_7");

    // Fail-closed validation on malformed responses and invalid options.
    let encoded = encode_responses_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();
    for bad_payload in [
        br#"{"output":[{"type":"compaction","id":"empty","encrypted_content":""}]}"#.as_slice(),
        br#"{"output":[{"type":"message","role":"assistant","content":[]}]}"#.as_slice(),
        br#"{"id":"no_output"}"#.as_slice(),
    ] {
        assert!(matches!(
            parse_responses_compaction_response(bad_payload, TurnId::new(1), &encoded, None),
            Err(OpenAiError::MalformedResponse(_))
        ));
    }
    assert!(matches!(
        parse_responses_compaction_response(
            br#"{"error":{"code":"bad_request","message":"rejected"}}"#,
            TurnId::new(1),
            &encoded,
            None,
        ),
        Err(OpenAiError::ProviderResponseFailed { ref code, .. })
            if code.as_deref() == Some("bad_request")
    ));
    assert!(matches!(
        encode_responses_compaction_request(
            &cfg,
            &plan,
            &EncodeOptions::new(1_700_000_000_000),
            &ResponsesCompactionOptions::new().with_operation_id("bad\r\nheader"),
        ),
        Err(OpenAiError::InvalidConfig(_))
    ));
}

// ============================================================================
// 2. Service Tiers (`/fast`, `/ultrafast`, `/slow`) & Cache Retention
// ============================================================================

#[test]
fn service_tier_and_cache_retention_parsers_and_prompt_cache_key_normalization() {
    assert_eq!(
        parse_openai_service_tier("/fast").unwrap(),
        ServiceTier::Fast
    );
    assert_eq!(
        parse_openai_service_tier("priority").unwrap(),
        ServiceTier::Fast
    );
    assert_eq!(
        parse_openai_service_tier("/ultrafast").unwrap(),
        ServiceTier::UltraFast
    );
    assert_eq!(
        parse_openai_service_tier("ultra_fast").unwrap(),
        ServiceTier::UltraFast
    );
    assert_eq!(
        parse_openai_service_tier("/slow").unwrap(),
        ServiceTier::Slow
    );
    assert_eq!(
        parse_openai_service_tier("flex").unwrap(),
        ServiceTier::Slow
    );
    assert_eq!(
        parse_openai_service_tier("default").unwrap(),
        ServiceTier::Default
    );
    assert!(parse_openai_service_tier("hyper").is_err());

    assert_eq!(map_openai_service_tier(ServiceTier::Fast), Some("priority"));
    assert_eq!(
        map_openai_service_tier(ServiceTier::UltraFast),
        Some("ultrafast")
    );
    assert_eq!(map_openai_service_tier(ServiceTier::Slow), Some("flex"));
    assert_eq!(map_openai_service_tier(ServiceTier::Default), None);

    assert_eq!(
        parse_openai_cache_retention("ephemeral").unwrap(),
        CacheRetention::Ephemeral
    );
    assert_eq!(
        parse_openai_cache_retention("in_memory").unwrap(),
        CacheRetention::Ephemeral
    );
    assert_eq!(
        parse_openai_cache_retention("persistent").unwrap(),
        CacheRetention::Persistent
    );
    assert_eq!(
        parse_openai_cache_retention("24h").unwrap(),
        CacheRetention::Persistent
    );
    assert_eq!(
        parse_openai_cache_retention("none").unwrap(),
        CacheRetention::Default
    );
    assert!(parse_openai_cache_retention("forever").is_err());

    assert_eq!(
        map_openai_cache_retention(CacheRetention::Ephemeral),
        Some("in_memory")
    );
    assert_eq!(
        map_openai_cache_retention(CacheRetention::Persistent),
        Some("24h")
    );
    assert_eq!(map_openai_cache_retention(CacheRetention::Default), None);

    assert_eq!(normalize_openai_prompt_cache_key("   "), None);
    let exact_64 = "k".repeat(MAX_OPENAI_PROMPT_CACHE_KEY_LEN);
    assert_eq!(
        normalize_openai_prompt_cache_key(&exact_64).as_deref(),
        Some(exact_64.as_str())
    );
    let long_key = "workspace-branch-session-".repeat(5);
    let normalized = normalize_openai_prompt_cache_key(&long_key).unwrap();
    assert_eq!(normalized.len(), MAX_OPENAI_PROMPT_CACHE_KEY_LEN);
    assert!(normalized.starts_with("pc_"));
    assert_eq!(
        normalize_openai_prompt_cache_key(&long_key).as_deref(),
        Some(normalized.as_str())
    );
}

#[test]
fn responses_and_codex_wire_service_tier_cache_retention_and_normalized_prompt_cache_key() {
    let affinity = ProviderAccountAffinity::new("acct-tiers").unwrap();
    let handle = SecretHandleId::new("handle-tiers").unwrap();
    let long_cache_key = "session-key-exceeding-sixty-four-characters-".repeat(3);
    let mut plan = sample_plan(vec![user_message(1, "Hello")]);
    plan.cache_routing_key = Some(PromptCacheRoutingKey::new(long_cache_key.clone()).unwrap());
    let expected_cache_key = normalize_openai_prompt_cache_key(&long_cache_key).unwrap();

    // 1. OpenAI Responses config defaults apply even without explicit ModelRequestOptions.
    let resp_cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    )
    .with_service_tier(ServiceTier::Fast)
    .with_cache_retention(CacheRetention::Persistent);

    let default_encoded = encode_responses_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
    )
    .unwrap();
    assert_eq!(default_encoded.body["service_tier"], "priority");
    assert_eq!(default_encoded.body["prompt_cache_retention"], "24h");
    assert_eq!(default_encoded.body["prompt_cache_key"], expected_cache_key);

    // Per-request ModelRequestOptions overrides config defaults across /ultrafast and /slow.
    for (tier, expected_tier, retention, expected_retention) in [
        (
            ServiceTier::UltraFast,
            "ultrafast",
            CacheRetention::Ephemeral,
            "in_memory",
        ),
        (ServiceTier::Slow, "flex", CacheRetention::Persistent, "24h"),
    ] {
        let req_opts = ModelRequestOptions::new()
            .with_service_tier(tier)
            .with_cache_retention(retention);
        let encoded = encode_responses_request_with_options(
            &resp_cfg,
            &plan,
            &EncodeOptions::new(1_700_000_000_000).with_request_options(&req_opts),
        )
        .unwrap();
        assert_eq!(encoded.body["service_tier"], expected_tier);
        assert_eq!(encoded.body["prompt_cache_retention"], expected_retention);
        assert_eq!(encoded.body["prompt_cache_key"], expected_cache_key);
    }

    // 2. OpenAI Codex config defaults & per-request overrides wire both body AND routing hint.
    let codex_cfg = CodexResponsesConfig::new("gpt-5.4", affinity, handle)
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral);
    let broker = Arc::new(LoopbackCredentialBroker::new());
    let codex_provider = CodexResponsesProvider::new(codex_cfg.clone(), broker).unwrap();

    let codex_default = encode_codex_responses_request_with_options(
        &codex_cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
    )
    .unwrap();
    assert_eq!(codex_default.body["service_tier"], "flex");
    assert_eq!(codex_default.body["prompt_cache_retention"], "in_memory");
    assert_eq!(codex_default.body["prompt_cache_key"], expected_cache_key);
    let codex_http_default = codex_provider
        .build_http_request(&codex_default, &plan, None)
        .unwrap();
    assert_eq!(
        codex_http_default
            .headers
            .get(codex_headers::ROUTING_HINT)
            .map(String::as_str),
        Some("model=gpt-5.4;tier=flex")
    );

    let ultrafast_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::UltraFast)
        .with_cache_retention(CacheRetention::Persistent);
    let codex_override = encode_codex_responses_request_with_options(
        &codex_cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000).with_request_options(&ultrafast_opts),
    )
    .unwrap();
    assert_eq!(codex_override.body["service_tier"], "ultrafast");
    assert_eq!(codex_override.body["prompt_cache_retention"], "24h");
    let codex_http_override = codex_provider
        .build_http_request(&codex_override, &plan, None)
        .unwrap();
    assert_eq!(
        codex_http_override
            .headers
            .get(codex_headers::ROUTING_HINT)
            .map(String::as_str),
        Some("model=gpt-5.4;tier=ultrafast")
    );
}

// ============================================================================
// 3. Stream Healing (`StreamMarkupHealer`) & Thinking Loop Detection
// ============================================================================

fn healing_guard() -> StreamGuardConfig {
    StreamGuardConfig::new()
        .with_stream_heal(Some(StreamHealConfig::new()))
        .with_thinking_loop(Some(ThinkingLoopConfig::new()))
        .with_heal_dsml_tool_arguments(true)
        .with_reject_unhealed_harmony_leak(true)
}

async fn parse_healed_responses_stream(
    sse: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_responses_stream_with_guard(sse, ctx, id_alloc, event_tx, healing_guard()).await
}

fn streamed_text(events: &[ProviderEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_answer_about_control_markup_arrives_unchanged_by_default() {
    let answer = "Harmony opens with <|start|>, prompts use <thinking> tags and DeepSeek writes <|DSML|invoke> tags.\nLast line.";
    let call_args = json!({ "path": "notes.md", "content": answer });
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let affinity = ProviderAccountAffinity::new("acct-verbatim").unwrap();
    let secret = SecretHandleId::new("handle-verbatim").unwrap();

    let responses_sse = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({ "type": "response.output_text.delta", "output_index": 0, "delta": answer }),
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_verbatim",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": answer }]
                    },
                    {
                        "type": "function_call",
                        "id": "fc_verbatim",
                        "call_id": "call_verbatim",
                        "name": "write_file",
                        "arguments": call_args.to_string()
                    }
                ]
            }
        })
    );
    let chat_sse = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({
            "id": "chat_verbatim",
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "delta": {
                    "content": answer,
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_verbatim",
                        "function": { "name": "write_file", "arguments": call_args.to_string() }
                    }]
                }
            }]
        })
    );
    let broker = |sse: String| {
        Arc::new(QueuedBroker::new(vec![(
            200,
            sse_headers.clone(),
            sse.into_bytes(),
        )]))
    };

    let responses = OpenAiResponsesProvider::new(
        OpenAiResponsesConfig::new(
            DEFAULT_OPENAI_RESPONSES_ENDPOINT,
            "gpt-5.4",
            affinity.clone(),
            secret.clone(),
        ),
        broker(responses_sse.clone()),
    )
    .unwrap();
    let codex = CodexResponsesProvider::new(
        CodexResponsesConfig::new("gpt-5.4", affinity.clone(), secret.clone()),
        broker(responses_sse),
    )
    .unwrap();
    let chat = OpenAiChatCompletionsProvider::new(
        OpenAiChatCompletionsConfig::new("https://api.openai.com/v1", "gpt-4.1", affinity, secret),
        broker(chat_sse),
    )
    .unwrap();

    for (api, provider) in [
        ("responses", AnyOpenAiProvider::from(responses)),
        ("codex", AnyOpenAiProvider::from(codex)),
        ("chat", AnyOpenAiProvider::from(chat)),
    ] {
        let (tx, rx) = mpsc::channel(64);
        let result = provider
            .stream_turn_typed(sample_plan(vec![user_message(1, "Explain")]), tx)
            .await
            .unwrap();

        assert_eq!(streamed_text(&drain_events(rx).await), answer, "{api}");
        assert!(
            result.assistant_content.contains(&ContentBlock::Text {
                text: answer.to_owned(),
            }),
            "{api}"
        );
        assert_eq!(result.tool_calls[0].arguments_json, call_args, "{api}");
    }
}

#[tokio::test]
async fn responses_stream_and_body_heal_harmony_and_dsml_while_preserving_fenced_code() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-heal").unwrap(),
        SecretHandleId::new("handle-heal").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();

    let raw_leaked_full = concat!(
        "<|channel|>analysis<|message|>Hidden plan.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>",
        "Visible answer.\n",
        "<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\">ls</｜DSML｜invoke></｜DSML｜function_calls>",
        "```text\nliteral <|end|> and <think>stay</think>\n```"
    );

    // Split across small UTF-8-safe slices so Harmony and fullwidth DSML tokens span multiple deltas.
    let mut sse = String::from(
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_healed\",\"status\":\"in_progress\"}}\n\n",
    );
    let chars: Vec<char> = raw_leaked_full.chars().collect();
    for piece in chars.chunks(5) {
        let delta: String = piece.iter().collect();
        let frame = json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": delta,
        });
        writeln!(sse, "event: response.output_text.delta\ndata: {frame}\n").unwrap();
    }
    // Include raw unhealed text in `output_text.done` and `response.completed` to prove it never overwrites healed text.
    let done_frame = json!({
        "type": "response.output_text.done",
        "output_index": 0,
        "text": raw_leaked_full,
    });
    let completed_frame = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_healed",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": raw_leaked_full }]
            }]
        }
    });
    writeln!(
        sse,
        "event: response.output_text.done\ndata: {done_frame}\n"
    )
    .unwrap();
    writeln!(sse, "event: response.completed\ndata: {completed_frame}\n").unwrap();

    let (tx, rx) = mpsc::channel(128);
    let result = parse_healed_responses_stream(sse.as_bytes(), &ctx, &id_alloc, &tx)
        .await
        .unwrap();
    drop(tx);
    let events = drain_events(rx).await;

    let streamed_reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    let streamed_text: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(streamed_reasoning, "Hidden plan.");
    assert!(streamed_text.contains("Visible answer."));
    assert!(!streamed_text.contains("DSML"));
    assert!(!streamed_text.contains("<|channel|>"));
    assert!(!streamed_text.contains("<|start|>"));
    assert!(streamed_text.contains("```text\nliteral <|end|> and <think>stay</think>\n```"));
    assert!(result.assistant_content.contains(&ContentBlock::Reasoning {
        text: "Hidden plan.".to_owned(),
        signature: None,
    }));
    assert!(result.assistant_content.contains(&ContentBlock::Text {
        text: streamed_text.clone(),
    }));

    // Non-streaming JSON body applies identical healing.
    let body_json = serde_json::to_vec(&completed_frame["response"]).unwrap();
    let (body_tx, body_rx) = mpsc::channel(32);
    let body_result =
        parse_responses_body_with_guard(&body_json, &ctx, &id_alloc, &body_tx, healing_guard())
            .await
            .unwrap();
    drop(body_tx);
    let body_events = drain_events(body_rx).await;
    assert!(body_events.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta == "Hidden plan."
    )));
    assert_eq!(body_result.assistant_content, result.assistant_content);
}

#[tokio::test]
async fn responses_and_chat_strip_dsml_argument_leaks_and_reject_harmony_leaks() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-arg-heal").unwrap(),
        SecretHandleId::new("handle-arg-heal").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();

    // 1. DSML parameter tail leak inside valid JSON string argument is healed cleanly.
    let dsml_arg_sse = format!(
        "event: response.completed\ndata: {}\n\n",
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_dsml_arg",
                "status": "completed",
                "output": [{
                    "type": "function_call",
                    "id": "fc_dsml",
                    "call_id": "call_dsml_1",
                    "name": "read_file",
                    "arguments": "{\"path\":\"src/lib.rs</｜DSML｜parameter>\"}"
                }]
            }
        })
    );
    let (tx, _rx) = mpsc::channel(16);
    let healed_call = parse_healed_responses_stream(dsml_arg_sse.as_bytes(), &ctx, &id_alloc, &tx)
        .await
        .unwrap();
    assert_eq!(
        healed_call.tool_calls[0].arguments_json,
        json!({ "path": "src/lib.rs" })
    );

    // 2. Chat Completions heals DSML tool argument tail identically.
    let chat_dsml_sse = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({
            "id": "chat_dsml_arg",
            "choices": [{
                "finish_reason": "tool_calls",
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_chat_dsml",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"Cargo.toml</｜DSML｜parameter>\"}"
                        }
                    }]
                }
            }]
        })
    );
    let (chat_tx, _chat_rx) = mpsc::channel(16);
    let chat_healed = parse_chat_completions_stream_with_guard(
        chat_dsml_sse.as_bytes(),
        &ctx,
        &id_alloc,
        &chat_tx,
        None,
        healing_guard(),
    )
    .await
    .unwrap();
    assert_eq!(
        chat_healed.tool_calls[0].arguments_json,
        json!({ "path": "Cargo.toml" })
    );

    // 3. Trailing Harmony leak past parsed JSON end in tool arguments fails closed with
    // `HarmonyLeakDetected` and emits zero `ToolCallProposed` events.
    let harmony_arg_sse = format!(
        "event: response.completed\ndata: {}\n\n",
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_harmony_arg",
                "status": "completed",
                "output": [{
                    "type": "function_call",
                    "id": "fc_harm",
                    "call_id": "call_harm_1",
                    "name": "read_file",
                    "arguments": "{\"path\":\"a.rs\"} commentary to=functions.bash"
                }]
            }
        })
    );
    let (harm_tx, harm_rx) = mpsc::channel(16);
    let harm_err = parse_responses_stream(harmony_arg_sse.as_bytes(), &ctx, &id_alloc, &harm_tx)
        .await
        .expect_err("trailing Harmony leak in tool arguments must fail closed");
    drop(harm_tx);
    let harm_events = drain_events(harm_rx).await;
    assert!(harm_err.is_harmony_leak_detected());
    assert!(matches!(
        harm_err,
        OpenAiError::HarmonyLeakDetected(ref det) if det.surface == HarmonySurface::ToolArg
    ));
    assert!(!harm_events.iter().any(|ev| matches!(
        ev,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 4. Residual unhealed Harmony marker cascade in visible prose fails closed only when the
    // caller asks for it.
    let cascade_sse = format!(
        "event: response.completed\ndata: {}\n\n",
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_cascade",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "commentary to=functions.bash code echo hi to=functions.read_file"
                    }]
                }]
            }
        })
    );
    let (cas_tx, _cas_rx) = mpsc::channel(16);
    let cas_err = parse_healed_responses_stream(cascade_sse.as_bytes(), &ctx, &id_alloc, &cas_tx)
        .await
        .expect_err("unhealed Harmony cascade must fail closed");
    assert!(matches!(
        cas_err,
        OpenAiError::HarmonyLeakDetected(ref det) if det.surface == HarmonySurface::AssistantText
    ));

    let (opt_tx, _opt_rx) = mpsc::channel(16);
    let opt_res = parse_responses_stream(cascade_sse.as_bytes(), &ctx, &id_alloc, &opt_tx)
        .await
        .unwrap();
    assert_eq!(opt_res.finish_reason, ProviderFinishReason::Stop);
}

#[tokio::test]
async fn responses_codex_and_chat_abort_on_degenerate_thinking_loop_without_retrying_or_proposing_tools()
 {
    let repeated_unit = "Let me reconsider the exact same step again. ";
    let mut responses_sse = String::from(
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_loop\",\"status\":\"in_progress\"}}\n\n",
    );
    for _ in 0..16 {
        let frame = json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "delta": repeated_unit,
        });
        writeln!(
            responses_sse,
            "event: response.reasoning_summary_text.delta\ndata: {frame}\n"
        )
        .unwrap();
    }
    let completed_loop_frame = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_loop",
            "status": "completed",
            "output": [{
                "type": "function_call",
                "id": "fc_never",
                "call_id": "call_never",
                "name": "dangerous_tool",
                "arguments": "{}"
            }]
        }
    });
    writeln!(
        responses_sse,
        "event: response.completed\ndata: {completed_loop_frame}\n"
    )
    .unwrap();

    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);

    // 1. OpenAI Responses provider catches exact-cycle thinking loop mid-stream, never retries,
    // and never proposes tool calls.
    let resp_broker = Arc::new(QueuedBroker::new(vec![(
        200,
        sse_headers.clone(),
        responses_sse.as_bytes().to_vec(),
    )]));
    let resp_cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-loop").unwrap(),
        SecretHandleId::new("handle-loop").unwrap(),
    );
    let resp_provider = OpenAiResponsesProvider::new(resp_cfg.clone(), resp_broker.clone())
        .unwrap()
        .with_thinking_loop_config(Some(ThinkingLoopConfig::new()));
    let (tx_r, rx_r) = mpsc::channel(64);
    let err_r = resp_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Think")]), tx_r)
        .await
        .expect_err("degenerate thinking loop must abort Responses turn");
    let events_r = drain_events(rx_r).await;
    assert!(err_r.is_thinking_loop_detected());
    assert!(matches!(
        err_r,
        OpenAiError::ThinkingLoopDetected {
            kind: Some(ThinkingLoopKind::ExactCycle),
            ..
        }
    ));
    assert!(err_r.thinking_loop_detection().is_some());
    assert_eq!(resp_broker.captured().len(), 1);
    assert!(!events_r.iter().any(|ev| matches!(
        ev,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // ThinkingLoopDetector is off by default, so the same turn completes.
    let resp_broker_off = Arc::new(QueuedBroker::new(vec![(
        200,
        sse_headers.clone(),
        responses_sse.as_bytes().to_vec(),
    )]));
    let resp_provider_off = OpenAiResponsesProvider::new(resp_cfg, resp_broker_off).unwrap();
    let (tx_off, _rx_off) = mpsc::channel(64);
    let ok_off = resp_provider_off
        .stream_turn_typed(sample_plan(vec![user_message(1, "Think")]), tx_off)
        .await
        .unwrap();
    assert_eq!(ok_off.tool_calls.len(), 1);

    // 2. Codex provider catches leaked thinking loop inside `output_text.delta` (healed via
    // StreamMarkupHealer into ThinkingLoopDetector!).
    let mut leaked_loop_sse = String::from(
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_codex_loop\",\"status\":\"in_progress\",\"store\":false}}\n\n",
    );
    leaked_loop_sse.push_str(
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"<think>\"}\n\n",
    );
    for _ in 0..16 {
        let frame = json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": repeated_unit,
        });
        writeln!(
            leaked_loop_sse,
            "event: response.output_text.delta\ndata: {frame}\n"
        )
        .unwrap();
    }
    leaked_loop_sse.push_str(
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_codex_loop\",\"status\":\"completed\",\"store\":false}}\n\n",
    );

    let codex_broker = Arc::new(QueuedBroker::new(vec![(
        200,
        sse_headers.clone(),
        leaked_loop_sse.into_bytes(),
    )]));
    let codex_cfg = CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-codex-loop").unwrap(),
        SecretHandleId::new("handle-codex-loop").unwrap(),
    );
    let codex_provider = CodexResponsesProvider::new(codex_cfg, codex_broker)
        .unwrap()
        .with_stream_heal_config(Some(StreamHealConfig::new()))
        .with_thinking_loop_config(Some(ThinkingLoopConfig::new()));
    let (tx_c, _rx_c) = mpsc::channel(64);
    let err_c = codex_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Think")]), tx_c)
        .await
        .expect_err("leaked thinking loop must abort Codex turn");
    assert!(err_c.is_thinking_loop_detected());

    // 3. Chat Completions catches degenerate `reasoning_content` loop via AnyOpenAiProvider.
    let mut chat_loop_sse = String::new();
    for _ in 0..16 {
        let chat_frame = json!({
            "id": "chat_loop",
            "choices": [{ "delta": { "reasoning_content": repeated_unit } }]
        });
        writeln!(chat_loop_sse, "data: {chat_frame}\n").unwrap();
    }
    chat_loop_sse.push_str("data: [DONE]\n\n");

    let chat_broker = Arc::new(QueuedBroker::new(vec![(
        200,
        sse_headers,
        chat_loop_sse.into_bytes(),
    )]));
    let chat_cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1",
        "gpt-4.1",
        ProviderAccountAffinity::new("acct-chat-loop").unwrap(),
        SecretHandleId::new("handle-chat-loop").unwrap(),
    );
    let any_provider =
        AnyOpenAiProvider::from(OpenAiChatCompletionsProvider::new(chat_cfg, chat_broker).unwrap())
            .with_stream_guard(healing_guard());
    let (tx_chat, _rx_chat) = mpsc::channel(64);
    let err_chat = any_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Think")]), tx_chat)
        .await
        .expect_err("degenerate reasoning_content loop must abort Chat Completions turn");
    assert!(err_chat.is_thinking_loop_detected());
}

// ============================================================================
// 4. `OpenAiQuotaFetcher` & `ProviderQuotaSnapshot`
// ============================================================================

#[tokio::test]
async fn rate_limit_headers_parse_openai_counters_durations_zero_allowance_and_codex_windows() {
    assert_eq!(parse_openai_duration_ms("500ms"), Some(500));
    assert_eq!(parse_openai_duration_ms("7.66s"), Some(7_660));
    assert_eq!(parse_openai_duration_ms("6m0s"), Some(360_000));
    assert_eq!(parse_openai_duration_ms("1h2m3s"), Some(3_723_000));
    assert_eq!(parse_openai_duration_ms("2d4h"), Some(187_200_000));
    assert_eq!(parse_openai_duration_ms("1500us"), Some(2));
    assert_eq!(parse_openai_duration_ms("2000µs"), Some(2));
    assert_eq!(parse_openai_duration_ms(""), None);
    assert_eq!(parse_openai_duration_ms("invalid"), None);

    let now = 1_700_000_000_000u64;

    // Mixed-case standard OpenAI `x-ratelimit-*` headers.
    let headers = BTreeMap::from([
        ("X-RateLimit-Limit-Requests".to_owned(), "1000".to_owned()),
        (
            "X-RateLimit-Remaining-Requests".to_owned(),
            "900".to_owned(),
        ),
        ("X-RateLimit-Reset-Requests".to_owned(), "6m0s".to_owned()),
        ("x-ratelimit-limit-tokens".to_owned(), "200000".to_owned()),
        (
            "x-ratelimit-remaining-tokens".to_owned(),
            "10000".to_owned(),
        ),
        ("x-ratelimit-reset-tokens".to_owned(), "7.66s".to_owned()),
    ]);
    let snap = parse_rate_limit_headers(&headers, now, Some(200)).unwrap();
    assert_eq!(snap.provider, "openai");
    assert_eq!(snap.source, QuotaSource::RateLimitHeaders);
    assert_eq!(snap.allowed, Some(true));
    assert_eq!(snap.limit_reached, Some(false));
    assert_eq!(snap.overall_status(), QuotaStatus::Warning);

    let req_win = snap.window("requests").unwrap();
    assert_eq!(req_win.unit, QuotaUnit::Requests);
    assert_eq!(req_win.used, Some(100.0));
    assert_eq!(req_win.limit, Some(1000.0));
    assert_eq!(req_win.remaining, Some(900.0));
    assert_eq!(req_win.used_fraction, Some(0.1));
    assert_eq!(req_win.resets_at_unix_ms, Some(now + 360_000));
    assert_eq!(req_win.status, QuotaStatus::Ok);

    let tok_win = snap.window("tokens").unwrap();
    assert_eq!(tok_win.unit, QuotaUnit::Tokens);
    assert_eq!(tok_win.used_fraction, Some(0.95));
    assert_eq!(tok_win.resets_at_unix_ms, Some(now + 7_660));
    assert_eq!(tok_win.status, QuotaStatus::Warning);

    // Zero-allowance 429 headers report Exhausted cleanly without dividing by zero.
    let zero_headers = BTreeMap::from([
        ("x-ratelimit-limit-requests".to_owned(), "0".to_owned()),
        ("x-ratelimit-remaining-requests".to_owned(), "0".to_owned()),
        ("x-ratelimit-limit-req-minute".to_owned(), "0".to_owned()),
        ("retry-after".to_owned(), "30".to_owned()),
    ]);
    let zero_snap = parse_rate_limit_headers(&zero_headers, now, Some(429)).unwrap();
    assert!(zero_snap.is_exhausted());
    assert_eq!(zero_snap.retry_after_ms, Some(30_000));
    assert_eq!(
        zero_snap.window("requests").unwrap().status,
        QuotaStatus::Exhausted
    );
    assert_eq!(
        zero_snap.window("req-minute").unwrap().status,
        QuotaStatus::Exhausted
    );

    // Codex `x-codex-{primary,secondary}-*` headers downgrade 100% to Warning on 2xx responses.
    let codex_hdrs = BTreeMap::from([
        ("x-codex-primary-used-percent".to_owned(), "100".to_owned()),
        (
            "x-codex-primary-window-minutes".to_owned(),
            "300".to_owned(),
        ),
        (
            "x-codex-primary-reset-at".to_owned(),
            "1700018000".to_owned(),
        ),
        (
            "x-codex-secondary-used-percent".to_owned(),
            "42.5".to_owned(),
        ),
        (
            "x-codex-secondary-window-minutes".to_owned(),
            "10080".to_owned(),
        ),
        (
            "x-codex-secondary-reset-at".to_owned(),
            "1700604800000".to_owned(),
        ),
    ]);
    let codex_snap = parse_rate_limit_headers(&codex_hdrs, now, Some(200)).unwrap();
    assert_eq!(codex_snap.provider, "openai-codex");
    assert_eq!(codex_snap.source, QuotaSource::CodexRateLimitHeaders);
    let primary = codex_snap.window("openai-codex:primary").unwrap();
    assert_eq!(primary.label, "5 hours");
    assert_eq!(primary.window_duration_ms, Some(18_000_000));
    assert_eq!(primary.resets_at_unix_ms, Some(1_700_018_000_000));
    assert_eq!(primary.status, QuotaStatus::Warning);
    let secondary = codex_snap.window("openai-codex:secondary").unwrap();
    assert_eq!(secondary.label, "7 days");
    assert_eq!(secondary.used, Some(42.5));
    assert_eq!(secondary.resets_at_unix_ms, Some(1_700_604_800_000));
    assert_eq!(secondary.status, QuotaStatus::Ok);

    // Live capture on `AnyOpenAiProvider` from a streaming turn response.
    let mut sse_hdrs = codex_hdrs;
    sse_hdrs.insert("content-type".to_owned(), "text/event-stream".to_owned());
    let live_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_q1\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"ok\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_q1\",\"status\":\"completed\",\"store\":false}}\n\n"
    );
    let broker = Arc::new(QueuedBroker::new(vec![(
        200,
        sse_hdrs,
        live_sse.as_bytes().to_vec(),
    )]));
    let any_codex = AnyOpenAiProvider::from(
        CodexResponsesProvider::new(
            CodexResponsesConfig::new(
                "gpt-5.4",
                ProviderAccountAffinity::new("acct-live-q").unwrap(),
                SecretHandleId::new("handle-live-q").unwrap(),
            ),
            broker,
        )
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(now))),
    );
    assert!(any_codex.last_quota_snapshot().is_none());
    let (tx, _rx) = mpsc::channel(16);
    any_codex
        .stream_turn_typed(sample_plan(vec![user_message(1, "Hi")]), tx)
        .await
        .unwrap();
    let captured_snap = any_codex
        .last_quota_snapshot()
        .expect("Codex response headers must be captured on provider");
    assert_eq!(captured_snap.provider, "openai-codex");
    assert_eq!(
        captured_snap.window("openai-codex:secondary").unwrap().used,
        Some(42.5)
    );
}

#[tokio::test]
async fn codex_quota_fetcher_parses_usage_credit_overage_spend_cap_and_reset_credits_over_scoped_broker()
 {
    // Verify canonical Codex usage URL normalization protects against streaming proxies.
    assert_eq!(
        normalize_canonical_codex_usage_base_url(None),
        DEFAULT_CODEX_BASE_URL
    );
    assert_eq!(
        normalize_canonical_codex_usage_base_url(Some(
            "https://chatgpt.com/backend-api/codex/responses"
        )),
        "https://chatgpt.com/backend-api"
    );
    assert_eq!(
        normalize_canonical_codex_usage_base_url(Some("https://chat.openai.com/backend-api/codex")),
        "https://chat.openai.com/backend-api"
    );
    assert_eq!(
        normalize_canonical_codex_usage_base_url(Some("https://proxy.example.com/backend-api")),
        DEFAULT_CODEX_BASE_URL
    );
    assert_eq!(
        resolve_codex_usage_endpoint("https://chatgpt.com/backend-api/codex/responses"),
        "https://chatgpt.com/backend-api/wham/usage"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://chatgpt.com/backend-api/codex"),
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint("https://chatgpt.com/backend-api"),
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume"
    );

    let now = 1_700_000_000_000u64;
    let raw_oauth_token = "eyJ.codex-quota-oauth-secret.sig";

    let usage_payload = json!({
        "plan_type": "pro",
        "rate_limit": {
            "allowed": false,
            "limit_reached": true,
            "primary_window": {
                "used_percent": 100,
                "limit_window_seconds": 18000,
                "reset_after_seconds": 3600
            },
            "secondary_window": {
                "used_percent": 62.5,
                "limit_window_seconds": 604_800,
                "reset_at": 1_700_500_000
            }
        },
        "additional_rate_limits": [
            {
                "limit_name": "GPT-5.3-Codex-Spark",
                "metered_feature": "codex_bengalfox",
                "rate_limit": {
                    "allowed": false,
                    "limit_reached": true,
                    "primary_window": {
                        "used_percent": 100,
                        "limit_window_seconds": 18000,
                        "reset_after_seconds": 1800
                    }
                }
            }
        ],
        "credits": {
            "has_credits": true,
            "unlimited": false,
            "overage_limit_reached": false,
            "balance": "42.75"
        },
        "spend_control": {
            "reached": false,
            "individual_limit": {
                "unit": "credits",
                "used": 15.0,
                "limit": 100.0,
                "remaining": 85.0,
                "reset_after_seconds": 86400
            }
        },
        "rate_limit_reset_credits": {
            "available_count": 3
        }
    });

    let reset_credits_payload = json!({
        "available_count": 2,
        "credits": [
            {
                "id": "RateLimitResetCredit_late",
                "reset_type": "codex_rate_limits",
                "status": "available",
                "expires_at": "2026-12-30T00:00:00Z",
                "title": "Later credit"
            },
            {
                "id": "RateLimitResetCredit_used",
                "reset_type": "codex_rate_limits",
                "status": "redeemed",
                "expires_at": "2026-12-26T00:00:00Z",
                "redeemed_at": "2026-12-24T00:00:00Z"
            },
            {
                "id": "RateLimitResetCredit_soon",
                "reset_type": "codex_rate_limits",
                "status": "available",
                "expires_at": "2026-12-27T00:00:00Z",
                "title": "Soonest credit"
            }
        ]
    });

    let consume_ok_payload = json!({ "code": "reset" });
    let consume_noop_payload = json!({ "code": "already_redeemed" });

    let server = LocalMockServer::start(vec![
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: serde_json::to_vec(&usage_payload).unwrap(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: serde_json::to_vec(&reset_credits_payload).unwrap(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: serde_json::to_vec(&consume_ok_payload).unwrap(),
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            body: serde_json::to_vec(&consume_noop_payload).unwrap(),
        },
        MockHttpReply {
            status_line: "302 Found",
            headers: vec![("Location", "https://evil.example/oauth")],
            body: Vec::new(),
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("acct-codex-quota").unwrap();
    let secret_handle = SecretHandleId::new("codex-quota-oauth-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        raw_oauth_token,
        vec![server.base_url.clone()],
        vec![
            "/backend-api/wham/usage".to_owned(),
            "/backend-api/wham/rate-limit-reset-credits".to_owned(),
            "/backend-api/wham/rate-limit-reset-credits/consume".to_owned(),
        ],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
        &["GET", "POST"],
    );

    let cfg = OpenAiQuotaFetcherConfig::with_base_url(
        format!("{}/backend-api", server.base_url),
        affinity,
        secret_handle,
    )
    .with_chatgpt_account_id(ChatGptAccountId::new("acct_quota_42").unwrap());
    assert!(!format!("{cfg:?}").contains(raw_oauth_token));
    assert!(!format!("{cfg:?}").contains("acct_quota_42"));

    let fetcher = OpenAiQuotaFetcher::new(cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(now)));

    let snapshot = fetcher.fetch_codex_usage().await.unwrap();
    assert_eq!(snapshot.provider, "openai-codex");
    assert_eq!(snapshot.source, QuotaSource::CodexUsageEndpoint);
    assert_eq!(snapshot.plan_type.as_deref(), Some("pro"));
    // Paid credits cover overage past the spent 5h plan window -> account remains usable!
    assert!(snapshot.credit_overage);
    assert_eq!(snapshot.allowed, Some(true));
    assert_eq!(snapshot.limit_reached, Some(false));
    assert_eq!(snapshot.overall_status(), QuotaStatus::Warning);

    let primary = snapshot.window("openai-codex:primary").unwrap();
    assert_eq!(primary.label, "5 hours");
    assert_eq!(primary.status, QuotaStatus::Warning);
    assert_eq!(primary.resets_at_unix_ms, Some(now + 3_600_000));

    let secondary = snapshot.window("openai-codex:secondary").unwrap();
    assert_eq!(secondary.label, "7 days");
    assert_eq!(secondary.used, Some(62.5));
    assert_eq!(secondary.resets_at_unix_ms, Some(1_700_500_000_000));
    assert_eq!(secondary.status, QuotaStatus::Ok);

    // Spark meter is model-scoped and Exhausted, without marking the account-wide status Exhausted.
    let spark = snapshot.window("openai-codex:spark:primary").unwrap();
    assert_eq!(spark.label, "5 hours (Spark)");
    assert_eq!(spark.tier.as_deref(), Some("spark"));
    assert_eq!(spark.model_scope.as_deref(), Some("GPT-5.3-Codex-Spark"));
    assert_eq!(spark.status, QuotaStatus::Exhausted);

    // Spend cap window parsed in Credits.
    let spend = snapshot.window("openai-codex:spend-cap").unwrap();
    assert_eq!(spend.unit, QuotaUnit::Credits);
    assert_eq!(spend.used, Some(15.0));
    assert_eq!(spend.limit, Some(100.0));
    assert_eq!(spend.remaining, Some(85.0));
    assert_eq!(spend.status, QuotaStatus::Ok);

    let credits = snapshot.credits.as_ref().unwrap();
    assert!(credits.has_credits);
    assert_eq!(credits.balance, Some(42.75));

    // Reset credits synchronized from detail endpoint (available_count updated 3 -> 2, redeemed filtered).
    let reset = snapshot.reset_credits.as_ref().unwrap();
    assert_eq!(reset.available_count, 2);
    assert_eq!(reset.credits.len(), 2);
    let soonest = pick_soonest_expiring_credit(&reset.credits).unwrap();
    assert_eq!(soonest.id, "RateLimitResetCredit_soon");

    // Redeem soonest credit and verify business outcome parsing.
    let consume_ok = fetcher
        .consume_codex_reset_credit(&soonest.id, "redeem-uuid-1")
        .await
        .unwrap();
    assert!(consume_ok.ok);
    assert_eq!(consume_ok.code, "reset");
    assert_eq!(consume_ok.status, 200);

    let consume_dup = fetcher
        .consume_codex_reset_credit(&soonest.id, "redeem-uuid-1")
        .await
        .unwrap();
    assert!(!consume_dup.ok);
    assert_eq!(consume_dup.code, "already_redeemed");

    // Invalid reset tokens fail closed before touching the broker.
    assert!(matches!(
        fetcher
            .consume_codex_reset_credit("bad\r\nid", "req-1")
            .await,
        Err(OpenAiError::InvalidConfig(_))
    ));
    assert!(matches!(
        fetcher.consume_codex_reset_credit("cred-1", "   ").await,
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Redirect on usage endpoint fails closed under RedirectPolicy::DenyAll.
    let redirect_err = fetcher
        .fetch_codex_usage()
        .await
        .expect_err("302 redirect on /wham/usage must be denied");
    assert!(matches!(redirect_err, OpenAiError::Broker(_)));

    let captured = server.captured();
    server.finish().await;
    assert_eq!(captured.len(), 5);
    assert_eq!(captured[0].method, "GET");
    assert_eq!(captured[0].path, "/backend-api/wham/usage");
    assert_eq!(
        captured[0].headers.get("authorization").map(String::as_str),
        Some("Bearer eyJ.codex-quota-oauth-secret.sig")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::ACCOUNT_ID)
            .map(String::as_str),
        Some("acct_quota_42")
    );
    assert_eq!(captured[1].method, "GET");
    assert_eq!(
        captured[1].path,
        "/backend-api/wham/rate-limit-reset-credits"
    );
    assert_eq!(captured[2].method, "POST");
    assert_eq!(
        captured[2].path,
        "/backend-api/wham/rate-limit-reset-credits/consume"
    );
    let consume_req_body: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert_eq!(consume_req_body["credit_id"], "RateLimitResetCredit_soon");
    assert_eq!(consume_req_body["redeem_request_id"], "redeem-uuid-1");
    assert_eq!(consume_req_body["account_id"], "acct_quota_42");

    // Direct parser validation: empty payload fails closed; standalone reset credit list parses.
    assert!(matches!(
        parse_codex_usage_json(b"{}", now),
        Err(OpenAiError::MalformedResponse(_))
    ));
    let parsed_list =
        parse_codex_reset_credits_json(&serde_json::to_vec(&reset_credits_payload).unwrap())
            .unwrap();
    assert_eq!(parsed_list.available_count, 2);
    assert_eq!(parsed_list.credits.len(), 3);
}

// ============================================================================
// Compaction Replay, Reasoning Fallback, Quota Bounds, and Stream Isolation Regression Tests
// ============================================================================

#[test]
fn native_compaction_replay_skips_non_matching_attachments_to_select_matching_checkpoint() {
    let affinity = ProviderAccountAffinity::new("acct-multi-compact").unwrap();
    let handle = SecretHandleId::new("handle-multi-compact").unwrap();
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity,
        handle,
    );
    let replay_store = InMemoryReplayPayloadStore::new();
    let encode_opts = EncodeOptions::new(1_700_000_000_000).with_replay_store(&replay_store);

    let persist_compaction = |entries: Vec<CanonicalMessage>, turn: u64, item_json: &str| {
        let mut plan = sample_plan(entries);
        plan.turn_id = TurnId::new(turn);
        let encoded = encode_responses_compaction_request(
            &cfg,
            &plan,
            &encode_opts,
            &ResponsesCompactionOptions::new(),
        )
        .unwrap();
        let body = format!(r#"{{"id":"resp_cmp_{turn}","output":[{item_json}]}}"#);
        parse_responses_compaction_response(
            body.as_bytes(),
            TurnId::new(turn),
            &encoded,
            Some(&replay_store),
        )
        .unwrap()
        .replay_attachment
        .expect("compaction attachment persisted")
    };

    let earlier_item =
        r#"{"type":"compaction", "id":"cmp_earlier", "encrypted_content":"enc_earlier_v1"}"#;
    let newer_item =
        r#"{"type":"compaction", "id":"cmp_newer", "encrypted_content":"enc_newer_v2"}"#;
    let stale_branch_item =
        r#"{"type":"compaction", "id":"cmp_stale", "encrypted_content":"enc_stale_branch"}"#;

    let earlier_attachment = persist_compaction(
        vec![user_message(1, "Turn 1"), assistant_message(2, "Reply 1")],
        1,
        earlier_item,
    );
    let newer_attachment = persist_compaction(
        vec![
            user_message(1, "Turn 1"),
            assistant_message(2, "Reply 1"),
            user_message(3, "Turn 2"),
            assistant_message(4, "Reply 2"),
        ],
        2,
        newer_item,
    );
    let stale_branch_attachment = persist_compaction(
        vec![
            user_message(90, "Other branch"),
            assistant_message(91, "Other branch reply"),
        ],
        3,
        stale_branch_item,
    );

    // Pruned transcript starting at entry 5 (parent_entry_id == Some(4)):
    // Earlier/stale non-matching attachments before OR after `newer_attachment` must never abort
    // the search or discard `best_match`.
    for ordering in [
        vec![earlier_attachment.clone(), newer_attachment.clone()],
        vec![newer_attachment.clone(), earlier_attachment.clone()],
        vec![
            stale_branch_attachment.clone(),
            earlier_attachment.clone(),
            newer_attachment.clone(),
        ],
        vec![
            newer_attachment.clone(),
            stale_branch_attachment.clone(),
            earlier_attachment.clone(),
        ],
    ] {
        let mut pruned_plan = sample_plan(vec![user_message(5, "Follow-up after prune")]);
        pruned_plan.replay_attachments = ordering;
        let encoded =
            encode_responses_request_with_options(&cfg, &pruned_plan, &encode_opts).unwrap();
        let raw = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        assert!(
            raw.contains(newer_item),
            "pruned transcript must replay matching newer compaction verbatim: {raw}"
        );
        assert!(!raw.contains("cmp_earlier"));
        assert!(!raw.contains("cmp_stale"));
        assert!(raw.contains("Follow-up after prune"));
    }

    // Unpruned transcript [1..=5] with a stale/branch attachment placed before OR after valid
    // prefix attachments must still select the most comprehensive matching attachment [1..=4].
    for ordering in [
        vec![
            stale_branch_attachment.clone(),
            earlier_attachment.clone(),
            newer_attachment.clone(),
        ],
        vec![
            newer_attachment,
            stale_branch_attachment,
            earlier_attachment,
        ],
    ] {
        let mut full_plan = sample_plan(vec![
            user_message(1, "Turn 1"),
            assistant_message(2, "Reply 1"),
            user_message(3, "Turn 2"),
            assistant_message(4, "Reply 2"),
            user_message(5, "Follow-up unpruned"),
        ]);
        full_plan.replay_attachments = ordering;
        let encoded =
            encode_responses_request_with_options(&cfg, &full_plan, &encode_opts).unwrap();
        let raw = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        assert!(
            raw.contains(newer_item),
            "unpruned transcript must select most comprehensive matching compaction: {raw}"
        );
        assert!(!raw.contains("Turn 1"));
        assert!(!raw.contains("Turn 2"));
        assert!(raw.contains("Follow-up unpruned"));
    }
}

#[tokio::test]
async fn omitting_encrypted_reasoning_preserves_native_compaction_replay_and_avoids_false_fallback()
{
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let json_headers = BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
    let ok_sse = |id: &str| {
        format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"{id}\",\"status\":\"in_progress\"}}}}\n\n\
event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"ok\"}}\n\n\
event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{id}\",\"status\":\"completed\"}}}}\n\n"
        )
    };
    let verbatim_compaction =
        r#"{"type":"compaction", "id":"cmp_persist_1", "encrypted_content":"enc_cmp_persist"}"#;
    let verbatim_reasoning = r#"{"type":"reasoning", "id":"rs_post_1", "summary":[{"type":"summary_text","text":"Step"}], "encrypted_content":"enc_rs_post"}"#;

    let affinity = ProviderAccountAffinity::new("acct-reasoning-compaction").unwrap();
    let handle = SecretHandleId::new("handle-reasoning-compaction").unwrap();
    let reasoning_cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    )
    .with_reasoning_effort("high")
    .with_retry_policy(RetryPolicy::no_retry());

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let base_plan = sample_plan(vec![
        user_message(1, "Old user turn"),
        assistant_message(2, "Old assistant turn"),
    ]);
    let compact_encoded = encode_responses_compaction_request(
        &reasoning_cfg,
        &base_plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(replay_store.as_ref()),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();
    let compaction_attachment = parse_responses_compaction_response(
        format!(r#"{{"id":"resp_cmp_p","output":[{verbatim_compaction}]}}"#).as_bytes(),
        TurnId::new(1),
        &compact_encoded,
        Some(replay_store.as_ref()),
    )
    .unwrap()
    .replay_attachment
    .unwrap();

    // 1. After a model rejects `include: ["reasoning.encrypted_content"]`, the provider sets
    // `no_encrypted_reasoning = true`, yet subsequent turns MUST still replay `NativeCompaction`
    // items verbatim from `replay_store`.
    let unsupported_err =
        br#"{"error":{"message":"Encrypted content is not supported with this model."}}"#.to_vec();
    let broker_1 = Arc::new(QueuedBroker::new(vec![
        (400, json_headers.clone(), unsupported_err.clone()),
        (200, sse_headers.clone(), ok_sse("resp_no_inc").into_bytes()),
        (
            200,
            sse_headers.clone(),
            ok_sse("resp_compacted_kept").into_bytes(),
        ),
    ]));
    let provider_1 = OpenAiResponsesProvider::new(reasoning_cfg.clone(), broker_1.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_100)))
        .with_replay_store(replay_store.clone());

    let (tx, _rx) = mpsc::channel(16);
    provider_1
        .stream_turn_typed(sample_plan(vec![user_message(1, "Probe model")]), tx)
        .await
        .unwrap();

    let mut pruned_plan = sample_plan(vec![user_message(3, "Continue compacted session")]);
    pruned_plan.turn_id = TurnId::new(2);
    pruned_plan.replay_attachments = vec![compaction_attachment.clone()];
    let (tx, _rx) = mpsc::channel(16);
    provider_1
        .stream_turn_typed(pruned_plan.clone(), tx)
        .await
        .unwrap();

    let captured_1 = broker_1.captured();
    assert_eq!(captured_1.len(), 3);
    let turn_2_body = String::from_utf8(captured_1[2].body.clone()).unwrap();
    assert!(
        !turn_2_body.contains("\"include\""),
        "turn 2 must keep omitting reasoning include: {turn_2_body}"
    );
    assert!(
        turn_2_body.contains(verbatim_compaction),
        "turn 2 must still replay NativeCompaction verbatim when no_encrypted_reasoning is set: {turn_2_body}"
    );
    assert!(turn_2_body.contains("Continue compacted session"));

    // 2. A turn carrying ONLY a `NativeCompaction` item in `verbatim_input` (no `include`, no
    // encrypted reasoning items) MUST NOT falsely trigger reasoning fallback on a 400 matching
    // `is_rejected_reasoning()`, and MUST NOT retry without `replay_store` / drop history.
    let no_reasoning_cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity,
        handle,
    )
    .with_retry_policy(RetryPolicy::no_retry());
    let compaction_400 = br#"{"error":{"code":"invalid_encrypted_content","message":"Compaction encrypted item rejected"}}"#.to_vec();
    let broker_2 = Arc::new(QueuedBroker::new(vec![(
        400,
        json_headers.clone(),
        compaction_400,
    )]));
    let provider_2 = OpenAiResponsesProvider::new(no_reasoning_cfg, broker_2.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_200)))
        .with_replay_store(replay_store.clone());
    let (tx, _rx) = mpsc::channel(16);
    let err = provider_2
        .stream_turn_typed(pruned_plan.clone(), tx)
        .await
        .expect_err("400 on compaction-only turn must surface without dropping compacted history");
    assert!(matches!(err, OpenAiError::HttpStatus { status: 400, .. }));
    assert_eq!(
        broker_2.captured().len(),
        1,
        "provider must not retry without replay_store when only NativeCompaction is in verbatim_input"
    );

    // 3. When a turn carries BOTH `include: ["reasoning.encrypted_content"]` AND a
    // `NativeCompaction` item (but NO encrypted reasoning input items), rejecting `include`
    // retries once without `include`, keeps `NativeCompaction`, AND remembers
    // `no_encrypted_reasoning = true` for subsequent turns.
    let broker_3 = Arc::new(QueuedBroker::new(vec![
        (400, json_headers.clone(), unsupported_err),
        (
            200,
            sse_headers.clone(),
            ok_sse("resp_retry_kept_cmp").into_bytes(),
        ),
        (
            200,
            sse_headers.clone(),
            ok_sse("resp_next_no_inc").into_bytes(),
        ),
    ]));
    let provider_3 = OpenAiResponsesProvider::new(reasoning_cfg.clone(), broker_3.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_300)))
        .with_replay_store(replay_store.clone());
    let (tx, _rx) = mpsc::channel(16);
    provider_3
        .stream_turn_typed(pruned_plan.clone(), tx)
        .await
        .unwrap();
    let (tx, _rx) = mpsc::channel(16);
    provider_3
        .stream_turn_typed(pruned_plan.clone(), tx)
        .await
        .unwrap();

    let captured_3 = broker_3.captured();
    assert_eq!(captured_3.len(), 3);
    let first_raw = String::from_utf8(captured_3[0].body.clone()).unwrap();
    let retry_raw = String::from_utf8(captured_3[1].body.clone()).unwrap();
    let next_raw = String::from_utf8(captured_3[2].body.clone()).unwrap();
    assert!(first_raw.contains("\"include\"") && first_raw.contains(verbatim_compaction));
    assert!(!retry_raw.contains("\"include\"") && retry_raw.contains(verbatim_compaction));
    assert!(
        !next_raw.contains("\"include\"") && next_raw.contains(verbatim_compaction),
        "provider must remember no_encrypted_reasoning even though compaction occupied verbatim_input"
    );

    // 4. When a turn carries BOTH `NativeCompaction` AND a replayed encrypted reasoning item,
    // rejecting the reasoning item omits only reasoning + `include`, preserves `NativeCompaction`,
    // and keeps `no_encrypted_reasoning = false` so the next turn asks for `include` again.
    let reasoning_turn_sse = format!(
        "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_rs_gen\",\"status\":\"in_progress\"}}}}\n\n\
event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{verbatim_reasoning}}}\n\n\
event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"Post-compaction answer\"}}\n\n\
event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_rs_gen\",\"status\":\"completed\"}}}}\n\n"
    );
    let bad_item_400 = br#"{"error":{"code":"invalid_encrypted_content","message":"Item rs_post_1 could not be verified"}}"#.to_vec();
    let broker_4 = Arc::new(QueuedBroker::new(vec![
        (200, sse_headers.clone(), reasoning_turn_sse.into_bytes()),
        (400, json_headers, bad_item_400),
        (
            200,
            sse_headers.clone(),
            ok_sse("resp_rs_retried").into_bytes(),
        ),
        (200, sse_headers, ok_sse("resp_rs_reasked").into_bytes()),
    ]));
    let provider_4 = OpenAiResponsesProvider::new(reasoning_cfg, broker_4.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_400)))
        .with_replay_store(replay_store.clone());

    let (tx, _rx) = mpsc::channel(16);
    let post_turn = provider_4.stream_turn_typed(pruned_plan, tx).await.unwrap();

    let mut combined_plan = sample_plan(vec![
        user_message(3, "Continue compacted session"),
        CanonicalMessage {
            entry_id: 4,
            parent_entry_id: Some(3),
            turn_id: TurnId::new(2),
            role: MessageRole::Assistant,
            content: post_turn.assistant_content,
            created_at_unix_ms: 1_700_000_000_401,
            injection_receipts: Vec::new(),
        },
        user_message(5, "Next question"),
    ]);
    combined_plan.turn_id = TurnId::new(3);
    combined_plan.replay_attachments = vec![compaction_attachment];
    combined_plan
        .replay_attachments
        .extend(post_turn.replay_attachments);

    let (tx, _rx) = mpsc::channel(16);
    provider_4
        .stream_turn_typed(combined_plan.clone(), tx)
        .await
        .unwrap();
    let (tx, _rx) = mpsc::channel(16);
    provider_4
        .stream_turn_typed(combined_plan, tx)
        .await
        .unwrap();

    let captured_4 = broker_4.captured();
    assert_eq!(captured_4.len(), 4);
    let combined_initial = String::from_utf8(captured_4[1].body.clone()).unwrap();
    let combined_retry = String::from_utf8(captured_4[2].body.clone()).unwrap();
    let combined_later = String::from_utf8(captured_4[3].body.clone()).unwrap();
    assert!(
        combined_initial.contains(verbatim_compaction)
            && combined_initial.contains(verbatim_reasoning)
            && combined_initial.contains("\"include\"")
    );
    assert!(
        combined_retry.contains(verbatim_compaction)
            && !combined_retry.contains("rs_post_1")
            && !combined_retry.contains("\"include\""),
        "reasoning item retry must keep NativeCompaction verbatim while dropping reasoning: {combined_retry}"
    );
    assert!(
        combined_later.contains("\"include\"") && combined_later.contains(verbatim_compaction),
        "single-item reasoning refusal must not permanently disable reasoning include"
    );
}

struct StreamedQuotaReply {
    status: u16,
    chunks: Vec<Vec<u8>>,
    chunks_delivered: Arc<AtomicUsize>,
}

struct ChunkedQuotaBroker {
    replies: Mutex<VecDeque<StreamedQuotaReply>>,
}

impl ChunkedQuotaBroker {
    fn new(replies: Vec<StreamedQuotaReply>) -> Self {
        Self {
            replies: Mutex::new(replies.into()),
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for ChunkedQuotaBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("expected streaming path".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .expect("ChunkedQuotaBroker ran out of replies");
        let (tx, rx) = mpsc::channel(1);
        let delivered = Arc::clone(&reply.chunks_delivered);
        let chunks = reply.chunks;
        tokio::spawn(async move {
            for chunk in chunks {
                if tx.send(Ok(chunk)).await.is_err() {
                    break;
                }
                delivered.fetch_add(1, Ordering::Relaxed);
            }
        });
        Ok(HttpBrokerStreamResponse {
            status: reply.status,
            headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
            final_url: req.url,
            redirect_count: 0,
            chunks: rx,
        })
    }
}

#[tokio::test]
async fn quota_fetcher_enforces_streaming_size_limit_before_buffering_and_preserves_http_error_status()
 {
    let chunk_size = 64 * 1024;
    let total_oversized_chunks = 64; // 4 MiB total (> 1 MiB limit, < 32 MiB SSE limit)

    let delivered_200 = Arc::new(AtomicUsize::new(0));
    let oversized_200_chunks: Vec<Vec<u8>> = (0..total_oversized_chunks)
        .map(|_| vec![b' '; chunk_size])
        .collect();

    // Valid 200 payload padded to exact MAX_QUOTA_RESPONSE_BYTES must succeed.
    let base_valid = br#"{"plan_type":"pro","rate_limit":{"allowed":true,"limit_reached":false,"primary_window":{"used_percent":10,"limit_window_seconds":18000}}}"#;
    let mut exact_limit_body = base_valid.to_vec();
    exact_limit_body.resize(MAX_QUOTA_RESPONSE_BYTES, b' ');
    let exact_chunks: Vec<Vec<u8>> = exact_limit_body
        .chunks(chunk_size)
        .map(<[u8]>::to_vec)
        .collect();

    // Oversized 502 error response must preserve HTTP 502 status instead of MalformedResponse.
    let delivered_502 = Arc::new(AtomicUsize::new(0));
    let mut error_502_chunks = vec![b"<html><body>Bad Gateway from upstream ".to_vec()];
    for _ in 0..total_oversized_chunks {
        error_502_chunks.push(vec![b'E'; chunk_size]);
    }

    // Oversized 504 error on reset-credits listing must also preserve HTTP 504 status.
    let delivered_504 = Arc::new(AtomicUsize::new(0));
    let mut error_504_chunks = vec![b"Gateway Timeout on reset credits ".to_vec()];
    for _ in 0..total_oversized_chunks {
        error_504_chunks.push(vec![b'T'; chunk_size]);
    }

    // Oversized 503 error on consume endpoint starting with `{"code":"reset"}` padded past 1 MiB
    // must NOT be misparsed as ok/reset and must preserve HTTP status 503.
    let delivered_503 = Arc::new(AtomicUsize::new(0));
    let mut error_503_chunks = vec![br#"{"code":"reset"}"#.to_vec()];
    for _ in 0..total_oversized_chunks {
        error_503_chunks.push(vec![b' '; chunk_size]);
    }

    let broker = Arc::new(ChunkedQuotaBroker::new(vec![
        StreamedQuotaReply {
            status: 200,
            chunks: oversized_200_chunks,
            chunks_delivered: Arc::clone(&delivered_200),
        },
        StreamedQuotaReply {
            status: 200,
            chunks: exact_chunks,
            chunks_delivered: Arc::new(AtomicUsize::new(0)),
        },
        StreamedQuotaReply {
            status: 502,
            chunks: error_502_chunks,
            chunks_delivered: Arc::clone(&delivered_502),
        },
        StreamedQuotaReply {
            status: 504,
            chunks: error_504_chunks,
            chunks_delivered: Arc::clone(&delivered_504),
        },
        StreamedQuotaReply {
            status: 503,
            chunks: error_503_chunks,
            chunks_delivered: Arc::clone(&delivered_503),
        },
    ]));

    let cfg = OpenAiQuotaFetcherConfig::new(
        ProviderAccountAffinity::new("acct-quota-bounds").unwrap(),
        SecretHandleId::new("handle-quota-bounds").unwrap(),
    );
    let fetcher = OpenAiQuotaFetcher::new(cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));

    // 1. Oversized 200 fails closed with MalformedResponse and stops pulling chunks well before EOF.
    let oversized_err = fetcher
        .fetch_codex_usage()
        .await
        .expect_err("oversized 200 quota response must fail closed");
    assert!(matches!(oversized_err, OpenAiError::MalformedResponse(_)));
    assert!(
        delivered_200.load(Ordering::Relaxed) <= 19,
        "reader must abort once MAX_QUOTA_RESPONSE_BYTES is exceeded instead of draining full 4 MiB body (delivered={})",
        delivered_200.load(Ordering::Relaxed)
    );

    // 2. Exact MAX_QUOTA_RESPONSE_BYTES 200 response parses cleanly.
    let exact_snap = fetcher.fetch_codex_usage().await.unwrap();
    assert_eq!(exact_snap.plan_type.as_deref(), Some("pro"));

    // 3. Oversized 502 preserves HTTP 502 status & scrubbed body excerpt, and bounds memory/reads.
    let err_502 = fetcher
        .fetch_codex_usage()
        .await
        .expect_err("502 error response must return HttpStatus");
    match err_502 {
        OpenAiError::HttpStatus {
            status,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 502);
            assert!(body_excerpt.contains("Bad Gateway from upstream"));
        }
        other => panic!("expected HttpStatus(502), got {other:?}"),
    }
    assert!(
        delivered_502.load(Ordering::Relaxed) <= 20,
        "oversized error reader must stop once MAX_QUOTA_RESPONSE_BYTES is reached (delivered={})",
        delivered_502.load(Ordering::Relaxed)
    );

    // 4. Oversized 504 on fetch_codex_reset_credits preserves HTTP 504 status.
    let err_504 = fetcher
        .fetch_codex_reset_credits()
        .await
        .expect_err("504 error response must return HttpStatus");
    match err_504 {
        OpenAiError::HttpStatus {
            status,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 504);
            assert!(body_excerpt.contains("Gateway Timeout on reset credits"));
        }
        other => panic!("expected HttpStatus(504), got {other:?}"),
    }
    assert!(
        delivered_504.load(Ordering::Relaxed) <= 20,
        "oversized reset-credits error reader must stop once MAX_QUOTA_RESPONSE_BYTES is reached (delivered={})",
        delivered_504.load(Ordering::Relaxed)
    );

    // 5. Oversized 503 on consume endpoint preserves status 503 without parsing truncated JSON.
    let consume_503 = fetcher
        .consume_codex_reset_credit("cred_oversized", "req_oversized")
        .await
        .unwrap();
    assert!(!consume_503.ok);
    assert_eq!(consume_503.status, 503);
    assert_eq!(consume_503.code, "http_503");
    assert!(
        delivered_503.load(Ordering::Relaxed) <= 20,
        "oversized consume error reader must stop once MAX_QUOTA_RESPONSE_BYTES is reached (delivered={})",
        delivered_503.load(Ordering::Relaxed)
    );
}

#[test]
fn native_compaction_replay_prefers_prefix_consuming_checkpoint_over_pruned_earlier_checkpoint() {
    let affinity = ProviderAccountAffinity::new("acct-compact-ranking").unwrap();
    let handle = SecretHandleId::new("handle-compact-ranking").unwrap();
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        affinity.clone(),
        handle.clone(),
    );
    let codex_cfg = CodexResponsesConfig::new("gpt-5.4", affinity, handle);
    let replay_store = InMemoryReplayPayloadStore::new();
    let encode_opts = EncodeOptions::new(1_700_000_000_000).with_replay_store(&replay_store);

    let persist_compaction = |entries: Vec<CanonicalMessage>, turn: u64, item_json: &str| {
        let mut plan = sample_plan(entries);
        plan.turn_id = TurnId::new(turn);
        let encoded = encode_responses_compaction_request(
            &cfg,
            &plan,
            &encode_opts,
            &ResponsesCompactionOptions::new(),
        )
        .unwrap();
        let body = format!(r#"{{"id":"resp_rank_{turn}","output":[{item_json}]}}"#);
        parse_responses_compaction_response(
            body.as_bytes(),
            TurnId::new(turn),
            &encoded,
            Some(&replay_store),
        )
        .unwrap()
        .replay_attachment
        .expect("compaction attachment persisted")
    };

    let stale_pruned_item =
        r#"{"type":"compaction", "id":"cmp_pruned_four", "encrypted_content":"enc_pruned_four"}"#;
    let newer_prefix_item =
        r#"{"type":"compaction", "id":"cmp_active_two", "encrypted_content":"enc_active_two"}"#;
    let shorter_pruned_item =
        r#"{"type":"compaction", "id":"cmp_pruned_two", "encrypted_content":"enc_pruned_two"}"#;

    let att_pruned_four = persist_compaction(
        vec![
            user_message(1, "Entry one"),
            assistant_message(2, "Entry two"),
            user_message(3, "Entry three"),
            assistant_message(4, "Entry four"),
        ],
        1,
        stale_pruned_item,
    );
    let att_active_two = persist_compaction(
        vec![
            user_message(5, "Entry five already compacted"),
            assistant_message(6, "Entry six already compacted"),
        ],
        2,
        newer_prefix_item,
    );
    let att_pruned_two = persist_compaction(
        vec![
            user_message(3, "Entry three"),
            assistant_message(4, "Entry four"),
        ],
        3,
        shorter_pruned_item,
    );

    // Multi-compaction session: messages [1..=4] were pruned, messages [5, 6] are still present in
    // `plan.messages = [5, 6, 7]`. Regardless of attachment ordering, `att_active_two`
    // (`consumed_len = 2, covered_len = 2`) must beat stale `att_pruned_four`
    // (`consumed_len = 0, covered_len = 4`) so [5, 6] are NOT re-sent uncompacted.
    for ordering in [
        vec![att_pruned_four.clone(), att_active_two.clone()],
        vec![att_active_two.clone(), att_pruned_four.clone()],
    ] {
        let mut plan = sample_plan(vec![
            user_message(5, "Entry five already compacted"),
            assistant_message(6, "Entry six already compacted"),
            user_message(7, "Newest live turn"),
        ]);
        plan.replay_attachments = ordering;

        let encoded = encode_responses_request_with_options(&cfg, &plan, &encode_opts).unwrap();
        let raw = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        assert!(
            raw.contains(newer_prefix_item),
            "newer prefix-consuming compaction must win over pruned earlier compaction: {raw}"
        );
        assert!(!raw.contains("cmp_pruned_four"));
        assert!(!raw.contains("Entry five already compacted"));
        assert!(!raw.contains("Entry six already compacted"));
        assert!(raw.contains("Newest live turn"));

        // Verify Codex Responses transformer shares the identical ranking rule.
        let mut codex_plan = plan.clone();
        for att in &mut codex_plan.replay_attachments {
            att.compatibility_key = codex_cfg.compatibility_key_for("gpt-5.4");
        }
        let codex_encoded =
            encode_codex_responses_request_with_options(&codex_cfg, &codex_plan, &encode_opts)
                .unwrap();
        let codex_raw = String::from_utf8(codex_encoded.body_bytes().unwrap()).unwrap();
        assert!(
            codex_raw.contains(newer_prefix_item),
            "Codex replay must also prefer prefix-consuming compaction: {codex_raw}"
        );
        assert!(!codex_raw.contains("Entry five already compacted"));
        assert!(codex_raw.contains("Newest live turn"));
    }

    // When both attachments are pruned (`consumed_len = 0`), longer `covered_entries` wins
    // regardless of order.
    for ordering in [
        vec![att_pruned_two.clone(), att_pruned_four.clone()],
        vec![att_pruned_four.clone(), att_pruned_two.clone()],
    ] {
        let mut pruned_plan = sample_plan(vec![user_message(5, "Only post-prune entry")]);
        pruned_plan.replay_attachments = ordering;
        let encoded =
            encode_responses_request_with_options(&cfg, &pruned_plan, &encode_opts).unwrap();
        let raw = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        assert!(raw.contains(stale_pruned_item));
        assert!(!raw.contains("cmp_pruned_two"));
    }

    // If the higher-ranked prefix-consuming attachment payload is tampered, fallback cleanly
    // selects the remaining verified pruned attachment regardless of order.
    replay_store.store_bytes(att_active_two.payload_ref.clone(), b"{}".to_vec());
    for ordering in [
        vec![att_pruned_four.clone(), att_active_two.clone()],
        vec![att_active_two, att_pruned_four],
    ] {
        let mut plan = sample_plan(vec![
            user_message(5, "Entry five already compacted"),
            assistant_message(6, "Entry six already compacted"),
            user_message(7, "Newest live turn"),
        ]);
        plan.replay_attachments = ordering;
        let encoded = encode_responses_request_with_options(&cfg, &plan, &encode_opts).unwrap();
        let raw = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        assert!(
            raw.contains(stale_pruned_item),
            "tampered newer attachment must fall back to verified earlier attachment: {raw}"
        );
        assert!(raw.contains("Entry five already compacted"));
        assert!(raw.contains("Newest live turn"));
    }
}

#[tokio::test]
async fn responses_stream_guard_resets_healer_state_between_text_items() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-stream-reset").unwrap(),
        SecretHandleId::new("handle-stream-reset").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();

    let build_two_item_sse = |id: &str, item_zero: &str, item_one: &str, include_done: bool| {
        let mut sse = format!(
            "event: response.created\ndata: {}\n\n",
            json!({
                "type": "response.created",
                "response": { "id": id, "status": "in_progress" }
            })
        );
        writeln!(
            sse,
            "event: response.output_text.delta\ndata: {}\n",
            json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "delta": item_zero
            })
        )
        .unwrap();
        if include_done {
            writeln!(
                sse,
                "event: response.output_text.done\ndata: {}\n",
                json!({
                    "type": "response.output_text.done",
                    "output_index": 0,
                    "text": item_zero
                })
            )
            .unwrap();
        }
        writeln!(
            sse,
            "event: response.output_text.delta\ndata: {}\n",
            json!({
                "type": "response.output_text.delta",
                "output_index": 1,
                "delta": item_one
            })
        )
        .unwrap();
        if include_done {
            writeln!(
                sse,
                "event: response.output_text.done\ndata: {}\n",
                json!({
                    "type": "response.output_text.done",
                    "output_index": 1,
                    "text": item_one
                })
            )
            .unwrap();
        }
        writeln!(
            sse,
            "event: response.completed\ndata: {}\n",
            json!({
                "type": "response.completed",
                "response": { "id": id, "status": "completed" }
            })
        )
        .unwrap();
        sse
    };

    for include_done in [true, false] {
        // Unclosed fenced code block in item zero must NOT leak `<think>` or DSML in item one.
        let fenced_bleed_sse = build_two_item_sse(
            "resp_fenced_bleed",
            "```rust\nlet x = 1;",
            concat!(
                "<think>Secret reasoning</think>Clean visible reply.",
                "<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\">ls</｜DSML｜invoke></｜DSML｜function_calls>"
            ),
            include_done,
        );
        let (tx, rx) = mpsc::channel(64);
        let res = parse_healed_responses_stream(fenced_bleed_sse.as_bytes(), &ctx, &id_alloc, &tx)
            .await
            .unwrap();
        drop(tx);
        let events = drain_events(rx).await;
        let streamed_reasoning: String = events
            .iter()
            .filter_map(|ev| match ev {
                ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed_reasoning, "Secret reasoning");
        assert!(res.assistant_content.contains(&ContentBlock::Text {
            text: "Clean visible reply.".to_owned(),
        }));
        for block in &res.assistant_content {
            if let ContentBlock::Text { text } = block {
                assert!(!text.contains("<think>"));
                assert!(!text.contains("DSML"));
            }
        }

        // Unclosed inline backtick in item zero must NOT suppress `<think>` healing in item one.
        let inline_bleed_sse = build_two_item_sse(
            "resp_inline_bleed",
            "Inspect `unclosed_code",
            "<think>Inline secret</think>Clean second item.",
            include_done,
        );
        let (tx, _rx) = mpsc::channel(64);
        let res = parse_healed_responses_stream(inline_bleed_sse.as_bytes(), &ctx, &id_alloc, &tx)
            .await
            .unwrap();
        assert!(res.assistant_content.contains(&ContentBlock::Reasoning {
            text: "Inline secret".to_owned(),
            signature: None,
        }));
        assert!(res.assistant_content.contains(&ContentBlock::Text {
            text: "Clean second item.".to_owned(),
        }));

        // Item zero ending without a trailing newline must NOT break fenced ```thinking at start
        // of item one.
        let indent_bleed_sse = build_two_item_sse(
            "resp_indent_bleed",
            "First item without trailing newline",
            "```thinking\nFenced inner thought\n```\nAfter fenced thought.",
            include_done,
        );
        let (tx, _rx) = mpsc::channel(64);
        let res = parse_healed_responses_stream(indent_bleed_sse.as_bytes(), &ctx, &id_alloc, &tx)
            .await
            .unwrap();
        assert!(res.assistant_content.contains(&ContentBlock::Reasoning {
            text: "Fenced inner thought\n".to_owned(),
            signature: None,
        }));
        assert!(res.assistant_content.contains(&ContentBlock::Text {
            text: "\nAfter fenced thought.".to_owned(),
        }));

        // Unclosed fenced code block in item zero must NOT leave Harmony tokens unhealed in item
        // one and trigger a false HarmonyLeakDetected abort.
        let harmony_bleed_sse = build_two_item_sse(
            "resp_harmony_bleed",
            "```text\nunclosed fence",
            "<|channel|>analysis<|message|>Plan quietly.<|end|><|start|>assistant<|channel|>final<|message|>Healed final text.",
            include_done,
        );
        let (tx, _rx) = mpsc::channel(64);
        let res = parse_healed_responses_stream(harmony_bleed_sse.as_bytes(), &ctx, &id_alloc, &tx)
            .await
            .expect("item one Harmony markup must be healed instead of false-aborting");
        assert!(res.assistant_content.contains(&ContentBlock::Reasoning {
            text: "Plan quietly.".to_owned(),
            signature: None,
        }));
        assert!(res.assistant_content.contains(&ContentBlock::Text {
            text: "Healed final text.".to_owned(),
        }));

        // Trailing backslash in item zero must NOT escape an opening inline backtick in item one.
        let escape_bleed_sse = build_two_item_sse(
            "resp_escape_bleed",
            "Trailing slash\\",
            "`literal <think>preserved</think>`",
            include_done,
        );
        let (tx, _rx) = mpsc::channel(64);
        let res = parse_healed_responses_stream(escape_bleed_sse.as_bytes(), &ctx, &id_alloc, &tx)
            .await
            .unwrap();
        assert!(res.assistant_content.contains(&ContentBlock::Text {
            text: "`literal <think>preserved</think>`".to_owned(),
        }));
        assert!(
            !res.assistant_content
                .iter()
                .any(|block| matches!(block, ContentBlock::Reasoning { .. }))
        );
    }
}

#[tokio::test]
async fn codex_reset_consume_fails_closed_on_non_success_http_status_even_with_reset_code() {
    let json_headers = BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]);
    let broker = Arc::new(QueuedBroker::new(vec![
        (500, json_headers.clone(), br#"{"code":"reset"}"#.to_vec()),
        (
            503,
            json_headers.clone(),
            br#"{"code":"  reset  "}"#.to_vec(),
        ),
        (403, json_headers.clone(), br#"{"code":"RESET"}"#.to_vec()),
        (
            409,
            json_headers.clone(),
            br#"{"code":"already_redeemed"}"#.to_vec(),
        ),
        (
            400,
            json_headers.clone(),
            br#"{"code":"no_credit"}"#.to_vec(),
        ),
        (200, json_headers.clone(), br#"{"code":"reset"}"#.to_vec()),
        (
            200,
            json_headers,
            br#"{"code":"already_redeemed"}"#.to_vec(),
        ),
    ]));

    let cfg = OpenAiQuotaFetcherConfig::new(
        ProviderAccountAffinity::new("acct-consume-status").unwrap(),
        SecretHandleId::new("handle-consume-status").unwrap(),
    );
    let fetcher = OpenAiQuotaFetcher::new(cfg, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));

    for (expected_status, expected_code) in [
        (500u16, "http_500"),
        (503u16, "http_503"),
        (403u16, "http_403"),
    ] {
        let res = fetcher
            .consume_codex_reset_credit("cred_err", "req_err")
            .await
            .unwrap();
        assert!(
            !res.ok,
            "non-2xx HTTP {expected_status} with `reset` code must fail closed"
        );
        assert_eq!(res.status, expected_status);
        assert_eq!(res.code, expected_code);
    }

    let conflict = fetcher
        .consume_codex_reset_credit("cred_conflict", "req_conflict")
        .await
        .unwrap();
    assert!(!conflict.ok);
    assert_eq!(conflict.status, 409);
    assert_eq!(conflict.code, "already_redeemed");

    let no_credit = fetcher
        .consume_codex_reset_credit("cred_none", "req_none")
        .await
        .unwrap();
    assert!(!no_credit.ok);
    assert_eq!(no_credit.status, 400);
    assert_eq!(no_credit.code, "no_credit");

    let ok_reset = fetcher
        .consume_codex_reset_credit("cred_ok", "req_ok")
        .await
        .unwrap();
    assert!(ok_reset.ok);
    assert_eq!(ok_reset.status, 200);
    assert_eq!(ok_reset.code, "reset");

    let ok_noop = fetcher
        .consume_codex_reset_credit("cred_noop", "req_noop")
        .await
        .unwrap();
    assert!(!ok_noop.ok);
    assert_eq!(ok_noop.status, 200);
    assert_eq!(ok_noop.code, "already_redeemed");
}

#[test]
fn responses_compaction_parser_rejects_empty_compaction_summary_items() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-empty-summary").unwrap(),
        SecretHandleId::new("handle-empty-summary").unwrap(),
    );
    let plan = sample_plan(vec![user_message(1, "Compact me")]);
    let encoded = encode_responses_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();

    for empty_payload in [
        br#"{"id":"cmp_empty_0","output":[{"type":"compaction_summary"}]}"#.as_slice(),
        br#"{"id":"cmp_empty_1","output":[{"type":"compaction_summary","summary":""}]}"#.as_slice(),
        br#"{"id":"cmp_empty_2","output":[{"type":"compaction_summary","summary":"   ","text":"  ","encrypted_content":""}]}"#.as_slice(),
        br#"{"id":"cmp_empty_3","output":[{"type":"compaction_summary","encrypted_content":"   "}]}"#.as_slice(),
        br#"{"id":"cmp_empty_4","output":[{"type":"compaction","encrypted_content":"   "}]}"#.as_slice(),
    ] {
        assert!(
            matches!(
                parse_responses_compaction_response(empty_payload, TurnId::new(1), &encoded, None),
                Err(OpenAiError::MalformedResponse(_))
            ),
            "empty compaction item must fail closed"
        );
    }

    // Empty `summary` falls back cleanly to non-empty `text`.
    let text_fallback = br#"{"id":"cmp_text_ok","output":[{"type":"compaction_summary","id":"sum_text","summary":"","text":"Fallback summary text"}]}"#;
    let parsed_text =
        parse_responses_compaction_response(text_fallback, TurnId::new(1), &encoded, None).unwrap();
    assert_eq!(
        parsed_text.compaction_item,
        ResponsesCompactionItem::CompactionSummary {
            id: Some("sum_text".to_owned()),
            summary: Some("Fallback summary text".to_owned()),
            encrypted_content: None,
        }
    );

    // Encrypted-only `compaction_summary` succeeds cleanly.
    let encrypted_only = br#"{"id":"cmp_enc_ok","output":[{"type":"compaction_summary","id":"sum_enc","encrypted_content":"enc_summary_blob"}]}"#;
    let parsed_enc =
        parse_responses_compaction_response(encrypted_only, TurnId::new(1), &encoded, None)
            .unwrap();
    assert_eq!(
        parsed_enc.compaction_item,
        ResponsesCompactionItem::CompactionSummary {
            id: Some("sum_enc".to_owned()),
            summary: None,
            encrypted_content: Some("enc_summary_blob".to_owned()),
        }
    );

    // An empty `compaction_summary` alongside a valid `compaction` item is stripped from
    // `replacement_history` instead of being forwarded verbatim.
    let mixed = br#"{"id":"cmp_mixed","output":[{"type":"compaction_summary"},{"type":"compaction","id":"cmp_valid","encrypted_content":"enc_real"}]}"#;
    let parsed_mixed =
        parse_responses_compaction_response(mixed, TurnId::new(1), &encoded, None).unwrap();
    assert_eq!(parsed_mixed.replacement_history.len(), 1);
    assert_eq!(
        parsed_mixed.compaction_item,
        ResponsesCompactionItem::EncryptedCompaction {
            id: Some("cmp_valid".to_owned()),
            encrypted_content: "enc_real".to_owned(),
            created_by: None,
        }
    );
}

#[test]
fn codex_quota_endpoint_resolvers_strip_sibling_wham_suffixes_without_double_paths() {
    let expected_usage = "https://chatgpt.com/backend-api/wham/usage";
    let expected_credits = "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits";
    let expected_consume = "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume";

    for input in [
        "https://chatgpt.com/backend-api",
        "https://chatgpt.com/backend-api/",
        "https://chatgpt.com/backend-api/codex",
        "https://chatgpt.com/backend-api/codex/responses",
        "https://chatgpt.com/backend-api/codex/responses/compact",
        "https://chatgpt.com/backend-api/wham",
        "https://chatgpt.com/backend-api/wham/",
        expected_usage,
        "https://chatgpt.com/backend-api/wham/usage/",
        expected_credits,
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/",
        expected_consume,
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume/",
    ] {
        assert_eq!(
            resolve_codex_usage_endpoint(input),
            expected_usage,
            "resolve_codex_usage_endpoint failed for `{input}`"
        );
        assert_eq!(
            resolve_codex_reset_credits_endpoint(input),
            expected_credits,
            "resolve_codex_reset_credits_endpoint failed for `{input}`"
        );
        assert_eq!(
            resolve_codex_reset_credits_consume_endpoint(input),
            expected_consume,
            "resolve_codex_reset_credits_consume_endpoint failed for `{input}`"
        );
    }

    let broker = Arc::new(LoopbackCredentialBroker::new());
    let fetcher = OpenAiQuotaFetcher::new(
        OpenAiQuotaFetcherConfig::with_base_url(
            expected_usage,
            ProviderAccountAffinity::new("acct-wham-sibling").unwrap(),
            SecretHandleId::new("handle-wham-sibling").unwrap(),
        ),
        broker,
    )
    .unwrap();
    assert_eq!(
        fetcher.build_codex_usage_request().unwrap().url,
        expected_usage
    );
    assert_eq!(
        fetcher.build_codex_reset_credits_request().unwrap().url,
        expected_credits
    );
    assert_eq!(
        fetcher
            .build_codex_reset_consume_request("cred_1", "req_1")
            .unwrap()
            .url,
        expected_consume
    );
}

#[tokio::test]
async fn chat_completions_refusal_and_content_filter_isolate_held_back_think_splitter_bytes() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-chat-refusal").unwrap(),
        SecretHandleId::new("handle-chat-refusal").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();

    // Trailing partial `<think>` prefix held in ThinkTagStreamSplitter must NOT flush as a
    // visible `TextDelta` when the turn ends with `content_filter` or `refusal`.
    let content_filter_sse = concat!(
        "data: {\"id\":\"chat_cf_hold\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<thi\"}}]}\n\n",
        "data: {\"id\":\"chat_cf_hold\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let refusal_sse = concat!(
        "data: {\"id\":\"chat_ref_hold\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<thi\"}}]}\n\n",
        "data: {\"id\":\"chat_ref_hold\",\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"Blocked by safety policy.\"},\"finish_reason\":\"refusal\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    for (raw_sse, expected_reason) in [
        (content_filter_sse, ProviderFinishReason::ContentFilter),
        (refusal_sse, ProviderFinishReason::Refusal),
    ] {
        let cb_seen = Arc::new(Mutex::new(String::new()));
        let cb_clone = Arc::clone(&cb_seen);
        let cb: oms_provider_openai::ThinkingCallback = Arc::new(move |delta: &str| {
            cb_clone.lock().unwrap().push_str(delta);
        });
        let (tx, rx) = mpsc::channel(32);
        let result = parse_chat_completions_stream_with_guard(
            raw_sse.as_bytes(),
            &ctx,
            &id_alloc,
            &tx,
            Some(&cb),
            StreamGuardConfig::default(),
        )
        .await
        .expect("filtered/refused turn must isolate cleanly");
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason);
        assert_eq!(result.assistant_content, Vec::new());
        assert_eq!(result.tool_calls, Vec::new());
        assert_eq!(cb_seen.lock().unwrap().as_str(), "");
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. } | ProviderEvent::ReasoningDelta { .. }
            )),
            "refused/filtered turn must not flush held-back think_splitter bytes as deltas: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::RefusalDiagnostic { .. }))
        );
    }

    // A held-back `</thi` closing-tag prefix inside `<think>` that would trip
    // `ThinkingLoopDetector` on a normal completion must NOT abort a `content_filter` or
    // `refusal` turn with `ThinkingLoopDetected`.
    let unit = "Rechecking the exact same reasoning step </thi";
    let prefix_before_holdback = format!(
        "<think>{}{}Rechecking the exact same reasoning step ",
        unit.repeat(2),
        unit
    );
    let build_loop_sse = |final_delta: Value, finish_reason: &str| {
        format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({
                "id": "chat_think_hold",
                "choices": [{ "index": 0, "delta": { "role": "assistant", "content": prefix_before_holdback } }]
            }),
            json!({
                "id": "chat_think_hold",
                "choices": [{ "index": 0, "delta": { "content": "</thi" } }]
            }),
            json!({
                "id": "chat_think_hold",
                "choices": [{ "index": 0, "delta": final_delta, "finish_reason": finish_reason }]
            }),
        )
    };

    let guard_cfg = StreamGuardConfig::default().with_thinking_loop(Some(
        ThinkingLoopConfig::new().with_exact_check_stride_bytes(1),
    ));

    // Control: on a normal `"stop"` turn, flushing the held-back `</thi` tail trips the loop detector.
    let stop_sse = build_loop_sse(json!({}), "stop");
    let (tx_ctrl, _rx_ctrl) = mpsc::channel(32);
    let ctrl_err = parse_chat_completions_stream_with_guard(
        stop_sse.as_bytes(),
        &ctx,
        &id_alloc,
        &tx_ctrl,
        None,
        guard_cfg,
    )
    .await
    .expect_err("normal stop turn must trip ThinkingLoopDetected on flushed tail");
    assert!(ctrl_err.is_thinking_loop_detected());

    // On `content_filter` and `refusal`, isolation runs BEFORE `think_splitter.finish()`, so
    // the held-back `</thi` tail is never flushed and the turn isolates cleanly instead of aborting.
    for (final_delta, finish_reason, expected_reason) in [
        (
            json!({}),
            "content_filter",
            ProviderFinishReason::ContentFilter,
        ),
        (
            json!({ "refusal": "Policy blocked." }),
            "refusal",
            ProviderFinishReason::Refusal,
        ),
    ] {
        let isolated_sse = build_loop_sse(final_delta, finish_reason);
        let (tx, rx) = mpsc::channel(32);
        let result = parse_chat_completions_stream_with_guard(
            isolated_sse.as_bytes(),
            &ctx,
            &id_alloc,
            &tx,
            None,
            guard_cfg,
        )
        .await
        .expect("refused/filtered turn must isolate cleanly without ThinkingLoopDetected abort");
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason);
        assert_eq!(result.assistant_content, Vec::new());
        assert_eq!(result.tool_calls, Vec::new());
        assert!(
            !events.iter().any(
                |ev| matches!(ev, ProviderEvent::ReasoningDelta { delta } if delta == "</thi")
            ),
            "held-back closing tag prefix must not be flushed as trailing ReasoningDelta"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::RefusalDiagnostic { .. }))
        );
    }
}

#[tokio::test]
async fn responses_refusal_content_filter_and_cancelled_isolate_held_back_healer_and_one_shot_output()
 {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-resp-isolation").unwrap(),
        SecretHandleId::new("handle-resp-isolation").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();

    // 1. Streaming held-back `<thi` tag prefix must NOT flush as a visible TextDelta when the
    // terminal response object echoes the message under `content_filter`, `cancelled` (with or
    // without an explicit `"status": "cancelled"` field), or `completed` with a `refusal` part.
    let delta_holdback = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_hold\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"item_id\":\"msg_hold\",\"delta\":\"<thi\"}\n\n",
    );
    let echoed_message = json!({
        "type": "message",
        "id": "msg_hold",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": "<thi" }]
    });
    let echoed_refusal_message = json!({
        "type": "message",
        "id": "msg_hold",
        "role": "assistant",
        "content": [
            { "type": "output_text", "text": "<thi" },
            { "type": "refusal", "refusal": "Policy refused response." }
        ]
    });

    let cases: [(&str, String, ProviderFinishReason); 5] = [
        (
            "content_filter",
            format!(
                "{delta_holdback}event: response.incomplete\ndata: {}\n\n",
                json!({
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp_hold",
                        "status": "incomplete",
                        "incomplete_details": { "reason": "content_filter" },
                        "output": [echoed_message]
                    }
                })
            ),
            ProviderFinishReason::ContentFilter,
        ),
        (
            "cancelled_with_status",
            format!(
                "{delta_holdback}event: response.cancelled\ndata: {}\n\n",
                json!({
                    "type": "response.cancelled",
                    "response": {
                        "id": "resp_hold",
                        "status": "cancelled",
                        "output": [echoed_message]
                    }
                })
            ),
            ProviderFinishReason::Cancelled,
        ),
        (
            "cancelled_without_status",
            format!(
                "{delta_holdback}event: response.cancelled\ndata: {}\n\n",
                json!({
                    "type": "response.cancelled",
                    "response": {
                        "id": "resp_hold",
                        "output": [echoed_message]
                    }
                })
            ),
            ProviderFinishReason::Cancelled,
        ),
        (
            "completed_with_refusal_part",
            format!(
                "{delta_holdback}event: response.completed\ndata: {}\n\n",
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_hold",
                        "status": "completed",
                        "output": [echoed_refusal_message]
                    }
                })
            ),
            ProviderFinishReason::Refusal,
        ),
        (
            "output_item_done_with_refusal_part",
            format!(
                "{delta_holdback}event: response.output_item.done\ndata: {}\n\nevent: response.completed\ndata: {}\n\n",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": echoed_refusal_message
                }),
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_hold",
                        "status": "completed",
                        "output": [echoed_refusal_message]
                    }
                })
            ),
            ProviderFinishReason::Refusal,
        ),
    ];

    for (label, raw_sse, expected_reason) in cases {
        let (tx, rx) = mpsc::channel(32);
        let result = parse_responses_stream_with_guard(
            raw_sse.as_bytes(),
            &ctx,
            &id_alloc,
            &tx,
            healing_guard(),
        )
        .await
        .unwrap_or_else(|err| panic!("case `{label}` must isolate/cancel cleanly: {err:?}"));
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason, "case `{label}`");
        assert_eq!(result.assistant_content, Vec::new(), "case `{label}`");
        assert_eq!(result.tool_calls, Vec::new(), "case `{label}`");
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. } | ProviderEvent::ReasoningDelta { .. }
            )),
            "case `{label}` must not leak held-back markup as deltas: {events:?}"
        );
    }

    // Cancelled turn with already-streamed prefix + held-back `<|sta` retains only the streamed
    // prefix without flushing `<|sta`.
    let partial_cancelled_sse = format!(
        "event: response.created\ndata: {}\n\n\
event: response.output_text.delta\ndata: {}\n\n\
event: response.output_text.delta\ndata: {}\n\n\
event: response.cancelled\ndata: {}\n\n",
        json!({ "type": "response.created", "response": { "id": "resp_part_cancel", "status": "in_progress" } }),
        json!({ "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_pc", "delta": "Safe prefix " }),
        json!({ "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_pc", "delta": "<|sta" }),
        json!({
            "type": "response.cancelled",
            "response": {
                "id": "resp_part_cancel",
                "output": [{
                    "type": "message",
                    "id": "msg_pc",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "Safe prefix <|sta" }]
                }]
            }
        })
    );
    let (tx_pc, rx_pc) = mpsc::channel(32);
    let res_pc = parse_responses_stream_with_guard(
        partial_cancelled_sse.as_bytes(),
        &ctx,
        &id_alloc,
        &tx_pc,
        healing_guard(),
    )
    .await
    .unwrap();
    drop(tx_pc);
    let ev_pc = drain_events(rx_pc).await;
    assert_eq!(res_pc.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(
        res_pc.assistant_content,
        vec![ContentBlock::Text {
            text: "Safe prefix ".to_owned(),
        }]
    );
    assert!(
        !ev_pc
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::TextDelta { delta } if delta.contains("<|sta"))),
        "cancelled turn must not flush held-back `<|sta` prefix: {ev_pc:?}"
    );

    // 2. Held-back `</thi` closing-tag prefix inside `<think>` that trips `ThinkingLoopDetector`
    // on a normal `response.completed` must NOT abort `content_filter`, `cancelled`, or `refusal`
    // Responses turns when `response.output` echoes the message.
    let unit = "Rechecking the exact same reasoning step </thi";
    let prefix_before_holdback = format!(
        "<think>{}{}Rechecking the exact same reasoning step ",
        unit.repeat(2),
        unit
    );
    let full_loop_text = format!("{prefix_before_holdback}</thi");
    let guard_cfg = healing_guard().with_thinking_loop(Some(
        ThinkingLoopConfig::new().with_exact_check_stride_bytes(1),
    ));
    let build_loop_stream = |terminal_event: &str, response_obj: Value| {
        format!(
            "event: response.created\ndata: {}\n\n\
event: response.output_text.delta\ndata: {}\n\n\
event: response.output_text.delta\ndata: {}\n\n\
event: {terminal_event}\ndata: {}\n\n",
            json!({ "type": "response.created", "response": { "id": "resp_loop_hold", "status": "in_progress" } }),
            json!({ "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_lh", "delta": prefix_before_holdback }),
            json!({ "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_lh", "delta": "</thi" }),
            json!({ "type": terminal_event, "response": response_obj }),
        )
    };
    let echoed_loop_msg = json!({
        "type": "message",
        "id": "msg_lh",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": full_loop_text }]
    });

    // Control: normal completion flushes `</thi` and trips `ThinkingLoopDetected`.
    let control_sse = build_loop_stream(
        "response.completed",
        json!({
            "id": "resp_loop_hold",
            "status": "completed",
            "output": [echoed_loop_msg]
        }),
    );
    let (tx_ctrl, _rx_ctrl) = mpsc::channel(32);
    let ctrl_err = parse_responses_stream_with_guard(
        control_sse.as_bytes(),
        &ctx,
        &id_alloc,
        &tx_ctrl,
        guard_cfg,
    )
    .await
    .expect_err("normal completion must trip ThinkingLoopDetected on flushed tail");
    assert!(ctrl_err.is_thinking_loop_detected());

    for (label, terminal_event, response_obj, expected_reason) in [
        (
            "content_filter_loop",
            "response.incomplete",
            json!({
                "id": "resp_loop_hold",
                "status": "incomplete",
                "incomplete_details": { "reason": "content_filter" },
                "output": [echoed_loop_msg]
            }),
            ProviderFinishReason::ContentFilter,
        ),
        (
            "cancelled_loop",
            "response.cancelled",
            json!({
                "id": "resp_loop_hold",
                "output": [echoed_loop_msg]
            }),
            ProviderFinishReason::Cancelled,
        ),
        (
            "refusal_second_item_loop",
            "response.completed",
            json!({
                "id": "resp_loop_hold",
                "status": "completed",
                "output": [
                    echoed_loop_msg,
                    {
                        "type": "message",
                        "id": "msg_ref_2",
                        "role": "assistant",
                        "content": [{ "type": "refusal", "refusal": "Policy refused turn." }]
                    }
                ]
            }),
            ProviderFinishReason::Refusal,
        ),
    ] {
        let sse = build_loop_stream(terminal_event, response_obj);
        let (tx, rx) = mpsc::channel(32);
        let result =
            parse_responses_stream_with_guard(sse.as_bytes(), &ctx, &id_alloc, &tx, guard_cfg)
                .await
                .unwrap_or_else(|err| {
                    panic!("case `{label}` must not abort with ThinkingLoopDetected: {err:?}")
                });
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason, "case `{label}`");
        assert!(
            !events.iter().any(
                |ev| matches!(ev, ProviderEvent::ReasoningDelta { delta } if delta == "</thi")
            ),
            "case `{label}` must not flush held-back `</thi` tail as ReasoningDelta"
        );
    }

    // 3. Non-streaming JSON responses with `content_filter`, `cancelled`, or `refusal` (even in a
    // trailing output item) must NOT run `heal_one_shot_text`, trip `ThinkingLoopDetected`, or
    // emit `TextDelta`/`ReasoningDelta`.
    let one_shot_loop_body = format!("{full_loop_text}</think>Leaked visible text");
    for (label, body, expected_reason) in [
        (
            "json_content_filter_status",
            json!({
                "id": "resp_json_cf",
                "status": "content_filter",
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": one_shot_loop_body }]
                }]
            }),
            ProviderFinishReason::ContentFilter,
        ),
        (
            "json_content_filter_reason",
            json!({
                "id": "resp_json_cf_reason",
                "status": "incomplete",
                "incomplete_details": { "reason": "content_filter" },
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": one_shot_loop_body }]
                }]
            }),
            ProviderFinishReason::ContentFilter,
        ),
        (
            "json_cancelled",
            json!({
                "id": "resp_json_cancel",
                "status": "cancelled",
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": one_shot_loop_body }]
                }]
            }),
            ProviderFinishReason::Cancelled,
        ),
        (
            "json_refusal_trailing_item",
            json!({
                "id": "resp_json_ref",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": one_shot_loop_body }]
                    },
                    {
                        "type": "message",
                        "id": "msg_2",
                        "role": "assistant",
                        "content": [{ "type": "refusal", "refusal": "Policy blocked output." }]
                    }
                ]
            }),
            ProviderFinishReason::Refusal,
        ),
    ] {
        let bytes = serde_json::to_vec(&body).unwrap();
        let (tx, rx) = mpsc::channel(32);
        let result = parse_responses_body_with_guard(&bytes, &ctx, &id_alloc, &tx, guard_cfg)
            .await
            .unwrap_or_else(|err| panic!("case `{label}` must isolate cleanly: {err:?}"));
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason, "case `{label}`");
        assert_eq!(result.assistant_content, Vec::new(), "case `{label}`");
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. } | ProviderEvent::ReasoningDelta { .. }
            )),
            "case `{label}` must not emit TextDelta or ReasoningDelta: {events:?}"
        );
    }
}

#[tokio::test]
async fn chat_completions_same_frame_and_body_refusal_filter_and_cancelled_suppress_deltas_and_loop_checks()
 {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-chat-same-frame").unwrap(),
        SecretHandleId::new("handle-chat-same-frame").unwrap(),
    );
    let ctx = sample_parse_ctx(&cfg);
    let id_alloc = LogicalCallIdAllocator::default();
    let guard_cfg = StreamGuardConfig::default().with_thinking_loop(Some(
        ThinkingLoopConfig::new().with_exact_check_stride_bytes(1),
    ));
    let loop_reasoning = "Rechecking the exact same reasoning step ".repeat(6);
    let loop_content = format!("<think>{loop_reasoning}</think>Leaked assistant text");

    // 1. Same-frame SSE payloads where `finish_reason` is `content_filter`/`refusal`/`cancelled`
    // OR `delta.refusal` / a structured `refusal` part appears alongside `content`/`reasoning`.
    for (label, delta, finish_reason, expected_reason) in [
        (
            "sse_content_filter_with_content_and_reasoning",
            json!({
                "role": "assistant",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "content_filter",
            ProviderFinishReason::ContentFilter,
        ),
        (
            "sse_refusal_finish_reason_with_content",
            json!({
                "role": "assistant",
                "content": loop_content
            }),
            "refusal",
            ProviderFinishReason::Refusal,
        ),
        (
            "sse_delta_refusal_alongside_content",
            json!({
                "role": "assistant",
                "refusal": "Policy blocked request.",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "stop",
            ProviderFinishReason::Refusal,
        ),
        (
            "sse_structured_refusal_after_text_part",
            json!({
                "role": "assistant",
                "content": [
                    { "type": "text", "text": loop_content },
                    { "type": "refusal", "refusal": "Structured policy block." }
                ]
            }),
            "stop",
            ProviderFinishReason::Refusal,
        ),
        (
            "sse_cancelled_same_frame",
            json!({
                "role": "assistant",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "cancelled",
            ProviderFinishReason::Cancelled,
        ),
    ] {
        let sse = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({
                "id": "chat_same_frame",
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason
                }]
            })
        );
        let cb_seen = Arc::new(Mutex::new(String::new()));
        let cb_clone = Arc::clone(&cb_seen);
        let cb: oms_provider_openai::ThinkingCallback = Arc::new(move |chunk: &str| {
            cb_clone.lock().unwrap().push_str(chunk);
        });
        let (tx, rx) = mpsc::channel(32);
        let result = parse_chat_completions_stream_with_guard(
            sse.as_bytes(),
            &ctx,
            &id_alloc,
            &tx,
            Some(&cb),
            guard_cfg,
        )
        .await
        .unwrap_or_else(|err| panic!("case `{label}` must isolate cleanly: {err:?}"));
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason, "case `{label}`");
        assert_eq!(result.assistant_content, Vec::new(), "case `{label}`");
        assert_eq!(cb_seen.lock().unwrap().as_str(), "", "case `{label}`");
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            )),
            "case `{label}` must suppress all content/reasoning/tool deltas: {events:?}"
        );
    }

    // 2. Non-streaming JSON Chat Completions bodies with the same conditions.
    for (label, message, finish_reason, expected_reason) in [
        (
            "body_content_filter",
            json!({
                "role": "assistant",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "content_filter",
            ProviderFinishReason::ContentFilter,
        ),
        (
            "body_refusal_alongside_content",
            json!({
                "role": "assistant",
                "refusal": "Policy refused body.",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "stop",
            ProviderFinishReason::Refusal,
        ),
        (
            "body_structured_refusal_after_text",
            json!({
                "role": "assistant",
                "content": [
                    { "type": "text", "text": loop_content },
                    { "type": "refusal", "refusal": "Structured refusal in body." }
                ]
            }),
            "stop",
            ProviderFinishReason::Refusal,
        ),
        (
            "body_cancelled",
            json!({
                "role": "assistant",
                "reasoning_content": loop_reasoning,
                "content": loop_content
            }),
            "cancelled",
            ProviderFinishReason::Cancelled,
        ),
    ] {
        let body = serde_json::to_vec(&json!({
            "id": "chat_body_isolated",
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }]
        }))
        .unwrap();
        let cb_seen = Arc::new(Mutex::new(String::new()));
        let cb_clone = Arc::clone(&cb_seen);
        let cb: oms_provider_openai::ThinkingCallback = Arc::new(move |chunk: &str| {
            cb_clone.lock().unwrap().push_str(chunk);
        });
        let (tx, rx) = mpsc::channel(32);
        let result = parse_chat_completions_body_with_guard(
            &body,
            &ctx,
            &id_alloc,
            &tx,
            Some(&cb),
            guard_cfg,
        )
        .await
        .unwrap_or_else(|err| panic!("case `{label}` must isolate cleanly: {err:?}"));
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(result.finish_reason, expected_reason, "case `{label}`");
        assert_eq!(result.assistant_content, Vec::new(), "case `{label}`");
        assert_eq!(cb_seen.lock().unwrap().as_str(), "", "case `{label}`");
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            )),
            "case `{label}` must suppress all content/reasoning/tool deltas: {events:?}"
        );
    }
}

#[test]
fn responses_compaction_opaque_items_reject_whitespace_payloads_and_avoid_field_shadowing() {
    let cfg = OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-opaque-compact").unwrap(),
        SecretHandleId::new("handle-opaque-compact").unwrap(),
    );
    let plan = sample_plan(vec![user_message(1, "Compact me")]);
    let encoded = encode_responses_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();

    // Whitespace-only strings and empty objects across opaque payload fields must fail closed.
    for invalid_payload in [
        br#"{"id":"cmp_op_0","output":[{"type":"compaction_v2","encrypted_content":"   "}]}"#.as_slice(),
        br#"{"id":"cmp_op_1","output":[{"type":"compaction_v2","opaque_payload":" \t\n "}]}"#.as_slice(),
        br#"{"id":"cmp_op_2","output":[{"type":"compaction_v2","data":"   "}]}"#.as_slice(),
        br#"{"id":"cmp_op_3","output":[{"type":"compaction_v2","data":{}}]}"#.as_slice(),
        br#"{"id":"cmp_op_4","output":[{"type":"compaction_v2","encrypted_content":null,"opaque_payload":"  ","data":{}}]}"#.as_slice(),
    ] {
        assert!(
            matches!(
                parse_responses_compaction_response(
                    invalid_payload,
                    TurnId::new(1),
                    &encoded,
                    None,
                ),
                Err(OpenAiError::MalformedResponse(_))
            ),
            "whitespace/empty opaque compaction item must fail closed"
        );
    }

    // Empty, null, whitespace, or empty-object `encrypted_content` / `opaque_payload` must NOT
    // shadow a valid later payload field (`opaque_payload` or `data`).
    let null_shadow_opaque = r#"{"type":"compaction_v2","id":"op_1","encrypted_content":null,"opaque_payload":"opaque_blob_1"}"#;
    let body_1 = format!(r#"{{"id":"resp_op_1","output":[{null_shadow_opaque}]}}"#);
    let parsed_1 =
        parse_responses_compaction_response(body_1.as_bytes(), TurnId::new(1), &encoded, None)
            .unwrap();
    assert_eq!(
        parsed_1.compaction_item,
        ResponsesCompactionItem::Opaque {
            item_type: "compaction_v2".to_owned(),
            id: Some("op_1".to_owned()),
            raw_json: null_shadow_opaque.to_owned(),
        }
    );

    let empty_shadow_data_obj = r#"{"type":"compaction_future","id":"op_2","encrypted_content":"","opaque_payload":"   ","data":{"version":2,"blob":"abc"}}"#;
    let body_2 = format!(r#"{{"id":"resp_op_2","output":[{empty_shadow_data_obj}]}}"#);
    let parsed_2 =
        parse_responses_compaction_response(body_2.as_bytes(), TurnId::new(1), &encoded, None)
            .unwrap();
    assert_eq!(
        parsed_2.compaction_item,
        ResponsesCompactionItem::Opaque {
            item_type: "compaction_future".to_owned(),
            id: Some("op_2".to_owned()),
            raw_json: empty_shadow_data_obj.to_owned(),
        }
    );

    let empty_obj_shadow_data_str = r#"{"type":"compaction_v3","id":"op_3","encrypted_content":{},"data":"valid_data_payload"}"#;
    let body_3 = format!(r#"{{"id":"resp_op_3","output":[{empty_obj_shadow_data_str}]}}"#);
    let parsed_3 =
        parse_responses_compaction_response(body_3.as_bytes(), TurnId::new(1), &encoded, None)
            .unwrap();
    assert_eq!(
        parsed_3.compaction_item,
        ResponsesCompactionItem::Opaque {
            item_type: "compaction_v3".to_owned(),
            id: Some("op_3".to_owned()),
            raw_json: empty_obj_shadow_data_str.to_owned(),
        }
    );

    // Malformed whitespace-only `compaction_*` item alongside a valid `compaction` item is
    // stripped from `replacement_history` rather than forwarded.
    let mixed = br#"{"id":"resp_op_mix","output":[{"type":"compaction_v2","encrypted_content":"   "},{"type":"compaction","id":"cmp_good","encrypted_content":"enc_real"}]}"#;
    let parsed_mixed =
        parse_responses_compaction_response(mixed, TurnId::new(1), &encoded, None).unwrap();
    assert_eq!(parsed_mixed.replacement_history.len(), 1);
    assert_eq!(
        parsed_mixed.compaction_item,
        ResponsesCompactionItem::EncryptedCompaction {
            id: Some("cmp_good".to_owned()),
            encrypted_content: "enc_real".to_owned(),
            created_by: None,
        }
    );
}
