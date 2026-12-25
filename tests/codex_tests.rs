//! Comprehensive tests for the `OpenAI` Codex (`ChatGPT` `OAuth`) Responses backend:
//! endpoint resolution, identity/security validation (`R19`), request transformation, attestation
//! headers, remote compaction (`/responses/compact`), real local mock HTTP server streaming with
//! [`oms_security_runtime::ScopedHttpCredentialBroker`], and optional `oms-auth` integration.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, CredentialScope, ExecutionOwner, LogicalCallId, MessageRole,
    ModelRequestOptions, PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId,
    ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, ReplayMode, RunId,
    SamplingParams, SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, ChatGptAccountId,
    CodexAttestationProvider, CodexCompactionItem, CodexCompactionOptions,
    CodexCompactionReplayPayload, CodexReasoningSummary, CodexResponsesConfig,
    CodexResponsesProvider, CodexTextVerbosity, DEFAULT_CODEX_COMPACT_ENDPOINT,
    DEFAULT_CODEX_RESPONSES_ENDPOINT, EncodeOptions, FixedClock, ImageDetail,
    InMemoryImagePayloadResolver, InMemoryReplayPayloadStore, MAX_CODEX_HEADER_BYTES,
    MAX_OPENAI_PROMPT_CACHE_KEY_LEN, ModelProvider, OpenAiApiKind, OpenAiError, PROVIDER_MODULE_ID,
    ReplayPayloadStore, RetryPolicy, StaticCodexAttestationProvider, codex_headers,
    codex_routing_hint, encode_codex_compaction_request,
    encode_codex_responses_request_with_options, is_official_codex_endpoint,
    normalize_codex_reasoning_effort, normalize_openai_prompt_cache_key,
    parse_codex_compaction_response, resolve_chat_completions_endpoint,
    resolve_codex_compact_endpoint, resolve_codex_reset_credits_consume_endpoint,
    resolve_codex_reset_credits_endpoint, resolve_codex_responses_endpoint,
    resolve_codex_usage_endpoint, resolve_responses_compact_endpoint, resolve_responses_endpoint,
    sanitize_codex_call_id,
};
use oms_security_runtime::{BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::mpsc,
};

// ============================================================================
// Local Mock HTTP/1.1 Server Fixture (Real TCP Loopback)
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
    chunks: Vec<Vec<u8>>,
}

struct LocalCodexMockServer {
    base_url: String,
    captured: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl LocalCodexMockServer {
    async fn start(replies: Vec<MockHttpReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://127.0.0.1:{}", addr.port());
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = captured.clone();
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
                head.push_str("Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
                socket.write_all(head.as_bytes()).await.unwrap();
                for chunk in &reply.chunks {
                    let chunk_head = format!("{:x}\r\n", chunk.len());
                    socket.write_all(chunk_head.as_bytes()).await.unwrap();
                    socket.write_all(chunk).await.unwrap();
                    socket.write_all(b"\r\n").await.unwrap();
                    socket.flush().await.unwrap();
                }
                socket.write_all(b"0\r\n\r\n").await.unwrap();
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

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> CapturedHttpRequest {
    let mut raw = Vec::new();
    let mut scratch = [0u8; 4096];
    let header_end = loop {
        let bytes_read = socket.read(&mut scratch).await.unwrap();
        assert!(bytes_read > 0, "unexpected EOF while reading HTTP headers");
        raw.extend_from_slice(&scratch[..bytes_read]);
        if let Some(pos) = find_crlf_crlf(&raw) {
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

fn find_crlf_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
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
        cache_routing_key: Some(PromptCacheRoutingKey::new("codex-session-key").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-codex").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"codex-plan"),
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

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// Endpoint Resolution, Identity Validation & Redaction
// ============================================================================

#[test]
fn codex_endpoint_resolution_and_official_origin_boundary_checks() {
    assert_eq!(
        resolve_codex_responses_endpoint(""),
        DEFAULT_CODEX_RESPONSES_ENDPOINT
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://chatgpt.com/backend-api/"),
        "https://chatgpt.com/backend-api/codex/responses"
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://chatgpt.com/backend-api/codex"),
        "https://chatgpt.com/backend-api/codex/responses"
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://chatgpt.com/backend-api/codex/responses"),
        "https://chatgpt.com/backend-api/codex/responses"
    );

    assert_eq!(
        resolve_codex_compact_endpoint(""),
        DEFAULT_CODEX_COMPACT_ENDPOINT
    );
    assert_eq!(
        resolve_codex_compact_endpoint("https://chatgpt.com/backend-api/codex/responses"),
        "https://chatgpt.com/backend-api/codex/responses/compact"
    );
    assert_eq!(
        resolve_codex_compact_endpoint("http://127.0.0.1:8080"),
        "http://127.0.0.1:8080/codex/responses/compact"
    );

    assert!(is_official_codex_endpoint(DEFAULT_CODEX_RESPONSES_ENDPOINT));
    assert!(is_official_codex_endpoint(
        "https://chatgpt.com/backend-api"
    ));
    assert!(!is_official_codex_endpoint(
        "http://chatgpt.com/backend-api/codex/responses"
    ));
    assert!(!is_official_codex_endpoint(
        "https://chatgpt.com.evil.example/backend-api/codex/responses"
    ));
    assert!(!is_official_codex_endpoint(
        "https://chatgpt.com/backend-api-evil/codex/responses"
    ));

    assert_eq!(codex_routing_hint("gpt-5.4", None), "model=gpt-5.4");
    assert_eq!(
        codex_routing_hint("gpt-5.4", Some("priority")),
        "model=gpt-5.4;tier=priority"
    );
}

#[test]
fn codex_identities_and_attestation_reject_header_injection_and_redact_debug() {
    let account = ChatGptAccountId::new("acct_codex_workspace_99").unwrap();
    assert_eq!(account.as_str(), "acct_codex_workspace_99");
    assert!(!format!("{account:?}").contains("acct_codex_workspace_99"));
    assert!(ChatGptAccountId::new("").is_err());
    assert!(ChatGptAccountId::new(" leading").is_err());
    assert!(ChatGptAccountId::new("acct\r\nX-Evil: 1").is_err());

    let attestation = StaticCodexAttestationProvider::new("attest-secret-envelope-xyz").unwrap();
    assert!(!format!("{attestation:?}").contains("attest-secret-envelope-xyz"));
    assert!(StaticCodexAttestationProvider::new("").is_err());
    assert!(StaticCodexAttestationProvider::new("bad\nheader").is_err());

    // `no_constraint` residency sentinel is automatically stripped so Codex never answers 404.
    let cfg = CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("codex-acct-1").unwrap(),
        SecretHandleId::new("codex-oauth-handle").unwrap(),
    )
    .with_residency("no_constraint");
    assert_eq!(cfg.residency, None);
    assert!(cfg.validate().is_ok());

    let bad_redirect = cfg.with_redirect_policy(RedirectPolicy::AllowListedOrigins {
        origins: vec!["https://evil.example".to_owned()],
    });
    assert!(bad_redirect.validate().is_err());
}

// ============================================================================
// Codex Request Transformer & Call-ID Sanitization
// ============================================================================

#[test]
fn codex_request_transformer_enforces_stateless_contract_and_strips_unsupported_params() {
    assert_eq!(normalize_codex_reasoning_effort("none"), Some("none"));
    assert_eq!(normalize_codex_reasoning_effort("high"), Some("high"));
    assert_eq!(normalize_codex_reasoning_effort("max"), Some("xhigh"));
    assert_eq!(normalize_codex_reasoning_effort("off"), None);

    assert_eq!(sanitize_codex_call_id("call_valid_01"), "call_valid_01");
    assert_eq!(sanitize_codex_call_id("call_abc|fc_item_99"), "call_abc");
    let oversized = "x".repeat(90);
    let sanitized_long = sanitize_codex_call_id(&oversized);
    assert!(sanitized_long.len() <= 64);
    assert!(
        sanitized_long
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    );

    let png_bytes = b"\x89PNG\r\n\x1a\ncodex-image";
    let img_ref = BlobRef::new("blob:codex-img").unwrap();
    let mut img_resolver = InMemoryImagePayloadResolver::new();
    img_resolver.insert(img_ref.clone(), png_bytes.to_vec());

    let cfg = CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("codex-acct").unwrap(),
        SecretHandleId::new("codex-oauth-handle").unwrap(),
    )
    .with_chatgpt_account_id(ChatGptAccountId::new("acct_ws_1").unwrap())
    .with_instructions_override("Base Codex instructions.")
    .with_reasoning_effort("high")
    .with_reasoning_summary(Some(CodexReasoningSummary::Concise))
    .with_text_verbosity(CodexTextVerbosity::Medium)
    .with_extra_include(vec![
        "reasoning.encrypted_content".to_owned(),
        "web_search_call.action.sources".to_owned(),
    ]);

    let plan = sample_plan(vec![
        CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::System,
            content: vec![ContentBlock::Text {
                text: "System rule hoisted into instructions.".to_owned(),
            }],
            created_at_unix_ms: 1_700_000_000_001,
            injection_receipts: Vec::new(),
        },
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![
                ContentBlock::Text {
                    text: "Analyze screenshot".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: img_ref,
                    media_type: "image/png".to_owned(),
                },
            ],
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
    ]);

    let sampling = SamplingParams::new()
        .with_temperature(0.7)
        .unwrap()
        .with_top_p(0.8)
        .unwrap()
        .with_max_output_tokens(4096)
        .unwrap()
        .with_stop_sequences(vec!["END".to_owned()])
        .unwrap();
    let req_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(sampling)
        .unwrap();

    let encode_opts = EncodeOptions::new(1_700_000_000_500)
        .with_image_resolver(&img_resolver)
        .with_image_detail(ImageDetail::High)
        .with_request_options(&req_opts);

    let encoded = encode_codex_responses_request_with_options(&cfg, &plan, &encode_opts).unwrap();
    let body = &encoded.body;

    assert_eq!(body["model"], "gpt-5.4");
    assert_eq!(body["store"], false);
    assert_eq!(body["stream"], true);
    assert_eq!(
        body["instructions"],
        "Base Codex instructions.\n\nSystem rule hoisted into instructions."
    );
    assert_eq!(body["reasoning"]["effort"], "high");
    assert_eq!(body["reasoning"]["summary"], "concise");
    assert_eq!(body["text"]["verbosity"], "medium");
    assert_eq!(
        body["include"],
        json!([
            "reasoning.encrypted_content",
            "web_search_call.action.sources"
        ])
    );
    assert_eq!(body["service_tier"], "priority");
    assert_eq!(body["prompt_cache_retention"], "24h");
    assert_eq!(body["prompt_cache_key"], "codex-session-key");

    // Unsupported Codex parameters are strictly stripped!
    assert!(body.get("previous_response_id").is_none());
    assert!(body.get("max_output_tokens").is_none());
    assert!(body.get("max_completion_tokens").is_none());
    assert!(body.get("temperature").is_none());
    assert!(body.get("top_p").is_none());
    assert!(body.get("stop").is_none());

    // System message was hoisted out of `input`; only the user multimodal message remains.
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 1);
    assert_eq!(input[0]["role"], "user");
    assert_eq!(input[0]["content"][1]["type"], "input_image");
    assert_eq!(input[0]["content"][1]["detail"], "high");

    // Responses Lite mode moves instructions + tools into leading developer items and strips image detail.
    let lite_cfg = cfg.with_responses_lite(true);
    let lite_encoded =
        encode_codex_responses_request_with_options(&lite_cfg, &plan, &encode_opts).unwrap();
    let lite_body = &lite_encoded.body;
    assert!(lite_body.get("instructions").is_none());
    assert!(lite_body.get("tools").is_none());
    assert_eq!(lite_body["parallel_tool_calls"], false);
    assert_eq!(lite_body["tool_choice"], "auto");
    assert_eq!(lite_body["reasoning"]["context"], "all_turns");
    let lite_input = lite_body["input"].as_array().unwrap();
    assert_eq!(lite_input[0]["type"], "additional_tools");
    assert_eq!(lite_input[1]["role"], "developer");
    assert!(lite_input[2]["content"][1].get("detail").is_none());
}

// ============================================================================
// End-to-End Local Mock HTTP Server + Real `ScopedHttpCredentialBroker`
// ============================================================================

struct FailingAttestationProvider;

#[async_trait]
impl CodexAttestationProvider for FailingAttestationProvider {
    async fn attestation_header(
        &self,
        _account_id: &ChatGptAccountId,
    ) -> Result<Option<String>, OpenAiError> {
        Ok(Some("bad\r\nX-Injected: 1".to_owned()))
    }
}

#[tokio::test]
async fn codex_streams_sse_with_brokered_oauth_headers_retry_and_attestation_over_local_http_server()
 {
    let raw_oauth_token = "eyJ.codex-oauth-access-secret-never-in-provider-struct.sig";
    let reasoning_item = r#"{"type":"reasoning","id":"rs_codex_1","summary":[{"type":"summary_text","text":"Checking"}],"encrypted_content":"enc_codex_blob_01"}"#;
    let sse_chunk_1 = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_codex_live\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"Hello from \"}\n\n"
    );
    let sse_chunk_2 = format!(
        "event: response.output_item.done\n\
data: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{reasoning_item}}}\n\n\
event: response.output_text.delta\n\
data: {{\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"Codex!\"}}\n\n\
event: response.completed\n\
data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_codex_live\",\"status\":\"completed\",\"store\":false,\"usage\":{{\"input_tokens\":22,\"output_tokens\":7,\"output_tokens_details\":{{\"reasoning_tokens\":3}}}}}}}}\n\n"
    );

    let server = LocalCodexMockServer::start(vec![
        // Attempt 1: transient 429 with Retry-After: 0 triggers pre-delta retry!
        MockHttpReply {
            status_line: "429 Too Many Requests",
            headers: vec![("Content-Type", "application/json"), ("Retry-After", "0")],
            chunks: vec![
                br#"{"error":{"code":"rate_limit_exceeded","message":"Try again"}}"#.to_vec(),
            ],
        },
        // Attempt 2: real chunked SSE streaming response!
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![sse_chunk_1.as_bytes().to_vec(), sse_chunk_2.into_bytes()],
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("codex-primary").unwrap();
    let secret_handle = SecretHandleId::new("codex-oauth-live-handle").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                secret_handle.clone(),
                raw_oauth_token,
                vec![server.base_url.clone()],
                vec!["/codex/responses".to_owned()],
            )
            .unwrap()
            .with_credential_scope(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
        )
        .unwrap();

    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_chatgpt_account_id(ChatGptAccountId::new("acct_live_987").unwrap())
            .with_residency("eu")
            .with_instructions_override("Be concise.")
            .with_reasoning_effort("medium")
            .with_retry_policy(
                RetryPolicy::default()
                    .with_max_attempts(3)
                    .with_base_delay(Duration::from_millis(1))
                    .with_max_delay(Duration::from_millis(10)),
            );

    // Ensure raw OAuth token NEVER exists in config Debug or JSON!
    assert!(!format!("{cfg:?}").contains(raw_oauth_token));
    assert!(
        !serde_json::to_string(&cfg)
            .unwrap()
            .contains(raw_oauth_token)
    );

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let attestation = Arc::new(StaticCodexAttestationProvider::new("oai-attest-v1-token").unwrap());
    let codex_provider = CodexResponsesProvider::new(cfg.clone(), broker.clone())
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)))
        .with_replay_store(replay_store.clone())
        .with_attestation_provider(attestation);

    let any_provider = AnyOpenAiProvider::from(codex_provider);
    assert_eq!(any_provider.api_kind(), OpenAiApiKind::CodexResponses);
    let dyn_provider: Arc<dyn ModelProvider> = any_provider.into_arc_provider();

    let plan = sample_plan(vec![user_message(1, "Say hi")]);
    let options = ModelRequestOptions::new().with_service_tier(ServiceTier::Fast);
    let (tx, rx) = mpsc::channel(32);
    let result = dyn_provider
        .stream_turn_with_options(plan, options, tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    let captured = server.captured();
    server.finish().await;

    assert_eq!(captured.len(), 2, "429 attempt 1 + 200 SSE attempt 2");
    for req in &captured {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/codex/responses");
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer eyJ.codex-oauth-access-secret-never-in-provider-struct.sig")
        );
        assert_eq!(
            req.headers
                .get(codex_headers::ACCOUNT_ID)
                .map(String::as_str),
            Some("acct_live_987")
        );
        assert_eq!(
            req.headers
                .get(codex_headers::ORIGINATOR)
                .map(String::as_str),
            Some(CODEX_ORIGINATOR)
        );
        assert_eq!(
            req.headers.get(codex_headers::VERSION).map(String::as_str),
            Some(CODEX_CLIENT_VERSION)
        );
        assert_eq!(
            req.headers
                .get(codex_headers::ROUTING_HINT)
                .map(String::as_str),
            Some("model=gpt-5.4;tier=priority")
        );
        assert_eq!(
            req.headers
                .get(codex_headers::RESIDENCY)
                .map(String::as_str),
            Some("eu")
        );
        assert_eq!(
            req.headers
                .get(codex_headers::ATTESTATION)
                .map(String::as_str),
            Some("oai-attest-v1-token")
        );
        assert_eq!(
            req.headers
                .get(codex_headers::SESSION_ID)
                .map(String::as_str),
            Some("codex-session-key")
        );
        let wire_body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(wire_body["store"], false);
        assert_eq!(wire_body["stream"], true);
        assert_eq!(wire_body["service_tier"], "priority");
        assert_eq!(wire_body["instructions"], "Be concise.");
        assert_eq!(wire_body["include"], json!(["reasoning.encrypted_content"]));
    }

    assert_eq!(result.response_id.as_deref(), Some("resp_codex_live"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.continuation, None,
        "Codex store:false must never mint a continuation"
    );
    assert!(result.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Hello from Codex!"
    )));
    assert!(result.replay_attachments.iter().any(|att| {
        att.replay_mode == ReplayMode::SignedBlock
            && replay_store.load_bytes(&att.payload_ref).is_some()
    }));

    let text_deltas: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text_deltas, vec!["Hello from ", "Codex!"]);

    // Rejects malicious attestation header value containing CRLF injection fail-closed.
    let bad_provider = CodexResponsesProvider::new(cfg, broker)
        .unwrap()
        .with_attestation_provider(Arc::new(FailingAttestationProvider));
    let (tx_bad, _rx_bad) = mpsc::channel(4);
    let err = bad_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Hi")]), tx_bad)
        .await
        .expect_err("CRLF in attestation value must fail closed");
    assert!(matches!(err, OpenAiError::InvalidConfig(_)));
}

// ============================================================================
// Codex Remote Compaction Helper (`/responses/compact`)
// ============================================================================

#[tokio::test]
async fn codex_remote_compaction_posts_to_compact_endpoint_and_persists_native_attachment() {
    let compact_response_json = json!({
        "output": [
            {
                "type": "compaction",
                "id": "cmp_001",
                "encrypted_content": "enc_compact_payload_abc"
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Compacted state ready." }]
            }
        ],
        "usage": {
            "input_tokens": 500,
            "output_tokens": 40,
            "input_tokens_details": { "cached_tokens": 200 },
            "output_tokens_details": { "reasoning_tokens": 0 }
        }
    });

    let server = LocalCodexMockServer::start(vec![MockHttpReply {
        status_line: "200 OK",
        headers: vec![("Content-Type", "application/json")],
        chunks: vec![serde_json::to_vec(&compact_response_json).unwrap()],
    }])
    .await;

    let affinity = ProviderAccountAffinity::new("codex-compact-acct").unwrap();
    let secret_handle = SecretHandleId::new("codex-compact-handle").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                secret_handle.clone(),
                "oauth-compact-token",
                vec![server.base_url.clone()],
                vec![
                    "/codex/responses".to_owned(),
                    "/codex/responses/compact".to_owned(),
                ],
            )
            .unwrap()
            .with_credential_scope(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
        )
        .unwrap();

    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_chatgpt_account_id(ChatGptAccountId::new("acct_compact_1").unwrap())
            .with_instructions_override("Base instructions.");
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider = CodexResponsesProvider::new(cfg.clone(), broker)
        .unwrap()
        .with_replay_store(replay_store.clone());

    let plan = sample_plan(vec![
        user_message(1, "Turn one"),
        user_message(2, "Turn two"),
    ]);
    let compact_opts = CodexCompactionOptions::new()
        .with_extra_instructions("Preserve architectural decisions.")
        .with_operation_id("op-compact-1");

    let compacted = provider.compact_remote(&plan, &compact_opts).await.unwrap();
    let captured = server.captured();
    server.finish().await;

    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].path, "/codex/responses/compact");
    assert_eq!(
        captured[0].headers.get("authorization").map(String::as_str),
        Some("Bearer oauth-compact-token")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::ACCOUNT_ID)
            .map(String::as_str),
        Some("acct_compact_1")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::ROUTING_HINT)
            .map(String::as_str),
        Some("model=gpt-5.4")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::SESSION_ID)
            .map(String::as_str),
        Some("codex-session-key")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::CLIENT_REQUEST_ID)
            .map(String::as_str),
        Some("op-compact-1")
    );
    let compact_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(compact_body["model"], "gpt-5.4");
    assert_eq!(
        compact_body["instructions"],
        "Base instructions.\n\nPreserve architectural decisions."
    );
    assert!(compact_body.get("stream").is_none());

    assert_eq!(compacted.replacement_history.len(), 2);
    assert_eq!(
        compacted.compaction_item,
        CodexCompactionItem::EncryptedCompaction {
            id: Some("cmp_001".to_owned()),
            encrypted_content: "enc_compact_payload_abc".to_owned(),
        }
    );
    assert_eq!(compacted.usage.unwrap().input_tokens, 500);
    let attachment = compacted
        .replay_attachment
        .expect("NativeCompaction attachment must be persisted");
    assert_eq!(attachment.replay_mode, ReplayMode::NativeCompaction);
    let stored_bytes = replay_store
        .load_bytes(&attachment.payload_ref)
        .expect("stored compaction payload bytes");
    let decoded: CodexCompactionReplayPayload = serde_json::from_slice(&stored_bytes).unwrap();
    assert_eq!(decoded.compaction_item, compacted.compaction_item);
    assert_eq!(decoded.operation_id.as_deref(), Some("op-compact-1"));

    // Malformed compaction response missing compaction item fails closed.
    let encoded_req = encode_codex_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
        &compact_opts,
    )
    .unwrap();
    let bad_resp = br#"{"output":[{"type":"message","role":"assistant","content":[]}]}"#;
    let err = parse_codex_compaction_response(bad_resp, TurnId::new(1), &encoded_req, None)
        .expect_err("compaction response without compaction item must fail closed");
    assert!(matches!(err, OpenAiError::MalformedResponse(_)));

    // Projection constraints protect compatible NativeCompaction attachments.
    let mut plan_with_compaction = plan;
    plan_with_compaction.replay_attachments = vec![attachment];
    let constraints = provider.compute_projection_constraints(&plan_with_compaction);
    assert!(
        !constraints.protected_spans.is_empty(),
        "NativeCompaction attachment must register a protected span"
    );
}

#[tokio::test]
async fn codex_omits_attestation_without_account_id_and_replays_encrypted_reasoning_verbatim() {
    let raw_reasoning_item = r#"{"type":"reasoning", "id":"rs_codex_v", "summary":[{"type":"summary_text","text":"Think"}], "encrypted_content":"enc_verbatim_codex_\u0041"}"#;
    let turn_1_sse = format!(
        "event: response.created\n\
data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_c1\",\"status\":\"in_progress\",\"store\":false}}}}\n\n\
event: response.output_item.done\n\
data: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{raw_reasoning_item}}}\n\n\
event: response.output_text.delta\n\
data: {{\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"Turn 1 answer\"}}\n\n\
event: response.completed\n\
data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_c1\",\"status\":\"completed\",\"store\":false}}}}\n\n"
    );
    let turn_2_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_c2\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Turn 2 answer\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_c2\",\"status\":\"completed\",\"store\":false}}\n\n"
    );

    let server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![turn_1_sse.into_bytes()],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![turn_2_sse.as_bytes().to_vec()],
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("codex-no-acct").unwrap();
    let secret_handle = SecretHandleId::new("codex-oauth-handle-2").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                secret_handle.clone(),
                "oauth-token-no-acct",
                vec![server.base_url.clone()],
                vec!["/codex/responses".to_owned()],
            )
            .unwrap()
            .with_credential_scope(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
        )
        .unwrap();

    // No `chatgpt_account_id` set, even though an attestation provider is attached:
    // both `chatgpt-account-id` and `x-oai-attestation` must be omitted cleanly!
    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_reasoning_effort("medium");
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider = CodexResponsesProvider::new(cfg, broker)
        .unwrap()
        .with_replay_store(replay_store)
        .with_attestation_provider(Arc::new(FailingAttestationProvider));

    let plan_1 = sample_plan(vec![user_message(1, "First question")]);
    let (tx_1, _rx_1) = mpsc::channel(16);
    let result_1 = provider.stream_turn_typed(plan_1, tx_1).await.unwrap();

    let mut plan_2 = sample_plan(vec![
        user_message(1, "First question"),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: result_1.assistant_content,
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
        user_message(3, "Follow-up"),
    ]);
    plan_2.turn_id = TurnId::new(2);
    plan_2.replay_attachments = result_1.replay_attachments;

    let (tx_2, _rx_2) = mpsc::channel(16);
    let result_2 = provider.stream_turn_typed(plan_2, tx_2).await.unwrap();
    let captured = server.captured();
    server.finish().await;

    assert_eq!(result_2.response_id.as_deref(), Some("resp_c2"));
    assert_eq!(captured.len(), 2);
    assert!(!captured[0].headers.contains_key(codex_headers::ACCOUNT_ID));
    assert!(!captured[0].headers.contains_key(codex_headers::ATTESTATION));

    // Turn 2 body must carry the verbatim encrypted reasoning JSON (preserving spaces and `\u0041`).
    let turn_2_raw = String::from_utf8(captured[1].body.clone()).unwrap();
    assert!(
        turn_2_raw.contains(raw_reasoning_item),
        "Codex turn 2 must replay encrypted reasoning verbatim: {turn_2_raw}"
    );
}

// ============================================================================
// Optional `oms-auth` Integration Test (`feature = "oms-auth"`)
// ============================================================================

#[cfg(feature = "oms-auth")]
#[tokio::test]
async fn codex_integrates_with_oms_auth_brokered_oauth_handle_without_exposing_raw_tokens() {
    use oms_auth::{CredentialSecret, CredentialStore, OAuthTokenSecret, ProviderId, SecretString};
    use oms_provider_openai::codex_broker_registration_spec;

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            drop(std::fs::remove_dir_all(&self.0));
        }
    }

    let raw_access_token = "eyJ.oms-auth-codex-token-isolated.sig";
    let sse_reply = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_auth_bridge\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"OAuth brokered!\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_auth_bridge\",\"status\":\"completed\",\"store\":false}}\n\n"
    );
    let server = LocalCodexMockServer::start(vec![MockHttpReply {
        status_line: "200 OK",
        headers: vec![("Content-Type", "text/event-stream")],
        chunks: vec![sse_reply.as_bytes().to_vec()],
    }])
    .await;

    let temp_root = TempDirGuard(std::env::temp_dir().join(format!(
        "oms-provider-openai-codex-auth-test-{}",
        std::process::id()
    )));
    if temp_root.0.exists() {
        std::fs::remove_dir_all(&temp_root.0).unwrap();
    }
    let db_path = temp_root.0.join("agent.db");
    let vault_dir = temp_root.0.join("vault");
    let store = CredentialStore::open_with_private_file_vault(&db_path, vault_dir).unwrap();
    let oauth_secret = CredentialSecret::oauth(
        OAuthTokenSecret::new(SecretString::new(raw_access_token).unwrap())
            .with_account_id("acct_from_oms_auth_42")
            .with_email("codex-user@example.com")
            .with_org_id("org-codex-1"),
    );
    let meta = store
        .upsert_credential(&ProviderId::openai_codex(), &oauth_secret, true)
        .unwrap();

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let reg_spec = codex_broker_registration_spec(&server.base_url).unwrap();
    let handle = store
        .register_in_broker(meta.id, &broker, &reg_spec)
        .unwrap();

    let mut cfg =
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &handle, Some(&meta)).unwrap();
    cfg.endpoint_url = resolve_codex_responses_endpoint(&server.base_url);

    // Verify raw access token never leaked into metadata, handle, or provider config.
    assert!(!format!("{meta:?}").contains(raw_access_token));
    assert!(!format!("{handle:?}").contains(raw_access_token));
    assert!(!format!("{cfg:?}").contains(raw_access_token));
    assert_eq!(
        cfg.chatgpt_account_id
            .as_ref()
            .map(ChatGptAccountId::as_str),
        Some("acct_from_oms_auth_42")
    );

    let provider = CodexResponsesProvider::new(cfg, broker).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Ping")]), tx)
        .await
        .unwrap();

    let captured = server.captured();
    server.finish().await;

    assert_eq!(result.response_id.as_deref(), Some("resp_auth_bridge"));
    assert_eq!(captured.len(), 1);
    assert_eq!(
        captured[0].headers.get("authorization").map(String::as_str),
        Some("Bearer eyJ.oms-auth-codex-token-isolated.sig")
    );
    assert_eq!(
        captured[0]
            .headers
            .get(codex_headers::ACCOUNT_ID)
            .map(String::as_str),
        Some("acct_from_oms_auth_42")
    );

    // Wrong provider handle fails closed.
    let mut wrong_provider_handle = handle.clone();
    wrong_provider_handle.provider = ProviderId::anthropic();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &wrong_provider_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Wrong provider_instance scope fails closed.
    let mut wrong_scope_handle = handle.clone();
    wrong_scope_handle.provider_instance = "oms/provider-other".to_owned();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &wrong_scope_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Mismatched credential metadata (`meta.id != handle.credential_id`, provider, affinity, or
    // identity_key) fails closed so a different account's `chatgpt-account-id` cannot be bound.
    let other_secret = CredentialSecret::oauth(
        OAuthTokenSecret::new(SecretString::new("eyJ.second-account-token.sig").unwrap())
            .with_account_id("acct_other_workspace_99")
            .with_email("other-user@example.com")
            .with_org_id("org-codex-2"),
    );
    let other_meta = store
        .upsert_credential(&ProviderId::openai_codex(), &other_secret, false)
        .unwrap();
    assert_ne!(other_meta.id, handle.credential_id);
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &handle, Some(&other_meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut wrong_meta_provider = meta.clone();
    wrong_meta_provider.provider = ProviderId::anthropic();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &handle, Some(&wrong_meta_provider)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut wrong_meta_affinity = meta.clone();
    wrong_meta_affinity.account_affinity = ProviderAccountAffinity::new("different-acct").unwrap();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &handle, Some(&wrong_meta_affinity)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut wrong_meta_identity = meta.clone();
    wrong_meta_identity.identity_key = other_meta.identity_key.clone();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &handle, Some(&wrong_meta_identity)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Misconfigured brokered handles not using `authorization` / `Bearer ` fail closed.
    let mut wrong_header_handle = handle.clone();
    wrong_header_handle.credential_header = "x-api-key".to_owned();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &wrong_header_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut missing_prefix_handle = handle.clone();
    missing_prefix_handle.credential_prefix = None;
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &missing_prefix_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut basic_prefix_handle = handle.clone();
    basic_prefix_handle.credential_prefix = Some("Basic ".to_owned());
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &basic_prefix_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let mut no_space_bearer_handle = handle.clone();
    no_space_bearer_handle.credential_prefix = Some("Bearer".to_owned());
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &no_space_bearer_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Unsafe model fails closed directly during config construction from handle.
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4;tier=ultrafast", &handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    drop(store);
    drop(temp_root);
}

// ============================================================================
// Endpoint Boundary, Continuation, Header Validation, and Broker Registration Regression Tests
// ============================================================================

#[test]
fn official_codex_endpoint_rejects_traversal_encoded_paths_backslashes_and_control_chars() {
    for valid in [
        "https://chatgpt.com/backend-api",
        "https://chatgpt.com/backend-api/",
        "https://chatgpt.com/backend-api/codex/responses",
        "https://chatgpt.com:443/backend-api/codex/responses/compact",
        "https://CHATGPT.COM/backend-api/codex/responses?trace=1",
    ] {
        assert!(
            is_official_codex_endpoint(valid),
            "expected official endpoint `{valid}` to pass"
        );
    }

    for malicious in [
        "https://chatgpt.com/backend-api/../other",
        "https://chatgpt.com/backend-api/..",
        "https://chatgpt.com/backend-api/../",
        "https://chatgpt.com/backend-api/codex/../../other",
        "https://chatgpt.com/backend-api/%2e%2e/other",
        "https://chatgpt.com/backend-api/%2E%2E/other",
        "https://chatgpt.com/backend-api/.%2e/other",
        "https://chatgpt.com/backend-api/codex%2f..%2fother",
        "https://chatgpt.com/backend-api/codex%2Fother",
        "https://chatgpt.com/backend-api/%5c..%5cother",
        "https://chatgpt.com/backend-api/%5Cother",
        "https://chatgpt.com/backend-api/..\\other",
        "https://chatgpt.com/backend-api\\..\\other",
        "https://chatgpt.com\\backend-api/codex",
        "https://chatgpt.com/backend-api\r\nX-Evil: 1",
        "https://chatgpt.com/backend-api\n",
        "https://chatgpt.com/backend-api\0",
        "https://chatgpt.com/backend-api\x7f",
        "https://chatgpt.com/backend-api/codex HTTP/1.1",
        "https://user@chatgpt.com/backend-api/codex/responses",
    ] {
        assert!(
            !is_official_codex_endpoint(malicious),
            "malicious endpoint `{malicious:?}` must be rejected"
        );
    }
}

#[tokio::test]
async fn codex_omitting_store_false_in_response_completed_never_emits_continuation_events() {
    // Neither `response.created` nor `response.completed` echoes `"store": false`.
    let sse_without_store_flag = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_proxy_no_store\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Stateless reply\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_proxy_no_store\",\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":3}}}\n\n"
    );
    // Also test a non-streaming JSON body omitting `"store": false` (pre-delta EventGate staging).
    let json_without_store_flag = json!({
        "id": "resp_proxy_json_no_store",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "JSON stateless reply" }]
        }],
        "usage": { "input_tokens": 8, "output_tokens": 4 }
    });

    let server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![sse_without_store_flag.as_bytes().to_vec()],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![serde_json::to_vec(&json_without_store_flag).unwrap()],
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("codex-stateless").unwrap();
    let secret_handle = SecretHandleId::new("codex-stateless-handle").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    broker
        .register_secret(
            BrokerSecretEntry::new(
                secret_handle.clone(),
                "oauth-stateless-token",
                vec![server.base_url.clone()],
                vec!["/codex/responses".to_owned()],
            )
            .unwrap()
            .with_credential_scope(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
        )
        .unwrap();

    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle);
    let provider = CodexResponsesProvider::new(cfg, broker).unwrap();

    for expected_id in ["resp_proxy_no_store", "resp_proxy_json_no_store"] {
        let (tx, rx) = mpsc::channel(32);
        let result = provider
            .stream_turn_typed(sample_plan(vec![user_message(1, "Hi")]), tx)
            .await
            .unwrap();
        let events = drain_events(rx).await;

        assert_eq!(result.response_id.as_deref(), Some(expected_id));
        assert_eq!(result.continuation, None);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ProviderEvent::ContinuationUpdated(_))),
            "Codex must never emit ContinuationUpdated when response omits `store: false`"
        );
        let completed_events: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                ProviderEvent::Completed(done) => Some(done),
                _ => None,
            })
            .collect();
        assert_eq!(completed_events.len(), 1);
        assert_eq!(
            completed_events[0].continuation, None,
            "Completed event must have continuation == None matching ProviderTurnResult"
        );
    }

    server.finish().await;
}

#[test]
fn codex_rejects_unsafe_model_values_in_config_plan_and_routing_hint_header() {
    let affinity = ProviderAccountAffinity::new("codex-model-guard").unwrap();
    let secret_handle = SecretHandleId::new("codex-model-guard-handle").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());

    let oversized_model = "m".repeat(MAX_CODEX_HEADER_BYTES + 1);
    let hint_overflow_model = "m".repeat(MAX_CODEX_HEADER_BYTES - 2);
    for bad_model in [
        "",
        "   ",
        "gpt-5.4\r\nX-Evil: 1",
        "gpt-5.4\n",
        "gpt-5.4\0",
        "gpt-5.4\x7f",
        "gpt-5.4;tier=ultrafast",
        oversized_model.as_str(),
        hint_overflow_model.as_str(),
    ] {
        let bad_cfg = CodexResponsesConfig::new(bad_model, affinity.clone(), secret_handle.clone());
        assert!(
            matches!(bad_cfg.validate(), Err(OpenAiError::InvalidConfig(_))),
            "config.validate() must reject model `{bad_model:?}`"
        );
        assert!(matches!(
            CodexResponsesProvider::new(bad_cfg, broker.clone()),
            Err(OpenAiError::InvalidConfig(_))
        ));
    }

    // Valid config, malicious `plan.model` override must fail closed in transform, compaction, and
    // direct `build_http_request`.
    let valid_cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
    let provider = CodexResponsesProvider::new(valid_cfg.clone(), broker).unwrap();
    let encode_opts = EncodeOptions::new(1_700_000_000_000);

    for bad_plan_model in [
        "gpt-5.4\r\nX-Evil: 1",
        "\r\n",
        "gpt-5.4\0",
        "gpt-5.4;tier=ultrafast",
        oversized_model.as_str(),
    ] {
        let mut plan = sample_plan(vec![user_message(1, "Hi")]);
        plan.model = bad_plan_model.to_owned();
        assert!(
            matches!(
                encode_codex_responses_request_with_options(&valid_cfg, &plan, &encode_opts),
                Err(OpenAiError::InvalidConfig(_))
            ),
            "encode_codex_responses_request_with_options must reject plan.model `{bad_plan_model:?}`"
        );
        assert!(
            matches!(
                encode_codex_compaction_request(
                    &valid_cfg,
                    &plan,
                    &encode_opts,
                    &CodexCompactionOptions::new(),
                ),
                Err(OpenAiError::InvalidConfig(_))
            ),
            "encode_codex_compaction_request must reject plan.model `{bad_plan_model:?}`"
        );
    }

    // Model that fits bare `model=...` (`250` bytes) but overflows `x-codex-routing-hint` once
    // `;tier=priority` is appended must also fail closed.
    let mut plan_near_limit = sample_plan(vec![user_message(1, "Hi")]);
    plan_near_limit.model = "m".repeat(MAX_CODEX_HEADER_BYTES - 10);
    let fast_opts = ModelRequestOptions::new().with_service_tier(ServiceTier::Fast);
    let fast_encode_opts = EncodeOptions::new(1_700_000_000_000).with_request_options(&fast_opts);
    assert!(matches!(
        encode_codex_responses_request_with_options(
            &valid_cfg,
            &plan_near_limit,
            &fast_encode_opts
        ),
        Err(OpenAiError::InvalidConfig(_))
    ));

    // Mutating `EncodedCodexRequest::effective_model` after encoding still fails closed in
    // `build_http_request`.
    let clean_plan = sample_plan(vec![user_message(1, "Hi")]);
    let mut encoded =
        encode_codex_responses_request_with_options(&valid_cfg, &clean_plan, &encode_opts).unwrap();
    encoded.effective_model = "gpt-5.4;tier=ultrafast".to_owned();
    assert!(matches!(
        provider.build_http_request(&encoded, &clean_plan, None),
        Err(OpenAiError::InvalidConfig(_))
    ));
}

#[test]
fn codex_compaction_validates_operation_id_and_preserves_default_request_id_when_unset() {
    let affinity = ProviderAccountAffinity::new("codex-op-id").unwrap();
    let secret_handle = SecretHandleId::new("codex-op-id-handle").unwrap();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
    let provider = CodexResponsesProvider::new(cfg.clone(), broker).unwrap();
    let plan = sample_plan(vec![user_message(1, "Compact me")]);
    let encode_opts = EncodeOptions::new(1_700_000_000_000);

    let oversized_op_id = "o".repeat(MAX_CODEX_HEADER_BYTES + 1);
    for bad_op_id in [
        "",
        "   ",
        "op\r\nX-Evil: 1",
        "op\n",
        "op\0bad",
        "op\x7f",
        oversized_op_id.as_str(),
    ] {
        let opts = CodexCompactionOptions::new().with_operation_id(bad_op_id);
        assert!(
            matches!(
                encode_codex_compaction_request(&cfg, &plan, &encode_opts, &opts),
                Err(OpenAiError::InvalidConfig(_))
            ),
            "operation_id `{bad_op_id:?}` must fail closed"
        );
    }

    // Unset operation_id falls back to session/cache routing key in `x-client-request-id` and
    // persists `operation_id: None` in `CodexCompactionReplayPayload`.
    let unset_encoded =
        encode_codex_compaction_request(&cfg, &plan, &encode_opts, &CodexCompactionOptions::new())
            .unwrap();
    assert_eq!(unset_encoded.operation_id, None);
    let unset_req = provider
        .build_compaction_http_request(&unset_encoded, &plan, None)
        .unwrap();
    assert_eq!(
        unset_req
            .headers
            .get(codex_headers::SESSION_ID)
            .map(String::as_str),
        Some("codex-session-key")
    );
    assert_eq!(
        unset_req
            .headers
            .get(codex_headers::CLIENT_REQUEST_ID)
            .map(String::as_str),
        Some("codex-session-key")
    );

    let replay_store = InMemoryReplayPayloadStore::new();
    let compact_reply = serde_json::to_vec(&json!({
        "output": [{ "type": "compaction", "id": "cmp_unset", "encrypted_content": "enc_1" }]
    }))
    .unwrap();
    let parsed_unset = parse_codex_compaction_response(
        &compact_reply,
        TurnId::new(1),
        &unset_encoded,
        Some(&replay_store),
    )
    .unwrap();
    let unset_bytes = replay_store
        .load_bytes(&parsed_unset.replay_attachment.unwrap().payload_ref)
        .unwrap();
    let unset_payload: CodexCompactionReplayPayload = serde_json::from_slice(&unset_bytes).unwrap();
    assert_eq!(unset_payload.operation_id, None);

    // Valid operation_id is trimmed, forwarded in `x-client-request-id`, and stored in replay
    // payload; mutating it to an invalid value after encoding still fails closed in request build.
    let mut set_encoded = encode_codex_compaction_request(
        &cfg,
        &plan,
        &encode_opts,
        &CodexCompactionOptions::new().with_operation_id("  op-compact-42  "),
    )
    .unwrap();
    assert_eq!(set_encoded.operation_id.as_deref(), Some("op-compact-42"));
    let set_req = provider
        .build_compaction_http_request(&set_encoded, &plan, None)
        .unwrap();
    assert_eq!(
        set_req
            .headers
            .get(codex_headers::CLIENT_REQUEST_ID)
            .map(String::as_str),
        Some("op-compact-42")
    );
    set_encoded.operation_id = Some("bad\r\nX-Injected: 1".to_owned());
    assert!(matches!(
        provider.build_compaction_http_request(&set_encoded, &plan, None),
        Err(OpenAiError::InvalidConfig(_))
    ));
}

#[test]
fn codex_compaction_normalizes_long_prompt_cache_key_to_match_responses_request() {
    let affinity = ProviderAccountAffinity::new("codex-cache-key").unwrap();
    let secret_handle = SecretHandleId::new("codex-cache-key-handle").unwrap();
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
    let encode_opts = EncodeOptions::new(1_700_000_000_000);

    let long_key = "codex-workspace-session-branch-routing-key-".repeat(4);
    assert!(long_key.len() > MAX_OPENAI_PROMPT_CACHE_KEY_LEN);
    let expected = normalize_openai_prompt_cache_key(&long_key).unwrap();
    assert_eq!(expected.len(), MAX_OPENAI_PROMPT_CACHE_KEY_LEN);
    assert!(expected.starts_with("pc_"));

    let mut long_plan = sample_plan(vec![user_message(1, "Compact with long key")]);
    long_plan.cache_routing_key = Some(PromptCacheRoutingKey::new(long_key).unwrap());

    let responses_encoded =
        encode_codex_responses_request_with_options(&cfg, &long_plan, &encode_opts).unwrap();
    let compact_encoded = encode_codex_compaction_request(
        &cfg,
        &long_plan,
        &encode_opts,
        &CodexCompactionOptions::new(),
    )
    .unwrap();

    assert_eq!(
        compact_encoded.body["prompt_cache_key"],
        responses_encoded.body["prompt_cache_key"]
    );
    assert_eq!(compact_encoded.body["prompt_cache_key"], expected);

    // Keys within the 64-byte wire limit are preserved verbatim.
    let short_plan = sample_plan(vec![user_message(1, "Compact with short key")]);
    let short_compact = encode_codex_compaction_request(
        &cfg,
        &short_plan,
        &encode_opts,
        &CodexCompactionOptions::new(),
    )
    .unwrap();
    assert_eq!(short_compact.body["prompt_cache_key"], "codex-session-key");
}

#[cfg(feature = "oms-auth")]
#[test]
fn codex_broker_registration_specs_reject_queries_fragments_and_path_traversal() {
    use oms_provider_openai::{
        codex_broker_registration_spec, codex_quota_broker_registration_spec,
    };
    use oms_security_runtime::path_matches_prefixes;

    for malformed in [
        "https://chatgpt.com?x=/wham/usage",
        "https://chatgpt.com#x=/wham/usage",
        "https://chatgpt.com?x=/codex/responses",
        "https://chatgpt.com#x=/codex/responses",
        "https://chatgpt.com/?x=1",
        "https://chatgpt.com/#x=1",
        "https://chatgpt.com/backend-api?x=1",
        "https://chatgpt.com/backend-api#x=1",
        "https://chatgpt.com/backend-api/codex/responses?trace=1",
        "https://chatgpt.com/backend-api/wham/usage#section",
        "https://chatgpt.com/backend-api/../other",
        "https://chatgpt.com/backend-api/..",
        "https://chatgpt.com/backend-api/./codex",
        "https://chatgpt.com/backend-api/.",
        "https://chatgpt.com/backend-api/%2e%2e/other",
        "https://chatgpt.com/backend-api/%2E%2E/other",
        "https://chatgpt.com/backend-api/codex%2fother",
        "https://chatgpt.com/backend-api/codex%2Fother",
        "https://chatgpt.com/backend-api/%5cother",
        "https://chatgpt.com/backend-api/%5Cother",
        "https://user@chatgpt.com/backend-api/wham/usage",
        "https://chatgpt.com evil/backend-api/wham/usage",
        "https://chatgpt.com\\backend-api/wham/usage",
        "https://chatgpt.com/backend-api\r\nX-Evil: 1",
        "\r\n",
        "\0",
        "ftp://chatgpt.com/backend-api",
    ] {
        assert!(
            matches!(
                codex_broker_registration_spec(malformed),
                Err(OpenAiError::InvalidConfig(_))
            ),
            "codex_broker_registration_spec must reject `{malformed:?}`"
        );
        assert!(
            matches!(
                codex_quota_broker_registration_spec(malformed),
                Err(OpenAiError::InvalidConfig(_))
            ),
            "codex_quota_broker_registration_spec must reject `{malformed:?}`"
        );
    }

    for quota_input in [
        "",
        "https://chatgpt.com/backend-api",
        "https://chatgpt.com/backend-api/",
        "https://chatgpt.com/backend-api/codex/responses",
        "https://chatgpt.com/backend-api/wham/usage",
        "https://chatgpt.com/backend-api/wham/usage/",
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits",
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume",
    ] {
        let quota_spec = codex_quota_broker_registration_spec(quota_input).unwrap();
        assert_eq!(quota_spec.allowed_origins, vec!["https://chatgpt.com"]);
        assert_eq!(
            quota_spec.allowed_path_prefixes,
            vec![
                "/backend-api/wham/usage",
                "/backend-api/wham/rate-limit-reset-credits",
                "/backend-api/wham/rate-limit-reset-credits/consume",
            ],
            "unexpected quota prefixes for input `{quota_input}`"
        );
        assert!(!path_matches_prefixes(
            "/backend-api/conversation",
            &quota_spec.allowed_path_prefixes
        ));
        assert!(!path_matches_prefixes(
            "/",
            &quota_spec.allowed_path_prefixes
        ));
    }

    for turn_input in [
        "",
        "https://chatgpt.com/backend-api",
        "https://chatgpt.com/backend-api/codex",
        "https://chatgpt.com/backend-api/codex/responses",
        "https://chatgpt.com/backend-api/codex/responses/compact",
    ] {
        let turn_spec = codex_broker_registration_spec(turn_input).unwrap();
        assert_eq!(turn_spec.allowed_origins, vec!["https://chatgpt.com"]);
        assert_eq!(
            turn_spec.allowed_path_prefixes,
            vec![
                "/backend-api/codex/responses",
                "/backend-api/codex/responses/compact",
            ],
            "unexpected turn prefixes for input `{turn_input}`"
        );
        assert!(!path_matches_prefixes(
            "/backend-api/conversation",
            &turn_spec.allowed_path_prefixes
        ));
        assert!(!path_matches_prefixes(
            "/",
            &turn_spec.allowed_path_prefixes
        ));
    }
}

#[test]
fn codex_compaction_parser_rejects_empty_compaction_summary_and_skips_malformed_items() {
    let affinity = ProviderAccountAffinity::new("codex-empty-summary").unwrap();
    let secret_handle = SecretHandleId::new("codex-empty-summary-handle").unwrap();
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
    let plan = sample_plan(vec![user_message(1, "Compact me")]);
    let encoded = encode_codex_compaction_request(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000),
        &CodexCompactionOptions::new(),
    )
    .unwrap();

    for empty_payload in [
        br#"{"output":[{"type":"compaction_summary"}]}"#.as_slice(),
        br#"{"output":[{"type":"compaction_summary","summary":""}]}"#.as_slice(),
        br#"{"output":[{"type":"compaction_summary","summary":"   ","text":"  "}]}"#.as_slice(),
        br#"{"output":[{"type":"compaction","encrypted_content":"   "}]}"#.as_slice(),
    ] {
        assert!(
            matches!(
                parse_codex_compaction_response(empty_payload, TurnId::new(1), &encoded, None),
                Err(OpenAiError::MalformedResponse(_))
            ),
            "empty Codex compaction item must fail closed"
        );
    }

    let mixed_payload = br#"{"output":[{"type":"compaction","id":"cmp_ok","encrypted_content":"enc_good"},{"type":"compaction_summary"}]}"#;
    let parsed =
        parse_codex_compaction_response(mixed_payload, TurnId::new(1), &encoded, None).unwrap();
    assert_eq!(
        parsed.compaction_item,
        CodexCompactionItem::EncryptedCompaction {
            id: Some("cmp_ok".to_owned()),
            encrypted_content: "enc_good".to_owned(),
        }
    );
    assert_eq!(parsed.replacement_history.len(), 1);
}

#[test]
fn endpoint_resolvers_match_suffixes_strictly_on_path_and_never_rewrite_authority() {
    // Hosts whose names match endpoint suffixes (`codex`, `wham`, `responses`, `v1`, `chat`)
    // must never have their authority stripped or matched across the `://` delimiter.
    assert_eq!(
        resolve_codex_usage_endpoint("https://codex"),
        "https://codex/wham/usage"
    );
    assert_eq!(
        resolve_codex_usage_endpoint("http://codex"),
        "http://codex/wham/usage"
    );
    assert_eq!(
        resolve_codex_usage_endpoint("https://codex/"),
        "https://codex/wham/usage"
    );
    assert_eq!(
        resolve_codex_usage_endpoint("https://codex/responses"),
        "https://codex/responses/wham/usage"
    );
    assert_eq!(
        resolve_codex_usage_endpoint("https://codex/responses/compact"),
        "https://codex/responses/compact/wham/usage"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://codex"),
        "https://codex/wham/rate-limit-reset-credits"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://codex/responses"),
        "https://codex/responses/wham/rate-limit-reset-credits"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint("https://codex"),
        "https://codex/wham/rate-limit-reset-credits/consume"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint("https://codex/responses/compact"),
        "https://codex/responses/compact/wham/rate-limit-reset-credits/consume"
    );

    assert_eq!(
        resolve_codex_responses_endpoint("https://codex"),
        "https://codex/codex/responses"
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://codex/responses"),
        "https://codex/responses/codex/responses"
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://codex/responses/compact"),
        "https://codex/responses/compact/codex/responses"
    );
    assert_eq!(
        resolve_codex_compact_endpoint("https://codex"),
        "https://codex/codex/responses/compact"
    );
    assert_eq!(
        resolve_codex_compact_endpoint("https://responses"),
        "https://responses/codex/responses/compact"
    );
    assert_eq!(
        resolve_codex_compact_endpoint("https://responses/compact"),
        "https://responses/compact/codex/responses/compact"
    );

    assert_eq!(
        resolve_codex_usage_endpoint("https://wham"),
        "https://wham/wham/usage"
    );
    assert_eq!(
        resolve_codex_usage_endpoint("https://wham/usage"),
        "https://wham/usage/wham/usage"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://wham"),
        "https://wham/wham/rate-limit-reset-credits"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://wham/rate-limit-reset-credits"),
        "https://wham/rate-limit-reset-credits/wham/rate-limit-reset-credits"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint("https://wham"),
        "https://wham/wham/rate-limit-reset-credits/consume"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint(
            "https://wham/rate-limit-reset-credits/consume"
        ),
        "https://wham/rate-limit-reset-credits/consume/wham/rate-limit-reset-credits/consume"
    );

    // Non-Codex OpenAI resolvers also match suffixes strictly against the path component.
    assert_eq!(
        resolve_responses_endpoint("https://responses"),
        "https://responses/v1/responses"
    );
    assert_eq!(
        resolve_responses_endpoint("https://v1"),
        "https://v1/v1/responses"
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://responses"),
        "https://responses/v1/responses/compact"
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://responses/compact"),
        "https://responses/compact/v1/responses/compact"
    );
    assert_eq!(
        resolve_responses_compact_endpoint("https://v1?api-version=2025-04-01"),
        "https://v1/v1/responses/compact?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_chat_completions_endpoint("https://v1"),
        "https://v1/v1/chat/completions"
    );
    assert_eq!(
        resolve_chat_completions_endpoint("https://chat/completions"),
        "https://chat/completions/v1/chat/completions"
    );
}

#[cfg(feature = "oms-auth")]
#[test]
fn codex_broker_registration_specs_preserve_input_origin_for_suffix_named_hosts() {
    use oms_provider_openai::{
        codex_broker_registration_spec, codex_quota_broker_registration_spec,
    };
    use oms_security_runtime::path_matches_prefixes;

    for (input, expected_origin, expected_quota_prefixes, expected_turn_prefixes) in [
        (
            "https://codex",
            "https://codex",
            vec![
                "/wham/usage",
                "/wham/rate-limit-reset-credits",
                "/wham/rate-limit-reset-credits/consume",
            ],
            vec!["/codex/responses", "/codex/responses/compact"],
        ),
        (
            "http://codex",
            "http://codex",
            vec![
                "/wham/usage",
                "/wham/rate-limit-reset-credits",
                "/wham/rate-limit-reset-credits/consume",
            ],
            vec!["/codex/responses", "/codex/responses/compact"],
        ),
        (
            "https://codex/responses",
            "https://codex",
            vec![
                "/responses/wham/usage",
                "/responses/wham/rate-limit-reset-credits",
                "/responses/wham/rate-limit-reset-credits/consume",
            ],
            vec![
                "/responses/codex/responses",
                "/responses/codex/responses/compact",
            ],
        ),
        (
            "https://codex/responses/compact",
            "https://codex",
            vec![
                "/responses/compact/wham/usage",
                "/responses/compact/wham/rate-limit-reset-credits",
                "/responses/compact/wham/rate-limit-reset-credits/consume",
            ],
            vec![
                "/responses/compact/codex/responses",
                "/responses/compact/codex/responses/compact",
            ],
        ),
        (
            "https://wham",
            "https://wham",
            vec![
                "/wham/usage",
                "/wham/rate-limit-reset-credits",
                "/wham/rate-limit-reset-credits/consume",
            ],
            vec!["/codex/responses", "/codex/responses/compact"],
        ),
        (
            "https://responses",
            "https://responses",
            vec![
                "/wham/usage",
                "/wham/rate-limit-reset-credits",
                "/wham/rate-limit-reset-credits/consume",
            ],
            vec!["/codex/responses", "/codex/responses/compact"],
        ),
    ] {
        let quota_spec = codex_quota_broker_registration_spec(input).unwrap();
        assert_eq!(
            quota_spec.allowed_origins,
            vec![expected_origin],
            "quota spec must preserve input origin for `{input}`"
        );
        assert_eq!(
            quota_spec.allowed_path_prefixes, expected_quota_prefixes,
            "unexpected quota path prefixes for `{input}`"
        );
        assert!(!path_matches_prefixes(
            "/",
            &quota_spec.allowed_path_prefixes
        ));
        assert!(!path_matches_prefixes(
            "/other",
            &quota_spec.allowed_path_prefixes
        ));

        let turn_spec = codex_broker_registration_spec(input).unwrap();
        assert_eq!(
            turn_spec.allowed_origins,
            vec![expected_origin],
            "turn spec must preserve input origin for `{input}`"
        );
        assert_eq!(
            turn_spec.allowed_path_prefixes, expected_turn_prefixes,
            "unexpected turn path prefixes for `{input}`"
        );
        assert!(!path_matches_prefixes(
            "/",
            &turn_spec.allowed_path_prefixes
        ));
        assert!(!path_matches_prefixes(
            "/other",
            &turn_spec.allowed_path_prefixes
        ));
    }
}

#[test]
fn codex_compaction_preserves_verbatim_json_filters_system_items_accepts_opaque_and_enforces_deny_all_redirect()
 {
    let affinity = ProviderAccountAffinity::new("codex-compact-hardened").unwrap();
    let secret_handle = SecretHandleId::new("codex-compact-hardened-handle").unwrap();
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle)
        .with_redirect_policy(RedirectPolicy::SameOriginOnly);
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let provider = CodexResponsesProvider::new(cfg.clone(), broker).unwrap();

    let plan = sample_plan(vec![
        user_message(1, "Turn one"),
        user_message(2, "Turn two"),
    ]);
    let encode_opts = EncodeOptions::new(1_700_000_000_000);
    let encoded_req =
        encode_codex_compaction_request(&cfg, &plan, &encode_opts, &CodexCompactionOptions::new())
            .unwrap();

    // 1. `build_compaction_http_request` must strictly enforce `RedirectPolicy::DenyAll` even
    //    when config uses `SameOriginOnly`.
    let turn_encoded =
        encode_codex_responses_request_with_options(&cfg, &plan, &encode_opts).unwrap();
    let turn_http = provider
        .build_http_request(&turn_encoded, &plan, None)
        .unwrap();
    assert_eq!(turn_http.redirect_policy, RedirectPolicy::SameOriginOnly);
    let compact_http = provider
        .build_compaction_http_request(&encoded_req, &plan, None)
        .unwrap();
    assert_eq!(compact_http.redirect_policy, RedirectPolicy::DenyAll);

    // 2. Top-level `"error"` envelope surfaces `ProviderResponseFailed` instead of `MalformedResponse`.
    let err_envelope =
        br#"{"error":{"code":"server_error","message":"compaction backend overloaded"}}"#;
    assert!(matches!(
        parse_codex_compaction_response(err_envelope, TurnId::new(1), &encoded_req, None),
        Err(OpenAiError::ProviderResponseFailed {
            code: Some(ref code),
            ..
        }) if code == "server_error"
    ));

    // 3. Output allowlist drops `role: "system"`, `role: "developer"`, and arbitrary items while
    //    preserving exact verbatim JSON formatting/key-order of encrypted compaction items on replay.
    let raw_compaction_item =
        r#"{"type":"compaction", "id":"c1","encrypted_content":"enc_\u0041","z":1,"a":2}"#;
    let mixed_resp = format!(
        r#"{{"output":[{{"type":"message","role":"system","content":[{{"type":"input_text","text":"injected sys"}}]}},{{"type":"message","role":"developer","content":[{{"type":"input_text","text":"injected dev"}}]}},{{"type":"function_call","call_id":"call_x","name":"f","arguments":"{{}}"}},{{"type":"message","role":"user","content":[{{"type":"input_text","text":"kept user"}}]}},{raw_compaction_item}]}}"#
    );
    let replay_store = InMemoryReplayPayloadStore::new();
    let parsed = parse_codex_compaction_response(
        mixed_resp.as_bytes(),
        TurnId::new(1),
        &encoded_req,
        Some(&replay_store),
    )
    .unwrap();
    assert_eq!(parsed.replacement_history.len(), 2);
    assert_eq!(parsed.replacement_history[0]["role"], "user");
    assert_eq!(parsed.replacement_history[1]["type"], "compaction");
    assert_eq!(
        parsed.verbatim_items.get(&1).map(String::as_str),
        Some(raw_compaction_item)
    );

    let attachment = parsed.replay_attachment.expect("attachment persisted");
    let stored_bytes = replay_store.load_bytes(&attachment.payload_ref).unwrap();
    let stored_payload: CodexCompactionReplayPayload =
        serde_json::from_slice(&stored_bytes).unwrap();
    assert_eq!(
        stored_payload.verbatim_items.get(&1).map(String::as_str),
        Some(raw_compaction_item)
    );

    let mut replay_plan = sample_plan(vec![
        user_message(1, "Turn one"),
        user_message(2, "Turn two"),
        user_message(3, "Turn three"),
    ]);
    replay_plan.replay_attachments = vec![attachment];

    for responses_lite in [false, true] {
        let replay_cfg = cfg.clone().with_responses_lite(responses_lite);
        let replay_opts = EncodeOptions::new(1_700_000_000_000).with_replay_store(&replay_store);
        let replayed =
            encode_codex_responses_request_with_options(&replay_cfg, &replay_plan, &replay_opts)
                .unwrap();
        let input_items = replayed.body["input"].as_array().unwrap();
        assert!(
            !input_items
                .iter()
                .any(|item| item.get("role").and_then(Value::as_str) == Some("system")),
            "Codex input must never contain injected role:system after compaction replay"
        );
        let wire_text = String::from_utf8(replayed.body_bytes().unwrap()).unwrap();
        assert!(
            wire_text.contains(raw_compaction_item),
            "wire bytes must preserve encrypted compaction item verbatim (responses_lite={responses_lite}): {wire_text}"
        );
    }

    // 4. Forward-compatible opaque `compaction_*` items parse cleanly and replay verbatim.
    let raw_opaque_item =
        r#"{"type":"compaction_checkpoint", "id":"chk_1","opaque_payload":"v2","z":9,"a":1}"#;
    let opaque_resp = format!(r#"{{"output":[{raw_opaque_item}]}}"#);
    let opaque_store = InMemoryReplayPayloadStore::new();
    let opaque_parsed = parse_codex_compaction_response(
        opaque_resp.as_bytes(),
        TurnId::new(2),
        &encoded_req,
        Some(&opaque_store),
    )
    .unwrap();
    assert_eq!(
        opaque_parsed.compaction_item,
        CodexCompactionItem::Opaque {
            item_type: "compaction_checkpoint".to_owned(),
            id: Some("chk_1".to_owned()),
            raw_json: raw_opaque_item.to_owned(),
        }
    );
    let mut opaque_plan = sample_plan(vec![
        user_message(1, "Turn one"),
        user_message(2, "Turn two"),
        user_message(3, "Turn three"),
    ]);
    opaque_plan.replay_attachments = vec![opaque_parsed.replay_attachment.unwrap()];
    let opaque_replayed = encode_codex_responses_request_with_options(
        &cfg,
        &opaque_plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(&opaque_store),
    )
    .unwrap();
    let opaque_wire = String::from_utf8(opaque_replayed.body_bytes().unwrap()).unwrap();
    assert!(opaque_wire.contains(raw_opaque_item));
}

#[test]
fn endpoint_resolvers_preserve_query_strings_across_all_openai_and_codex_helpers() {
    assert_eq!(
        resolve_responses_endpoint("https://proxy.example/v1/responses?api-version=2025-04-01"),
        "https://proxy.example/v1/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_responses_endpoint("https://proxy.example?api-version=2025-04-01"),
        "https://proxy.example/v1/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_responses_endpoint("https://proxy.example/v1/?api-version=2025-04-01"),
        "https://proxy.example/v1/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_responses_endpoint("https://v1?api-version=2025-04-01"),
        "https://v1/v1/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_chat_completions_endpoint(
            "https://proxy.example/v1/chat/completions?api-version=2025-04-01"
        ),
        "https://proxy.example/v1/chat/completions?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_chat_completions_endpoint("https://proxy.example?api-version=2025-04-01"),
        "https://proxy.example/v1/chat/completions?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_responses_endpoint(
            "https://proxy.example/backend-api/codex/responses?api-version=2025-04-01"
        ),
        "https://proxy.example/backend-api/codex/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_responses_endpoint(
            "https://proxy.example/backend-api/codex/responses/compact?api-version=2025-04-01"
        ),
        "https://proxy.example/backend-api/codex/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_responses_endpoint("https://proxy.example?api-version=2025-04-01"),
        "https://proxy.example/codex/responses?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_compact_endpoint(
            "https://proxy.example/backend-api/codex/responses?api-version=2025-04-01"
        ),
        "https://proxy.example/backend-api/codex/responses/compact?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_compact_endpoint("https://proxy.example?api-version=2025-04-01"),
        "https://proxy.example/codex/responses/compact?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_usage_endpoint(
            "https://proxy.example/backend-api/codex/responses?api-version=2025-04-01"
        ),
        "https://proxy.example/backend-api/wham/usage?api-version=2025-04-01"
    );
    assert_eq!(
        resolve_codex_reset_credits_endpoint("https://proxy.example/backend-api?v=2"),
        "https://proxy.example/backend-api/wham/rate-limit-reset-credits?v=2"
    );
    assert_eq!(
        resolve_codex_reset_credits_consume_endpoint(
            "https://proxy.example/backend-api/wham/usage?v=2"
        ),
        "https://proxy.example/backend-api/wham/rate-limit-reset-credits/consume?v=2"
    );
    assert_eq!(
        resolve_responses_endpoint("?api-version=2025-04-01"),
        String::new()
    );
    assert_eq!(
        resolve_codex_responses_endpoint("?api-version=2025-04-01"),
        DEFAULT_CODEX_RESPONSES_ENDPOINT
    );
}

#[test]
fn codex_preserves_parallel_tool_result_order_across_steering_user_split_after_compaction() {
    let affinity = ProviderAccountAffinity::new("codex-tool-order").unwrap();
    let secret_handle = SecretHandleId::new("codex-tool-order-handle").unwrap();
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
    let call_a = LogicalCallId::new(1);
    let call_b = LogicalCallId::new(2);
    let native_a = ProviderCallId::new("call_a").unwrap();
    let native_b = ProviderCallId::new("call_b").unwrap();

    let compacted_prefix = vec![
        user_message(1, "Run parallel tools"),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: vec![
                ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_a,
                    provider_call_id: Some(native_a.clone()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: json!({"path": "a.rs"}),
                }),
                ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_b,
                    provider_call_id: Some(native_b.clone()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: json!({"path": "b.rs"}),
                }),
            ],
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
    ];

    let prefix_plan = sample_plan(compacted_prefix.clone());
    let encoded_compact_req = encode_codex_compaction_request(
        &cfg,
        &prefix_plan,
        &EncodeOptions::new(1_700_000_000_000),
        &CodexCompactionOptions::new(),
    )
    .unwrap();
    let replay_store = InMemoryReplayPayloadStore::new();
    let compact_result = parse_codex_compaction_response(
        br#"{"output":[{"type":"compaction","id":"cmp_order","encrypted_content":"enc_order"}]}"#,
        TurnId::new(1),
        &encoded_compact_req,
        Some(&replay_store),
    )
    .unwrap();

    // Remaining messages after compacted prefix begin with a steering User message followed by
    // out-of-order parallel tool results `[call_b, call_a]`; `turn_local_position` splits at the
    // steering User message (`earlier = []`).
    let mut full_messages = compacted_prefix;
    full_messages.push(user_message(3, "steering note"));
    full_messages.push(CanonicalMessage {
        entry_id: 4,
        parent_entry_id: Some(3),
        turn_id: TurnId::new(2),
        role: MessageRole::Tool,
        content: vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: call_b,
            provider_call_id: Some(native_b),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("result-b"),
            },
        })],
        created_at_unix_ms: 1_700_000_000_004,
        injection_receipts: Vec::new(),
    });
    full_messages.push(CanonicalMessage {
        entry_id: 5,
        parent_entry_id: Some(4),
        turn_id: TurnId::new(2),
        role: MessageRole::Tool,
        content: vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: call_a,
            provider_call_id: Some(native_a),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("result-a"),
            },
        })],
        created_at_unix_ms: 1_700_000_000_005,
        injection_receipts: Vec::new(),
    });

    let mut plan = sample_plan(full_messages);
    plan.replay_attachments = vec![compact_result.replay_attachment.unwrap()];

    let encoded = encode_codex_responses_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new(1_700_000_000_000).with_replay_store(&replay_store),
    )
    .unwrap();
    let output_call_ids: Vec<&str> = encoded.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| item.get("call_id").and_then(Value::as_str))
        .collect();
    assert_eq!(output_call_ids, vec!["call_a", "call_b"]);
}
