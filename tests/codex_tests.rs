//! Comprehensive tests for `[P0-05]` `OpenAI` Codex (`ChatGPT` `OAuth`) Responses backend:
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
    ContentBlock, ContentDigest, CredentialScope, MessageRole, ModelRequestOptions,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, ReplayMode, RunId, SamplingParams, SecretHandleId,
    ServiceTier, SessionId, TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, ChatGptAccountId,
    CodexAttestationProvider, CodexCompactionItem, CodexCompactionOptions,
    CodexCompactionReplayPayload, CodexReasoningSummary, CodexResponsesConfig,
    CodexResponsesProvider, CodexTextVerbosity, DEFAULT_CODEX_COMPACT_ENDPOINT,
    DEFAULT_CODEX_RESPONSES_ENDPOINT, EncodeOptions, FixedClock, ImageDetail,
    InMemoryImagePayloadResolver, InMemoryReplayPayloadStore, ModelProvider, OpenAiApiKind,
    OpenAiError, PROVIDER_MODULE_ID, ReplayPayloadStore, RetryPolicy,
    StaticCodexAttestationProvider, codex_headers, codex_routing_hint,
    encode_codex_compaction_request, encode_codex_responses_request_with_options,
    is_official_codex_endpoint, normalize_codex_reasoning_effort, parse_codex_compaction_response,
    resolve_codex_compact_endpoint, resolve_codex_responses_endpoint, sanitize_codex_call_id,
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
    let mut wrong_scope_handle = handle;
    wrong_scope_handle.provider_instance = "oms/provider-other".to_owned();
    assert!(matches!(
        CodexResponsesConfig::from_brokered_handle("gpt-5.4", &wrong_scope_handle, Some(&meta)),
        Err(OpenAiError::InvalidConfig(_))
    ));

    drop(store);
    drop(temp_root);
}
