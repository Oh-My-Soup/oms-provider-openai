//! Integration tests for the `OpenAI` Codex (`ChatGPT` `OAuth`) Responses backend:
//! endpoint resolution, identity/security validation (`R19`), request transformation, attestation
//! headers, remote compaction (`/responses/compact`), and loopback HTTP streaming behind a
//! scoped credential broker boundary.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    str::FromStr,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, CredentialScope, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LogicalCallId, MessageRole, ModelRequestOptions, ModuleId,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, ReplayAttachment, ReplayMode, RunId,
    SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, ChatGptAccountId,
    CodexAttestationProvider, CodexAttestationValue, CodexCompactionItem, CodexCompactionOptions,
    CodexCompactionReplayPayload, CodexHeaderValue, CodexModel, CodexReasoningSummary,
    CodexResponsesConfig, CodexResponsesProvider, CodexTextVerbosity,
    DEFAULT_CODEX_COMPACT_ENDPOINT, DEFAULT_CODEX_RESPONSES_ENDPOINT, EncodeOptions, FixedClock,
    ImageDetail, InMemoryImagePayloadResolver, InMemoryReplayPayloadStore, MAX_CODEX_HEADER_BYTES,
    MAX_OPENAI_PROMPT_CACHE_KEY_LEN, ModelProvider, OpenAiApiKind, OpenAiError, PROVIDER_MODULE_ID,
    ReplayPayloadStore, RetryPolicy, SignedReasoningPayload, StaticCodexAttestationProvider,
    codex_headers, codex_routing_hint, encode_codex_compaction_request,
    encode_codex_responses_request_with_options, is_official_codex_endpoint,
    normalize_codex_reasoning_effort, normalize_openai_prompt_cache_key,
    parse_codex_compaction_response, resolve_chat_completions_endpoint,
    resolve_codex_compact_endpoint, resolve_codex_reset_credits_consume_endpoint,
    resolve_codex_reset_credits_endpoint, resolve_codex_responses_endpoint,
    resolve_codex_usage_endpoint, resolve_responses_compact_endpoint, resolve_responses_endpoint,
    sanitize_codex_call_id,
};
use oms_provider_support::store_verified_payload;
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};

// ============================================================================
// Self-Contained Scoped Loopback Broker Fixture (Zero `oms-engine` Dev-Dep)
// ============================================================================

#[derive(Clone)]
struct RegisteredTestSecret {
    value: String,
    allowed_origins: Vec<String>,
    allowed_paths: Vec<String>,
    scope: Option<CredentialScope>,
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
    ) {
        self.secrets.lock().unwrap().insert(
            handle,
            RegisteredTestSecret {
                value: value.into(),
                allowed_origins,
                allowed_paths,
                scope: Some(scope),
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

        let body_bytes = raw_response
            .get(header_end.saturating_add(4)..)
            .unwrap_or_default();
        let is_chunked = resp_headers
            .get("transfer-encoding")
            .is_some_and(|val| val.to_ascii_lowercase().contains("chunked"));
        let decoded_chunks = if is_chunked {
            decode_chunked_body(body_bytes)
        } else if body_bytes.is_empty() {
            Vec::new()
        } else {
            vec![body_bytes.to_vec()]
        };

        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            for chunk in decoded_chunks {
                if tx.send(Ok(chunk)).await.is_err() {
                    break;
                }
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

fn decode_chunked_body(mut rest: &[u8]) -> Vec<Vec<u8>> {
    let mut chunks = Vec::new();
    while let Some(pos) = rest.windows(2).position(|window| window == b"\r\n") {
        let size_str = String::from_utf8_lossy(rest.get(..pos).unwrap_or_default());
        let Ok(size) = usize::from_str_radix(size_str.trim(), 16) else {
            break;
        };
        rest = rest.get(pos.saturating_add(2)..).unwrap_or_default();
        if size == 0 {
            break;
        }
        let data = rest.get(..size).unwrap_or_default().to_vec();
        chunks.push(data);
        rest = rest.get(size.saturating_add(2)..).unwrap_or_default();
    }
    chunks
}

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

async fn read_http_request(socket: &mut TcpStream) -> CapturedHttpRequest {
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
    assert!(CodexHeaderValue::new("bad\r\nheader").is_err());
    assert!(CodexHeaderValue::new(" padded").is_err());
    let invalid_effort = CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("codex-acct-validation").unwrap(),
        SecretHandleId::new("codex-validation-handle").unwrap(),
    )
    .with_reasoning_effort("extreme");
    assert!(matches!(
        invalid_effort.validate(),
        Err(OpenAiError::InvalidConfig(message)) if message.contains("reasoning_effort")
    ));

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
    .with_residency("no_constraint")
    .unwrap();
    assert_eq!(cfg.residency, None);
    assert!(cfg.validate().is_ok());

    let padded = CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("codex-acct-padded").unwrap(),
        SecretHandleId::new("codex-padded-handle").unwrap(),
    )
    .with_residency(" eu ")
    .unwrap()
    .with_originator(" oms-next ")
    .unwrap()
    .with_client_version(" 1.2.3 ")
    .unwrap();
    assert_eq!(
        padded.residency.as_ref().map(CodexHeaderValue::as_str),
        Some("eu")
    );
    assert_eq!(padded.originator.as_str(), "oms-next");
    assert_eq!(padded.client_version.as_str(), "1.2.3");
    assert!(padded.clone().with_residency("eu\n").is_err());
    assert!(padded.clone().with_originator("oms\nnext").is_err());
    assert!(padded.with_client_version("1.2.3\r").is_err());

    let bad_redirect = cfg.with_redirect_policy(RedirectPolicy::AllowListedOrigins {
        origins: vec!["https://evil.example".to_owned()],
    });
    assert!(bad_redirect.validate().is_err());
}

// ============================================================================
// Codex Request Transformer & Call-ID Sanitization
// ============================================================================

#[test]
fn codex_request_transformer_enforces_stateless_contract_and_multimodal_shape() {
    assert_eq!(normalize_codex_reasoning_effort("none"), Some("none"));
    assert_eq!(normalize_codex_reasoning_effort("high"), Some("high"));
    assert_eq!(normalize_codex_reasoning_effort("max"), Some("xhigh"));
    assert_eq!(normalize_codex_reasoning_effort("off"), None);

    assert_eq!(sanitize_codex_call_id("call_valid_01"), "call_valid_01");
    let oversized = "x".repeat(90);
    let sanitized_long = sanitize_codex_call_id(&oversized);
    assert!(sanitized_long.len() <= 64);
    assert!(
        sanitized_long
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    );

    let png_bytes = b"\x89PNG\r\n\x1a\ncodex-image";
    let img_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(png_bytes));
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

    let req_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent);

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

    assert!(body.get("previous_response_id").is_none());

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
// End-to-End Local Mock HTTP Server + Scoped Loopback Broker
// ============================================================================

struct FailingAttestationProvider;

#[async_trait]
impl CodexAttestationProvider for FailingAttestationProvider {
    async fn attestation_header(
        &self,
        _account_id: &ChatGptAccountId,
    ) -> Result<Option<CodexAttestationValue>, OpenAiError> {
        CodexAttestationValue::new("bad\r\nX-Injected: 1").map(Some)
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
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        raw_oauth_token,
        vec![server.base_url.clone()],
        vec!["/codex/responses".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );

    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_chatgpt_account_id(ChatGptAccountId::new("acct_live_987").unwrap())
            .with_residency("eu")
            .unwrap()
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
        .stream_turn_with_options(plan.with_options(options), tx)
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
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "oauth-compact-token",
        vec![server.base_url.clone()],
        vec![
            "/codex/responses".to_owned(),
            "/codex/responses/compact".to_owned(),
        ],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );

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
        .with_operation_id("op-compact-1")
        .unwrap();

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
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "oauth-token-no-acct",
        vec![server.base_url.clone()],
        vec!["/codex/responses".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );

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
// Endpoint Validation, Stateless Guarantee & Rejected-Reasoning Fallback Tests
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
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "oauth-stateless-token",
        vec![server.base_url.clone()],
        vec!["/codex/responses".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );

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
    let broker = Arc::new(LoopbackCredentialBroker::new());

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

    // Valid config, malicious `plan.model` override must fail closed in both turn and compaction
    // transforms.
    let valid_cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle);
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

    // Encoded requests expose only validated model values, so invalid routing delimiters cannot
    // be introduced after encoding.
    assert!(CodexModel::new("gpt-5.4;tier=ultrafast").is_err());
    assert!(CodexModel::new("gpt-5.4\r\n").is_err());
    assert!(CodexModel::new("gpt-5.4\n").is_err());
}

#[test]
fn codex_compaction_validates_operation_id_and_preserves_default_request_id_when_unset() {
    let affinity = ProviderAccountAffinity::new("codex-op-id").unwrap();
    let secret_handle = SecretHandleId::new("codex-op-id-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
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
        assert!(
            matches!(
                CodexCompactionOptions::new().with_operation_id(bad_op_id),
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
    // payload as a validated header value.
    let set_encoded = encode_codex_compaction_request(
        &cfg,
        &plan,
        &encode_opts,
        &CodexCompactionOptions::new()
            .with_operation_id("  op-compact-42  ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        set_encoded
            .operation_id
            .as_ref()
            .map(CodexHeaderValue::as_str),
        Some("op-compact-42")
    );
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

#[test]
fn codex_compaction_preserves_verbatim_json_filters_system_items_accepts_opaque_and_enforces_deny_all_redirect()
 {
    let affinity = ProviderAccountAffinity::new("codex-compact-hardened").unwrap();
    let secret_handle = SecretHandleId::new("codex-compact-hardened-handle").unwrap();
    let cfg = CodexResponsesConfig::new("gpt-5.4", affinity, secret_handle)
        .with_redirect_policy(RedirectPolicy::SameOriginOnly);
    let broker = Arc::new(LoopbackCredentialBroker::new());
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

#[tokio::test]
async fn codex_retries_once_without_encrypted_reasoning_on_invalid_encrypted_content() {
    let raw_reasoning_item = r#"{"type":"reasoning","id":"rs_bad_1","summary":[{"type":"summary_text","text":"Old step"}],"encrypted_content":"gAAAAABstale"}"#;
    let turn_1_sse = format!(
        concat!(
            "event: response.created\n",
            "data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_r1\",\"status\":\"in_progress\",\"store\":false}}}}\n\n",
            "event: response.output_item.done\n",
            "data: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{raw_reasoning_item}}}\n\n",
            "event: response.output_text.delta\n",
            "data: {{\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"First answer\"}}\n\n",
            "event: response.completed\n",
            "data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_r1\",\"status\":\"completed\",\"store\":false}}}}\n\n"
        ),
        raw_reasoning_item = raw_reasoning_item,
    );
    let turn_2_recovered_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_r2_ok\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Recovered without reasoning\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_r2_ok\",\"status\":\"completed\",\"store\":false}}\n\n"
    );

    let server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![turn_1_sse.into_bytes()],
        },
        MockHttpReply {
            status_line: "400 Bad Request",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![
                br#"{"error":{"code":"invalid_encrypted_content","message":"The encrypted content could not be verified."}}"#
                    .to_vec(),
            ],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![turn_2_recovered_sse.as_bytes().to_vec()],
        },
    ])
    .await;

    let affinity = ProviderAccountAffinity::new("codex-fallback").unwrap();
    let secret_handle = SecretHandleId::new("codex-fallback-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "oauth-fallback-token",
        vec![server.base_url.clone()],
        vec!["/codex/responses".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );

    let cfg =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_reasoning_effort("medium");
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider = CodexResponsesProvider::new(cfg, broker)
        .unwrap()
        .with_replay_store(replay_store);

    let (tx_1, _rx_1) = mpsc::channel(16);
    let result_1 = provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Step one")]), tx_1)
        .await
        .unwrap();

    let mut plan_2 = sample_plan(vec![
        user_message(1, "Step one"),
        CanonicalMessage {
            entry_id: 2,
            parent_entry_id: Some(1),
            turn_id: TurnId::new(1),
            role: MessageRole::Assistant,
            content: result_1.assistant_content,
            created_at_unix_ms: 1_700_000_000_002,
            injection_receipts: Vec::new(),
        },
        user_message(3, "Step two"),
    ]);
    plan_2.turn_id = TurnId::new(2);
    plan_2.replay_attachments = result_1.replay_attachments;

    let (tx_2, _rx_2) = mpsc::channel(16);
    let result_2 = provider.stream_turn_typed(plan_2, tx_2).await.unwrap();
    let captured = server.captured();
    server.finish().await;

    assert_eq!(result_2.response_id.as_deref(), Some("resp_r2_ok"));
    assert_eq!(captured.len(), 3);
    let failed_body: Value = serde_json::from_slice(&captured[1].body).unwrap();
    let recovered_body: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert!(
        failed_body["input"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["type"] == "reasoning"),
        "first attempt of turn 2 must include stored encrypted reasoning"
    );
    assert!(
        !recovered_body["input"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["type"] == "reasoning"),
        "fallback retry must omit encrypted reasoning items"
    );
    assert!(
        recovered_body.get("include").is_none(),
        "fallback retry must omit reasoning.encrypted_content from include"
    );
}

#[tokio::test]
async fn codex_compaction_persists_rejected_include_only_after_fallback_succeeds() {
    const OK_SSE: &str = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_after_compact\",\"status\":\"in_progress\",\"store\":false}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"ok\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_after_compact\",\"status\":\"completed\",\"store\":false}}\n\n"
    );
    let rejected_include = br#"{"error":{"code":"invalid_encrypted_content","message":"include reasoning.encrypted_content is unsupported"}}"#;
    let asks_for_encrypted_reasoning = |request: &CapturedHttpRequest| {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        body["include"].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry == "reasoning.encrypted_content")
        })
    };

    let failed_server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "400 Bad Request",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![rejected_include.to_vec()],
        },
        MockHttpReply {
            status_line: "500 Internal Server Error",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![
                br#"{"error":{"code":"server_error","message":"fallback failed"}}"#.to_vec(),
            ],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![OK_SSE.as_bytes().to_vec()],
        },
    ])
    .await;
    let failed_affinity = ProviderAccountAffinity::new("codex-compact-failed").unwrap();
    let failed_handle = SecretHandleId::new("codex-compact-failed-handle").unwrap();
    let failed_broker = Arc::new(LoopbackCredentialBroker::new());
    failed_broker.register_secret(
        failed_handle.clone(),
        "oauth-compact-failed",
        vec![failed_server.base_url.clone()],
        vec![
            "/codex/responses".to_owned(),
            "/codex/responses/compact".to_owned(),
        ],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: failed_affinity.clone(),
        },
    );
    let failed_config = CodexResponsesConfig::with_endpoint(
        &failed_server.base_url,
        "gpt-5.4",
        failed_affinity,
        failed_handle,
    )
    .with_responses_lite(true)
    .with_retry_policy(RetryPolicy::no_retry());
    let failed_provider = CodexResponsesProvider::new(failed_config, failed_broker).unwrap();
    let compact_plan = sample_plan(vec![user_message(1, "Compact this")]);
    failed_provider
        .compact_remote(&compact_plan, &CodexCompactionOptions::new())
        .await
        .expect_err("failed compaction fallback must surface");
    let (tx, _rx) = mpsc::channel(16);
    failed_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Try again")]), tx)
        .await
        .unwrap();
    let failed_captured = failed_server.captured();
    failed_server.finish().await;
    assert_eq!(failed_captured.len(), 3);
    assert!(asks_for_encrypted_reasoning(&failed_captured[0]));
    assert!(!asks_for_encrypted_reasoning(&failed_captured[1]));
    assert!(
        asks_for_encrypted_reasoning(&failed_captured[2]),
        "a failed fallback must not persist no_encrypted_reasoning"
    );

    let successful_compaction =
        br#"{"output":[{"type":"compaction","id":"cmp_fallback","encrypted_content":"enc_fallback"}]}"#;
    let successful_server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "400 Bad Request",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![rejected_include.to_vec()],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![successful_compaction.to_vec()],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "text/event-stream")],
            chunks: vec![OK_SSE.as_bytes().to_vec()],
        },
    ])
    .await;
    let successful_affinity = ProviderAccountAffinity::new("codex-compact-success").unwrap();
    let successful_handle = SecretHandleId::new("codex-compact-success-handle").unwrap();
    let successful_broker = Arc::new(LoopbackCredentialBroker::new());
    successful_broker.register_secret(
        successful_handle.clone(),
        "oauth-compact-success",
        vec![successful_server.base_url.clone()],
        vec![
            "/codex/responses".to_owned(),
            "/codex/responses/compact".to_owned(),
        ],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: successful_affinity.clone(),
        },
    );
    let successful_config = CodexResponsesConfig::with_endpoint(
        &successful_server.base_url,
        "gpt-5.4",
        successful_affinity,
        successful_handle,
    )
    .with_responses_lite(true)
    .with_retry_policy(RetryPolicy::no_retry());
    let successful_provider =
        CodexResponsesProvider::new(successful_config, successful_broker).unwrap();
    successful_provider
        .compact_remote(&compact_plan, &CodexCompactionOptions::new())
        .await
        .unwrap();
    let (tx, _rx) = mpsc::channel(16);
    successful_provider
        .stream_turn_typed(sample_plan(vec![user_message(1, "Continue")]), tx)
        .await
        .unwrap();
    let successful_captured = successful_server.captured();
    successful_server.finish().await;
    assert_eq!(successful_captured.len(), 3);
    assert!(asks_for_encrypted_reasoning(&successful_captured[0]));
    assert!(!asks_for_encrypted_reasoning(&successful_captured[1]));
    assert!(
        !asks_for_encrypted_reasoning(&successful_captured[2]),
        "a successful fallback must persist no_encrypted_reasoning"
    );
}

#[tokio::test]
async fn codex_compaction_rejection_retries_without_native_compaction_checkpoint() {
    let server = LocalCodexMockServer::start(vec![
        MockHttpReply {
            status_line: "400 Bad Request",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![
                br#"{"error":{"code":"invalid_encrypted_content","message":"old compaction checkpoint rejected"}}"#
                    .to_vec(),
            ],
        },
        MockHttpReply {
            status_line: "200 OK",
            headers: vec![("Content-Type", "application/json")],
            chunks: vec![
                br#"{"output":[{"type":"compaction","id":"cmp_recovered","encrypted_content":"enc_recovered"}]}"#
                    .to_vec(),
            ],
        },
    ])
    .await;
    let affinity = ProviderAccountAffinity::new("codex-native-compact-fallback").unwrap();
    let secret_handle = SecretHandleId::new("codex-native-compact-fallback-handle").unwrap();
    let broker = Arc::new(LoopbackCredentialBroker::new());
    broker.register_secret(
        secret_handle.clone(),
        "oauth-native-compact-fallback",
        vec![server.base_url.clone()],
        vec!["/codex/responses/compact".to_owned()],
        CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: affinity.clone(),
        },
    );
    let config =
        CodexResponsesConfig::with_endpoint(&server.base_url, "gpt-5.4", affinity, secret_handle)
            .with_retry_policy(RetryPolicy::no_retry());
    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let covered_plan = sample_plan(vec![
        user_message(1, "Original turn one"),
        user_message(2, "Original turn two"),
    ]);
    let seed_encoded = encode_codex_compaction_request(
        &config,
        &covered_plan,
        &EncodeOptions::new(1_700_000_000_000),
        &CodexCompactionOptions::new(),
    )
    .unwrap();
    let prior_attachment = parse_codex_compaction_response(
        br#"{"output":[{"type":"compaction","id":"cmp_prior","encrypted_content":"enc_prior_checkpoint"}]}"#,
        TurnId::new(1),
        &seed_encoded,
        Some(replay_store.as_ref()),
    )
    .unwrap()
    .replay_attachment
    .unwrap();

    let mut full_plan = sample_plan(vec![
        user_message(1, "Original turn one"),
        user_message(2, "Original turn two"),
        user_message(3, "New turn"),
    ]);
    full_plan.replay_attachments = vec![prior_attachment];
    let provider = CodexResponsesProvider::new(config, broker)
        .unwrap()
        .with_replay_store(replay_store);
    provider
        .compact_remote(&full_plan, &CodexCompactionOptions::new())
        .await
        .unwrap();

    let captured = server.captured();
    server.finish().await;
    assert_eq!(captured.len(), 2);
    let initial = String::from_utf8(captured[0].body.clone()).unwrap();
    let fallback = String::from_utf8(captured[1].body.clone()).unwrap();
    assert!(initial.contains("enc_prior_checkpoint"));
    assert!(!fallback.contains("enc_prior_checkpoint"));
    assert!(fallback.contains("Original turn one"));
    assert!(fallback.contains("Original turn two"));
    assert!(fallback.contains("New turn"));
}

#[test]
fn openai_api_kind_parses_case_insensitively_infers_endpoints_and_resolves_urls() {
    assert_eq!(
        OpenAiApiKind::from_str("Responses").unwrap(),
        OpenAiApiKind::Responses
    );
    assert_eq!(
        OpenAiApiKind::from_str("OPENAI-RESPONSES").unwrap(),
        OpenAiApiKind::Responses
    );
    assert_eq!(
        OpenAiApiKind::from_str("Codex-Responses").unwrap(),
        OpenAiApiKind::CodexResponses
    );
    assert_eq!(
        OpenAiApiKind::from_str("openai-codex-responses").unwrap(),
        OpenAiApiKind::CodexResponses
    );
    assert_eq!(
        OpenAiApiKind::from_str("Chat-Completions").unwrap(),
        OpenAiApiKind::ChatCompletions
    );
    assert_eq!(
        OpenAiApiKind::from_str("openai-completions").unwrap(),
        OpenAiApiKind::ChatCompletions
    );
    // The value can be a key in the wrong field, so the error must not repeat it.
    let error = OpenAiApiKind::from_str("0123456789abcdef").unwrap_err();
    assert!(matches!(error, OpenAiError::InvalidConfig(_)));
    assert!(!format!("{error} {error:?}").contains("0123456789abcdef"));

    assert_eq!(
        OpenAiApiKind::from_endpoint("https://chatgpt.com/backend-api"),
        Some(OpenAiApiKind::CodexResponses)
    );
    assert_eq!(
        OpenAiApiKind::from_endpoint("https://chatgpt.com/backend-api/codex/responses"),
        Some(OpenAiApiKind::CodexResponses)
    );
    assert_eq!(
        OpenAiApiKind::from_endpoint("http://127.0.0.1:8080/codex/responses"),
        Some(OpenAiApiKind::CodexResponses)
    );
    assert_eq!(
        OpenAiApiKind::from_endpoint("https://api.openai.com/v1/responses"),
        Some(OpenAiApiKind::Responses)
    );
    assert_eq!(
        OpenAiApiKind::from_endpoint("https://api.openai.com/v1/chat/completions"),
        Some(OpenAiApiKind::ChatCompletions)
    );
    assert_eq!(
        OpenAiApiKind::from_endpoint("https://api.openai.com/v1"),
        None
    );

    assert_eq!(
        OpenAiApiKind::Responses.resolve_endpoint("https://api.openai.com/v1"),
        "https://api.openai.com/v1/responses"
    );
    assert_eq!(
        OpenAiApiKind::ChatCompletions.resolve_endpoint("https://api.openai.com/v1"),
        "https://api.openai.com/v1/chat/completions"
    );
    assert_eq!(
        OpenAiApiKind::CodexResponses.resolve_endpoint("https://chatgpt.com/backend-api"),
        DEFAULT_CODEX_RESPONSES_ENDPOINT
    );
}

#[test]
fn a_query_stays_behind_the_endpoint_path() {
    for (kind, base_url, endpoint_url) in [
        (
            OpenAiApiKind::CodexResponses,
            "https://chatgpt.com/backend-api/?trace=1",
            "https://chatgpt.com/backend-api/codex/responses?trace=1",
        ),
        (
            OpenAiApiKind::Responses,
            "https://llm.example.com/v1?key=a/b",
            "https://llm.example.com/v1/responses?key=a/b",
        ),
        (
            OpenAiApiKind::ChatCompletions,
            "https://llm.example.com?version=2",
            "https://llm.example.com/v1/chat/completions?version=2",
        ),
    ] {
        assert_eq!(kind.resolve_endpoint(base_url), endpoint_url);
        assert_eq!(kind.resolve_endpoint(endpoint_url), endpoint_url);
        assert_eq!(OpenAiApiKind::from_endpoint(endpoint_url), Some(kind));
    }
    assert_eq!(
        resolve_codex_compact_endpoint("https://chatgpt.com/backend-api/codex/responses?trace=1"),
        "https://chatgpt.com/backend-api/codex/responses/compact?trace=1"
    );
}

fn codex_config() -> CodexResponsesConfig {
    CodexResponsesConfig::new(
        "gpt-5.4",
        ProviderAccountAffinity::new("codex-acct").unwrap(),
        SecretHandleId::new("codex-oauth-handle").unwrap(),
    )
}

#[test]
fn different_calls_keep_different_codex_ids() {
    let native_ids = ["call_a|item_1", "call_a|item_2", "call_a"];
    let mut calls = Vec::new();
    let mut results = Vec::new();
    for (number, native_id) in (1..).zip(native_ids) {
        let logical_call_id = LogicalCallId::new(number);
        let provider_call_id = Some(ProviderCallId::new(native_id).unwrap());
        calls.push(ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id,
            provider_call_id: provider_call_id.clone(),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "read".to_owned(),
            arguments_json: json!({}),
        }));
        results.push(ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id,
            provider_call_id,
            provider_item_id: None,
            tool_name: "read".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text(native_id),
            },
        }));
    }
    let plan = sample_plan(vec![
        user_message(1, "Read"),
        CanonicalMessage {
            role: MessageRole::Assistant,
            content: calls,
            ..user_message(2, "")
        },
        CanonicalMessage {
            role: MessageRole::Tool,
            content: results,
            ..user_message(3, "")
        },
    ]);

    let options = EncodeOptions::new(1);
    let encoded =
        encode_codex_responses_request_with_options(&codex_config(), &plan, &options).unwrap();
    let wire_ids = |item_type: &str| -> Vec<String> {
        encoded.body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == item_type)
            .map(|item| item["call_id"].as_str().unwrap().to_owned())
            .collect()
    };
    let call_ids = wire_ids("function_call");
    assert_eq!(call_ids, wire_ids("function_call_output"));
    assert_eq!(call_ids[2], "call_a");
    assert_ne!(call_ids[0], call_ids[1]);
    assert_ne!(call_ids[0], call_ids[2]);
    assert_ne!(call_ids[1], call_ids[2]);
}

#[test]
fn compaction_sends_stored_reasoning_only_to_its_own_endpoint() {
    let config = codex_config();
    let store = InMemoryReplayPayloadStore::new();
    let item = json!({
        "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-1"
    });
    let payload = SignedReasoningPayload {
        response_id: None,
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        items: vec![item.to_string()],
    };
    let payload_bytes = serde_json::to_vec(&payload).unwrap();

    let mut reply = user_message(2, "Answer");
    reply.role = MessageRole::Assistant;
    reply.content.insert(
        0,
        ContentBlock::Reasoning {
            text: String::new(),
            signature: Some("enc-1".to_owned()),
        },
    );
    let mut plan = sample_plan(vec![user_message(1, "Ask"), reply, user_message(3, "Next")]);
    plan.replay_attachments = vec![ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_reasoning".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"projection"),
        compatibility_key: config.compatibility_key(),
        payload_ref: store_verified_payload(Some(&store), payload_bytes).unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    }];

    let options = EncodeOptions::new(1).with_replay_store(&store);
    let has_reasoning = |config: &CodexResponsesConfig| {
        let compaction_options = CodexCompactionOptions::new();
        let encoded =
            encode_codex_compaction_request(config, &plan, &options, &compaction_options).unwrap();
        let body = String::from_utf8(encoded.body_bytes().unwrap()).unwrap();
        body.contains("enc-1")
    };
    assert!(has_reasoning(&config));
    let elsewhere = config.with_compact_endpoint_url("https://proxy.example/responses/compact");
    assert!(!has_reasoning(&elsewhere));
}
