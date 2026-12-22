//! Comprehensive live-socket, B4/B5 security, `compat` dialect, `<think>` splitter,
//! `~/.oms/agent/{config.yml, models.yml}` catalog loader, and unified [`AnyOpenAiProvider`]
//! integration tests for `oms-provider-openai`.

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ConnectionEpoch,
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole, MountMode,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, RunId, SchedulingClass,
    SecretHandleId, SessionId, SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_openai::{
    AnyOpenAiProvider, ChatCompletionsCompat, LogicalCallIdAllocator, MAX_SSE_BODY_BYTES,
    MAX_SSE_LINE_BYTES, MalformedCorrelationKind, MaxTokensField, ModelProvider,
    OPENAI_CHAT_COMPLETIONS_API_FAMILY, OpenAiApiKind, OpenAiChatCompletionsConfig,
    OpenAiChatCompletionsProvider, OpenAiError, OpenAiResponsesConfig, OpenAiResponsesProvider,
    PROVIDER_MODULE_ID, ParseContext, ThinkTagStreamSplitter, encode_chat_completions_request,
    encode_responses_request, load_live_model_from_agent_dir,
    load_live_model_from_agent_dir_with_env, load_live_model_from_yaml_strs,
    parse_chat_completions_body, parse_chat_completions_stream, parse_yaml_to_json,
    resolve_chat_completions_endpoint,
};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Pure-Tokio Local HTTP/1.1 Mock Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let val = value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read_body = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read_body {
        let remaining = content_length - already_read_body;
        let mut rest = vec![0u8; remaining];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

fn build_scoped_broker_for_url(
    endpoint_url: &str,
    handle_name: &str,
    secret_literal: &str,
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
    let parsed = Url::parse(endpoint_url).expect("valid URL");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        secret_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
        .expect("broker")
        .with_redactor(redactor);
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                secret_literal,
                vec![origin],
                vec![parsed.path().to_owned()],
            )
            .expect("secret entry"),
        )
        .expect("register secret");

    (handle, Arc::new(broker))
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a UTF-8 file through the confined workspace broker".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn sample_list_dir_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "list_dir".to_owned(),
        description: "List directory entries through the confined workspace broker".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "dir": { "type": "string" } },
            "required": ["dir"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_100_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("cache-chat-main").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-chat-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("chat-plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut out = Vec::new();
    while let Some(ev) = rx.recv().await {
        out.push(ev);
    }
    out
}

// ============================================================================
// TEST 1: Live Local Tokio HTTP SSE Server + `reasoning_content` + Split `<think>`
// ============================================================================

#[tokio::test]
async fn test_1_live_sse_server_reasoning_content_and_split_think_tags() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}/v1");
    let expected_endpoint = format!("http://{addr}/v1/chat/completions");

    let captured_req = Arc::new(Mutex::new(None));
    let captured_req_srv = Arc::clone(&captured_req);

    // Construct SSE frames where:
    // - Frame 1 & 2 carry `reasoning_content` and `reasoning`
    // - Frames 3..14 split `<think>...</think>` across 1-byte and 3-byte `delta.content` chunks
    // - Frames 15..17 stream clean visible prose
    // - Frame 18 carries `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`)
    let sse_frames: Vec<Value> = vec![
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Analyzing prompt. "}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"reasoning":"Checking invariants. "}}]}),
        // 1-byte & 3-byte `<think>` split!
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"<"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"thi"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"nk>"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"Step"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":" 1:"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":" UTF-8 🦀 ok."}}]}),
        // 1-byte & 3-byte `</think>` split!
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"<"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"/th"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"ink"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":">"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"\n"}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"Hello "}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"from "}}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[{"index":0,"delta":{"content":"Qwen4!"},"finish_reason":"stop"}]}),
        json!({"id":"chatcmpl-qwen4-01","choices":[],"usage":{"prompt_tokens":96,"completion_tokens":34,"total_tokens":130,"prompt_tokens_details":{"cached_tokens":32},"completion_tokens_details":{"reasoning_tokens":20}}}),
    ];

    let mut raw_sse = String::new();
    for frame in &sse_frames {
        raw_sse.push_str("data: ");
        raw_sse.push_str(&serde_json::to_string(frame).unwrap());
        raw_sse.push_str("\n\n");
    }
    raw_sse.push_str("data: [DONE]\n\n");

    let server_task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_http_request(&mut socket).await;
        *captured_req_srv.lock().unwrap() = Some(req);

        let headers = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Cache-Control: no-cache\r\n",
            "Connection: close\r\n\r\n"
        );
        socket.write_all(headers.as_bytes()).await.unwrap();
        // Fragment TCP writes into tiny 3-byte chunks to exercise transport + SSE framing!
        for tcp_chunk in raw_sse.as_bytes().chunks(3) {
            socket.write_all(tcp_chunk).await.unwrap();
            socket.flush().await.unwrap();
        }
        let _ = socket.shutdown().await;
    });

    let test_secret = "sk-synthetic-test1-bearer-token-445566";
    let (secret_handle, broker) =
        build_scoped_broker_for_url(&expected_endpoint, "test1-handle", test_secret);

    let cfg = OpenAiChatCompletionsConfig::new(
        &base_url,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-local-vllm").unwrap(),
        secret_handle,
    );
    assert_eq!(cfg.endpoint_url, expected_endpoint);

    let callback_thinking = Arc::new(Mutex::new(String::new()));
    let cb_clone = Arc::clone(&callback_thinking);

    let provider = OpenAiChatCompletionsProvider::new(cfg, broker)
        .unwrap()
        .with_thinking_callback(Arc::new(move |delta: &str| {
            cb_clone.lock().unwrap().push_str(delta);
        }));

    let plan = mk_plan(
        1,
        "qwen3-32b-fp8",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Say hello cleanly".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, rx) = mpsc::channel(64);
    let result = provider.stream_turn_typed(plan, tx).await.unwrap();
    let events = drain_events(rx).await;
    server_task.await.unwrap();

    // Verify broker injected `Authorization: Bearer <secret>` at the transport boundary.
    let seen_req = captured_req
        .lock()
        .unwrap()
        .clone()
        .expect("captured HTTP req");
    assert!(
        seen_req
            .request_line
            .starts_with("POST /v1/chat/completions ")
    );
    assert_eq!(
        seen_req.headers.get("authorization").map(String::as_str),
        Some("Bearer sk-synthetic-test1-bearer-token-445566")
    );

    // Verify thinking was cleanly extracted via BOTH ReasoningDelta events AND ThinkingCallback.
    let expected_thinking = "Analyzing prompt. Checking invariants. Step 1: UTF-8 🦀 ok.";
    let streamed_reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_reasoning, expected_thinking);
    assert_eq!(
        callback_thinking.lock().unwrap().as_str(),
        expected_thinking
    );

    // Verify user-visible text has ZERO raw `<think>` or `</think>` tags!
    let streamed_text: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text, "Hello from Qwen4!");
    assert!(!streamed_text.contains("<think>"));
    assert!(!streamed_text.contains("</think>"));

    assert_eq!(result.response_id.as_deref(), Some("chatcmpl-qwen4-01"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(result.usage.input_tokens, 96);
    assert_eq!(result.usage.output_tokens, 34);
    assert_eq!(result.usage.cached_input_tokens, 32);
    assert_eq!(result.usage.reasoning_tokens, 20);
    assert_eq!(
        result.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: expected_thinking.to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Hello from Qwen4!".to_owned(),
            },
        ]
    );
    assert_eq!(result.replay_attachments.len(), 1);
    assert_eq!(
        result.replay_attachments[0].compatibility_key.api_family,
        OPENAI_CHAT_COMPLETIONS_API_FAMILY
    );

    // Also exhaustively verify `ThinkTagStreamSplitter` across EVERY chunk width 1..=15
    // (respecting UTF-8 char boundaries) including literal `<think>` in visible markdown!
    let tricky_corpus =
        "  \n<think> Deep thought </think>\n\nVisible prose mentioning `<think>` inline.";
    for step in 1..=15 {
        let mut splitter = ThinkTagStreamSplitter::new();
        let mut got_think = String::new();
        let mut got_text = String::new();
        let chars: Vec<char> = tricky_corpus.chars().collect();
        for ch_slice in chars.chunks(step) {
            let chunk: String = ch_slice.iter().collect();
            let part = splitter.push(&chunk);
            assert!(
                splitter.buffered_len() <= ThinkTagStreamSplitter::max_holdback_bytes(),
                "holdback exceeded bound"
            );
            got_think.push_str(&part.thinking_delta);
            got_text.push_str(&part.text_delta);
        }
        let end = splitter.finish();
        got_think.push_str(&end.thinking_delta);
        got_text.push_str(&end.text_delta);
        assert_eq!(got_think, " Deep thought ");
        assert_eq!(got_text, "Visible prose mentioning `<think>` inline.");
    }
}

// ============================================================================
// TEST 2: Multi-Tool `delta.tool_calls` Across 6 SSE Chunks + Turn-2 `role: "tool"` Replay
// ============================================================================

#[tokio::test]
async fn test_2_multi_tool_delta_across_6_sse_chunks_and_turn_2_tool_replay() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1/chat/completions");

    let captured_requests: Arc<Mutex<Vec<CapturedHttpRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_srv = Arc::clone(&captured_requests);

    // 6 SSE chunks interleaving index 0 (`read_file`) and index 1 (`list_dir`) + usage + [DONE].
    let turn1_chunks: Vec<Value> = vec![
        // Chunk 1: index 0 header + partial args
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_qwen_01","type":"function","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}),
        // Chunk 2: index 1 header + partial args
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_qwen_02","type":"function","function":{"name":"list_dir","arguments":"{\"di"}}]}}]}),
        // Chunk 3: index 0 middle args
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\":\""}}]}}]}),
        // Chunk 4: index 1 middle args
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"r\":\"sr"}}]}}]}),
        // Chunk 5: index 0 closing args
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"Cargo.toml\"}"}}]}}]}),
        // Chunk 6: index 1 closing args + finish_reason = "tool_calls"
        json!({"id":"chatcmpl-tc-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"c\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":180,"completion_tokens":42,"total_tokens":222}}),
    ];

    let mut turn1_sse = String::new();
    for chunk in &turn1_chunks {
        turn1_sse.push_str("data: ");
        turn1_sse.push_str(&serde_json::to_string(chunk).unwrap());
        turn1_sse.push_str("\n\n");
    }
    turn1_sse.push_str("data: [DONE]\n\n");

    let turn2_sse = concat!(
        "data: {\"id\":\"chatcmpl-tc-2\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Both workspace tools succeeded.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":260,\"completion_tokens\":9,\"total_tokens\":269}}\n\n",
        "data: [DONE]\n\n"
    )
    .to_owned();

    let server_task = tokio::spawn(async move {
        for resp_body in [turn1_sse, turn2_sse] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            captured_srv.lock().unwrap().push(req);

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{resp_body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (secret_handle, broker) = build_scoped_broker_for_url(
        &endpoint,
        "test2-handle",
        "sk-synthetic-test2-secret-778899",
    );
    let cfg = OpenAiChatCompletionsConfig::new(
        &endpoint,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-rain").unwrap(),
        secret_handle,
    );
    let provider = OpenAiChatCompletionsProvider::new(cfg, broker).unwrap();

    let tools = vec![sample_read_file_tool(), sample_list_dir_tool()];
    let user_msg = mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read Cargo.toml and list src".to_owned(),
        }],
    );

    // Turn 1
    let plan1 = mk_plan(1, "qwen3-32b-fp8", vec![user_msg.clone()], tools.clone());
    let (tx1, rx1) = mpsc::channel(64);
    let res1 = provider.stream_turn_typed(plan1, tx1).await.unwrap();
    let ev1 = drain_events(rx1).await;

    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.usage.input_tokens, 180);
    assert_eq!(res1.usage.output_tokens, 42);
    assert_eq!(res1.tool_calls.len(), 2);

    assert_eq!(res1.tool_calls[0].logical_call_id, LogicalCallId::new(1));
    assert_eq!(
        res1.tool_calls[0].provider_call_id,
        Some(ProviderCallId::new("call_qwen_01").unwrap())
    );
    assert_eq!(res1.tool_calls[0].execution_owner, ExecutionOwner::Host);
    assert_eq!(res1.tool_calls[0].tool_name, "read_file");
    assert_eq!(
        res1.tool_calls[0].arguments_json,
        json!({"path": "Cargo.toml"})
    );

    assert_eq!(res1.tool_calls[1].logical_call_id, LogicalCallId::new(2));
    assert_eq!(
        res1.tool_calls[1].provider_call_id,
        Some(ProviderCallId::new("call_qwen_02").unwrap())
    );
    assert_eq!(res1.tool_calls[1].tool_name, "list_dir");
    assert_eq!(res1.tool_calls[1].arguments_json, json!({"dir": "src"}));

    let arg_delta_count = ev1
        .iter()
        .filter(|event| matches!(event, ProviderEvent::ToolCallArgumentsDelta { .. }))
        .count();
    assert_eq!(arg_delta_count, 6);

    // Turn 2: Feed tool results in REVERSE order (`call_qwen_02` before `call_qwen_01`)
    // and verify canonical `role: "tool"` reordering!
    let asst_msg = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        res1.assistant_content,
    );
    let tool_msg_2 = mk_msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[1].logical_call_id,
            provider_call_id: res1.tool_calls[1].provider_call_id.clone(),
            provider_item_id: None,
            tool_name: "list_dir".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("lib.rs\ncompletions.rs\noms_catalog.rs"),
            },
        })],
    );
    let tool_msg_1 = mk_msg(
        4,
        Some(3),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[0].logical_call_id,
            provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("[package]\nname = \"oms-provider-openai\""),
            },
        })],
    );

    let plan2 = mk_plan(
        2,
        "qwen3-32b-fp8",
        vec![user_msg, asst_msg, tool_msg_2, tool_msg_1],
        tools,
    );
    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn_typed(plan2, tx2).await.unwrap();
    server_task.await.unwrap();

    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res2.assistant_content,
        vec![ContentBlock::Text {
            text: "Both workspace tools succeeded.".to_owned(),
        }]
    );

    let reqs = captured_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);

    // Inspect Turn 1 encoded `tools` format
    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(
        body1["tools"][0],
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 file through the confined workspace broker",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        })
    );

    // Inspect Turn 2 replayed `assistant` (`tool_calls`) and ordered `role: "tool"` messages
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    let msgs2 = body2["messages"].as_array().unwrap();
    assert_eq!(msgs2.len(), 4);
    assert_eq!(msgs2[0]["role"], json!("user"));
    assert_eq!(msgs2[1]["role"], json!("assistant"));
    assert!(msgs2[1]["content"].is_null());
    assert_eq!(msgs2[1]["tool_calls"][0]["id"], json!("call_qwen_01"));
    assert_eq!(msgs2[1]["tool_calls"][0]["type"], json!("function"));
    assert_eq!(
        msgs2[1]["tool_calls"][0]["function"]["name"],
        json!("read_file")
    );
    assert_eq!(msgs2[1]["tool_calls"][1]["id"], json!("call_qwen_02"));
    assert_eq!(
        msgs2[1]["tool_calls"][1]["function"]["name"],
        json!("list_dir")
    );

    // Canonical call order enforced on `role: "tool"` messages!
    assert_eq!(msgs2[2]["role"], json!("tool"));
    assert_eq!(msgs2[2]["tool_call_id"], json!("call_qwen_01"));
    assert_eq!(
        msgs2[2]["content"],
        json!("[package]\nname = \"oms-provider-openai\"")
    );

    assert_eq!(msgs2[3]["role"], json!("tool"));
    assert_eq!(msgs2[3]["tool_call_id"], json!("call_qwen_02"));
    assert_eq!(
        msgs2[3]["content"],
        json!("lib.rs\ncompletions.rs\noms_catalog.rs")
    );
}

// ============================================================================
// TEST 3 (B4): Malformed Duplicate / Missing `tool_calls[].id` & Invalid JSON Rejected
// ============================================================================

#[tokio::test]
async fn test_3_b4_malformed_duplicate_missing_call_ids_and_invalid_json_rejected_fail_closed() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1/chat/completions");

    // 3A: Duplicate native `tool_calls[].id` across index 0 and index 1
    let dup_sse = concat!(
        "data: {\"id\":\"chatcmpl-dup\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_dup_same\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}},{\"index\":1,\"id\":\"call_dup_same\",\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"arguments\":\"{\\\"dir\\\":\\\"src\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    // 3B: Missing/empty native `tool_calls[].id`
    let missing_id_sse = concat!(
        "data: {\"id\":\"chatcmpl-miss\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"   \",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    // 3C: Invalid JSON in `function.arguments`
    let bad_json_sse = concat!(
        "data: {\"id\":\"chatcmpl-badjson\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_valid_01\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\": BROKEN_JSON\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    let server_task = tokio::spawn(async move {
        for body in [dup_sse, missing_id_sse, bad_json_sse] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let (secret_handle, broker) = build_scoped_broker_for_url(
        &endpoint,
        "test3-handle",
        "sk-synthetic-test3-secret-112233",
    );
    let cfg = OpenAiChatCompletionsConfig::new(
        &endpoint,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-b4").unwrap(),
        secret_handle,
    );
    let provider = OpenAiChatCompletionsProvider::new(cfg, broker).unwrap();

    let plan = mk_plan(
        1,
        "qwen3-32b-fp8",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run tools".to_owned(),
            }],
        )],
        vec![sample_read_file_tool(), sample_list_dir_tool()],
    );

    // Verify 3A: Duplicate native call_id rejected BEFORE any ToolCallProposed / Completed
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = provider
        .stream_turn_typed(plan.clone(), tx_dup)
        .await
        .expect_err("duplicate tool_calls[].id MUST fail closed");
    let ev_dup = drain_events(rx_dup).await;
    match err_dup {
        OpenAiError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(native_call_id.as_deref(), Some("call_dup_same"));
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateCallId), got {other:?}"),
    }
    assert!(
        !ev_dup.iter().any(|event| matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )),
        "ZERO ToolCallProposed or Completed events may be emitted for malformed B4 batch"
    );

    // Verify 3B: Missing/whitespace native call_id rejected fail-closed
    let (tx_miss, rx_miss) = mpsc::channel(32);
    let err_miss = provider
        .stream_turn_typed(plan.clone(), tx_miss)
        .await
        .expect_err("empty tool_calls[].id MUST fail closed");
    let ev_miss = drain_events(rx_miss).await;
    assert!(matches!(
        err_miss,
        OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            ..
        }
    ));
    assert!(!ev_miss.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Verify 3C: Malformed JSON arguments rejected fail-closed
    let (tx_bad, rx_bad) = mpsc::channel(32);
    let err_bad = provider
        .stream_turn_typed(plan, tx_bad)
        .await
        .expect_err("invalid JSON tool arguments MUST fail closed");
    let ev_bad = drain_events(rx_bad).await;
    assert!(matches!(err_bad, OpenAiError::MalformedResponse(_)));
    assert!(!ev_bad.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    server_task.await.unwrap();
}

// ============================================================================
// TEST 4 (B5): Cross-Origin HTTP 302 Redirect Rejected Fail-Closed Without Credential Leak
// ============================================================================

#[tokio::test]
async fn test_4_b5_cross_origin_http_302_redirect_rejected_fail_closed_by_broker() {
    let canary_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let canary_addr = canary_listener.local_addr().unwrap();
    let canary_hits = Arc::new(AtomicUsize::new(0));
    let canary_hits_srv = Arc::clone(&canary_hits);

    let _canary_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = canary_listener.accept().await {
            canary_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock.shutdown().await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin_listener.local_addr().unwrap();
    let origin_endpoint = format!("http://{origin_addr}/v1/chat/completions");
    let cross_origin_target = format!("http://{canary_addr}/v1/chat/completions");

    let origin_task = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut socket, _) = origin_listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: {cross_origin_target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let secret_value = "sk-synthetic-b5-top-secret-never-exfiltrate-999111";
    let (secret_handle, broker) =
        build_scoped_broker_for_url(&origin_endpoint, "test4-b5-handle", secret_value);

    let plan = mk_plan(
        1,
        "qwen3-32b-fp8",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    // 4A: Default `RedirectPolicy::DenyAll` rejects 302 immediately
    let cfg_deny = OpenAiChatCompletionsConfig::new(
        &origin_endpoint,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-b5").unwrap(),
        secret_handle.clone(),
    );
    assert_eq!(cfg_deny.redirect_policy, RedirectPolicy::DenyAll);
    let provider_deny =
        OpenAiChatCompletionsProvider::new(cfg_deny, Arc::clone(&broker) as _).unwrap();
    let (tx1, _rx1) = mpsc::channel(16);
    let err1 = provider_deny
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("302 redirect MUST be denied by RedirectPolicy::DenyAll");
    assert!(
        err1.to_string().contains("RedirectPolicy::DenyAll"),
        "unexpected error: {err1}"
    );
    assert!(
        !err1.to_string().contains(secret_value),
        "error message MUST NEVER contain raw secret"
    );

    // 4B: Even under `RedirectPolicy::SameOriginOnly`, cross-origin 302 redirect is denied before following!
    let cfg_same = OpenAiChatCompletionsConfig::new(
        &origin_endpoint,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-b5").unwrap(),
        secret_handle,
    )
    .with_redirect_policy(RedirectPolicy::SameOriginOnly);
    let provider_same =
        OpenAiChatCompletionsProvider::new(cfg_same, Arc::clone(&broker) as _).unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    let err2 = provider_same
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("cross-origin 302 redirect MUST be denied by SameOriginOnly");
    assert!(
        err2.to_string().contains("cross-origin redirect denied"),
        "unexpected error: {err2}"
    );
    assert!(!err2.to_string().contains(secret_value));

    origin_task.await.unwrap();
    assert_eq!(
        canary_hits.load(Ordering::SeqCst),
        0,
        "cross-origin redirect target MUST receive ZERO requests and ZERO credentials"
    );
}

// ============================================================================
// TEST 5: `compat` Flags (`supportsDeveloperRole`, `maxTokensField`, `stripThinkingHistory`, Reasoning)
// ============================================================================

#[test]
fn test_5_compat_flags_developer_role_max_tokens_reasoning_and_strip_thinking_history() {
    // Verify endpoint resolution variants first.
    assert_eq!(
        resolve_chat_completions_endpoint("https://llm.example.com/v1"),
        "https://llm.example.com/v1/chat/completions"
    );
    assert_eq!(
        resolve_chat_completions_endpoint("https://api.openai.com/v1/chat/completions"),
        "https://api.openai.com/v1/chat/completions"
    );
    assert_eq!(
        resolve_chat_completions_endpoint("http://127.0.0.1:8000"),
        "http://127.0.0.1:8000/v1/chat/completions"
    );

    // 5A: Qwen4 / vLLM `local-vllm` compat profile:
    //     supportsDeveloperRole = false -> "role": "system"
    //     maxTokensField = "max_tokens"
    //     stripThinkingHistory = true -> strips prior ContentBlock::Reasoning AND prior <think>...</think>
    //     thinkingFormat = "qwen-chat-template" + qwenTemplateReasoningEffort = true
    let qwen_compat = ChatCompletionsCompat::default()
        .with_supports_developer_role(false)
        .with_max_tokens_field(MaxTokensField::MaxTokens)
        .with_supports_reasoning_effort(true)
        .with_thinking_format(Some("qwen-chat-template".to_owned()))
        .with_qwen_template_reasoning_effort(true)
        .with_qwen_preserve_thinking(false)
        .with_strip_thinking_history(true);

    let qwen_cfg = OpenAiChatCompletionsConfig::new(
        "https://llm.example.com/v1",
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-local-vllm").unwrap(),
        SecretHandleId::new("local-vllm-handle").unwrap(),
    )
    .with_compat(qwen_compat)
    .with_instructions_override("Follow strict safe-Rust standards.")
    .with_reasoning_effort("high")
    .with_max_output_tokens(65_536);

    let plan_turn2 = mk_plan(
        2,
        "qwen3-32b-fp8",
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::Developer,
                vec![ContentBlock::Text {
                    text: "Workspace rule: zero warnings.".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Explain phase 1.".to_owned(),
                }],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Assistant,
                vec![
                    ContentBlock::Reasoning {
                        text: "HISTORICAL_REASONING_BLOCK_MUST_BE_STRIPPED".to_owned(),
                        signature: None,
                    },
                    ContentBlock::Text {
                        text: "<think>INLINE_HISTORICAL_THINK_TAG_MUST_BE_STRIPPED</think>\nPhase 1 is verified."
                            .to_owned(),
                    },
                ],
            ),
            mk_msg(
                4,
                Some(3),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Now explain phase 2.".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );

    let encoded_qwen =
        encode_chat_completions_request(&qwen_cfg, &plan_turn2, 1_700_100_050_000).unwrap();
    let body = &encoded_qwen.body;

    assert_eq!(body["max_tokens"], json!(65_536));
    assert!(body.get("max_completion_tokens").is_none());
    assert_eq!(
        body["chat_template_kwargs"],
        json!({
            "enable_thinking": true,
            "reasoning_effort": "high",
        })
    );
    assert!(
        body.get("reasoning_effort").is_none(),
        "qwen-chat-template dialect keeps reasoning_effort inside chat_template_kwargs"
    );

    let msgs = body["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 5);
    // Both instructions_override and MessageRole::Developer emitted as `"role": "system"`!
    assert_eq!(msgs[0]["role"], json!("system"));
    assert_eq!(msgs[1]["role"], json!("system"));
    assert!(
        !msgs
            .iter()
            .any(|message| message["role"] == json!("developer")),
        "supportsDeveloperRole=false MUST emit zero developer roles"
    );
    assert_eq!(msgs[3]["role"], json!("assistant"));
    assert_eq!(msgs[3]["content"], json!("Phase 1 is verified."));
    assert!(msgs[3].get("reasoning_content").is_none());

    let serialized = serde_json::to_string(body).unwrap();
    assert!(!serialized.contains("HISTORICAL_REASONING_BLOCK_MUST_BE_STRIPPED"));
    assert!(!serialized.contains("INLINE_HISTORICAL_THINK_TAG_MUST_BE_STRIPPED"));
    assert!(!serialized.contains("<think>"));

    // 5B: Strict OpenAI compat preset (`developer` role + `max_completion_tokens` + top-level `reasoning_effort`)
    let strict_cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1",
        "o4-mini",
        ProviderAccountAffinity::new("acct-openai").unwrap(),
        SecretHandleId::new("openai-handle").unwrap(),
    )
    .with_compat(ChatCompletionsCompat::strict_openai().with_supports_reasoning_effort(true))
    .with_reasoning_effort("xhigh")
    .with_max_output_tokens(8_192);

    let encoded_strict =
        encode_chat_completions_request(&strict_cfg, &plan_turn2, 1_700_100_050_000).unwrap();
    assert_eq!(encoded_strict.body["max_completion_tokens"], json!(8_192));
    assert!(encoded_strict.body.get("max_tokens").is_none());
    assert_eq!(
        encoded_strict.body["reasoning_effort"],
        json!("high"),
        "strict OpenAI reasoning_effort normalizes xhigh -> high"
    );
    assert!(encoded_strict.body.get("chat_template_kwargs").is_none());
    assert_eq!(
        encoded_strict.body["messages"][0]["role"],
        json!("developer")
    );
}

// ============================================================================
// TEST 6: `~/.oms/agent/{config.yml, models.yml}` Loader, Debug Redaction & Env Fallback
// ============================================================================

#[test]
fn catalog_key_shorter_than_eight_bytes_is_not_a_redaction_rule() {
    let load = |api_key: &str| {
        let models_yml = format!(
            "providers:\n  local:\n    baseUrl: https://llm.example.com/v1\n    api: openai-completions\n    apiKey: \"{api_key}\"\n    models:\n      - id: mock\n        name: Mock\n"
        );
        load_live_model_from_yaml_strs(
            Some("modelRoles:\n  default: local/mock\n"),
            &models_yml,
            None,
            None,
        )
        .expect("load catalog")
    };

    let short = load("localxx");
    assert_eq!(
        short.redactor.redact_bytes(b"fix src/localxx.rs"),
        b"fix src/localxx.rs"
    );
    assert_eq!(short.protected_secret.literal, b"localxx");
    assert!(
        !short
            .http_broker
            .scrub_diagnostic("rejected key localxx")
            .contains("localxx"),
        "the broker must still hold the key"
    );

    let long = load("localxxx");
    assert_eq!(
        long.redactor.redact_bytes(b"key localxxx"),
        b"key [REDACTED]"
    );
}

#[test]
fn test_6_oms_agent_catalog_loader_local_vllm_fixture_redaction_and_env_fallback() {
    let tmp = tempfile::tempdir().expect("tempdir");

    let synthetic_secret = "sk-synthetic-local-vllm-fixture-key-do-not-leak-864209";

    let config_yml = concat!(
        "update:\n",
        "  auto: true\n",
        "setupVersion: 3\n",
        "recap:\n",
        "  enabled: false\n",
        "extendedContext: true\n",
        "modelRoles:\n",
        "  default: local-vllm/qwen3-32b-fp8:high\n",
        "dev:\n",
        "  autoqaConsent: denied\n",
        "model:\n",
        "  toolCallLoopGuard:\n",
        "    threshold: 2\n",
    );

    let models_yml = format!(
        concat!(
            "providers:\n",
            "  local-vllm:\n",
            "    baseUrl: https://llm.example.com/v1\n",
            "    api: openai-completions\n",
            "    apiKey: \"{secret}\"\n",
            "    compat:\n",
            "      thinkingFormat: qwen-chat-template\n",
            "      qwenPreserveThinking: false\n",
            "      stripThinkingHistory: true\n",
            "      qwenTemplateReasoningEffort: true\n",
            "      supportsDeveloperRole: false\n",
            "      supportsReasoningEffort: true\n",
            "      supportsStore: false\n",
            "      maxTokensField: max_tokens\n",
            "    models:\n",
            "      - id: qwen3-32b-fp8\n",
            "        name: Qwen3-32B FP8 (local-vllm)\n",
            "        reasoning: true\n",
            "        input:\n",
            "          - text\n",
            "        contextWindow: 131072\n",
            "        maxTokens: 65536\n",
            "        thinking:\n",
            "          mode: effort\n",
            "          efforts:\n",
            "            - low\n",
            "            - high\n",
            "            - xhigh\n",
        ),
        secret = synthetic_secret
    );

    std::fs::write(tmp.path().join("config.yml"), config_yml).unwrap();
    std::fs::write(tmp.path().join("models.yml"), &models_yml).unwrap();

    let loaded = load_live_model_from_agent_dir(tmp.path(), None, None)
        .expect("load synthetic ~/.oms/agent catalog");
    let profile = &loaded.profile;

    assert_eq!(profile.provider_id, "local-vllm");
    assert_eq!(profile.model_id, "qwen3-32b-fp8");
    assert_eq!(profile.display_name, "Qwen3-32B FP8 (local-vllm)");
    assert_eq!(profile.thinking_effort, "high");
    assert_eq!(profile.context_window_tokens, 131_072);
    assert_eq!(profile.max_output_tokens, 65_536);
    assert_eq!(profile.api_kind, OpenAiApiKind::ChatCompletions);
    assert_eq!(
        profile.endpoint_url,
        "https://llm.example.com/v1/chat/completions"
    );
    assert!(!profile.compat.supports_developer_role);
    assert!(profile.compat.strip_thinking_history);
    assert!(profile.compat.qwen_template_reasoning_effort);
    assert!(profile.compat.supports_reasoning_effort);
    assert!(profile.compat.include_reasoning_effort);
    assert_eq!(profile.compat.max_tokens_field, MaxTokensField::MaxTokens);
    assert_eq!(
        profile.compat.thinking_format.as_deref(),
        Some("qwen-chat-template")
    );

    // Verify Debug output prints `<redacted>` and contains ZERO bytes of the fixture `apiKey`!
    let profile_dbg = format!("{profile:?}");
    let bundle_dbg = format!("{loaded:?}");
    assert!(profile_dbg.contains("<redacted>"));
    assert!(bundle_dbg.contains("<redacted>"));
    assert!(
        !profile_dbg.contains(synthetic_secret),
        "ResolvedLiveModelProfile Debug MUST NEVER leak apiKey"
    );
    assert!(
        !bundle_dbg.contains(synthetic_secret),
        "LoadedLiveModelProfile Debug MUST NEVER leak apiKey"
    );

    // Verify `StreamingLiteralRedactor` scrubs the fixture `apiKey` across arbitrary 3-byte chunks!
    let diagnostic_leak = format!("Upstream failed with token {synthetic_secret} on retry");
    let mut stream_redactor = loaded.redactor.clone();
    let mut scrubbed_stream = Vec::new();
    for chunk in diagnostic_leak.as_bytes().chunks(3) {
        scrubbed_stream.extend_from_slice(&stream_redactor.push_chunk(chunk));
    }
    scrubbed_stream.extend_from_slice(&stream_redactor.finish());
    let scrubbed_str = String::from_utf8(scrubbed_stream).unwrap();
    assert_eq!(
        scrubbed_str,
        "Upstream failed with token [REDACTED] on retry"
    );
    assert!(!scrubbed_str.contains(synthetic_secret));

    // Also verify `ScopedHttpCredentialBroker::scrub_diagnostic` scrubs the registered secret.
    let broker_scrubbed = loaded.http_broker.scrub_diagnostic(&diagnostic_leak);
    assert!(!broker_scrubbed.contains(synthetic_secret));
    assert!(broker_scrubbed.contains("[REDACTED]"));

    // Verify flow-style YAML (`{ default: ... }` and `efforts: ["low", "high", "xhigh"]`) also parses identically!
    let flow_doc = parse_yaml_to_json(
        r#"
modelRoles: { default: "local-vllm/qwen3-32b-fp8:xhigh" }
efforts: ["low", "high", "xhigh"]
"#,
    )
    .unwrap();
    assert_eq!(
        flow_doc["modelRoles"]["default"],
        json!("local-vllm/qwen3-32b-fp8:xhigh")
    );
    assert_eq!(flow_doc["efforts"], json!(["low", "high", "xhigh"]));

    // Block scalars keep the relative indentation of deeper lines.
    assert_eq!(
        parse_yaml_to_json("k: |\n  a\n    b\n  c\n").unwrap(),
        json!({ "k": "a\n  b\nc\n" })
    );
    // Folding joins lines at the base indentation, but not around a deeper line.
    assert_eq!(
        parse_yaml_to_json("k: >-\n  a\n  b\n    c\n  d\n  e\nnext: 1\n").unwrap(),
        json!({ "k": "a b\n  c\nd e", "next": 1 })
    );

    // Verify fallback discovery from `OPENAI_API_KEY` + `OPENAI_BASE_URL` + `OMS_MODEL`
    // when `~/.oms/agent/models.yml` is absent!
    let empty_agent_dir = tempfile::tempdir().expect("empty agent dir");
    let env_secret = "sk-synthetic-env-fallback-key-55443322";
    let env_loaded = load_live_model_from_agent_dir_with_env(
        empty_agent_dir.path(),
        None,
        None,
        |var| match var {
            "OPENAI_API_KEY" => Some(env_secret.to_owned()),
            "OPENAI_BASE_URL" => Some("http://127.0.0.1:11434/v1".to_owned()),
            "OMS_MODEL" => Some("ollama/qwen3-coder:low".to_owned()),
            _ => None,
        },
    )
    .expect("env fallback discovery");

    assert_eq!(env_loaded.profile.provider_id, "ollama");
    assert_eq!(env_loaded.profile.model_id, "qwen3-coder");
    assert_eq!(env_loaded.profile.thinking_effort, "low");
    assert_eq!(env_loaded.profile.api_kind, OpenAiApiKind::ChatCompletions);
    assert_eq!(
        env_loaded.profile.endpoint_url,
        "http://127.0.0.1:11434/v1/chat/completions"
    );
    assert!(!format!("{env_loaded:?}").contains(env_secret));
    assert_eq!(
        String::from_utf8(env_loaded.redactor.redact_bytes(env_secret.as_bytes())).unwrap(),
        "[REDACTED]"
    );
}

// ============================================================================
// TEST 7: `AnyOpenAiProvider` Unified Polymorphism (`Responses` + `ChatCompletions`)
// ============================================================================

#[tokio::test]
async fn test_7_any_openai_provider_unified_polymorphism_and_json_fallback() {
    // Server 1: OpenAI Responses (`/v1/responses`) SSE endpoint
    let resp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let resp_addr = resp_listener.local_addr().unwrap();
    let resp_endpoint = format!("http://{resp_addr}/v1/responses");

    let resp_task = tokio::spawn(async move {
        let (mut socket, _) = resp_listener.accept().await.unwrap();
        let _ = read_http_request(&mut socket).await;
        let sse = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_poly_01\",\"status\":\"in_progress\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Hello from Responses API.\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_poly_01\",\"status\":\"completed\",\"usage\":{\"input_tokens\":20,\"output_tokens\":6}}}\n\n",
            "data: [DONE]\n\n"
        );
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
        );
        socket.write_all(http.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    // Server 2: OpenAI Chat Completions (`/v1/chat/completions`) returning non-streaming `application/json`
    // containing `<think>...</think>` inside `message.content`!
    let chat_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let chat_addr = chat_listener.local_addr().unwrap();
    let chat_endpoint = format!("http://{chat_addr}/v1/chat/completions");

    let chat_task = tokio::spawn(async move {
        let (mut socket, _) = chat_listener.accept().await.unwrap();
        let _ = read_http_request(&mut socket).await;
        let json_body = serde_json::to_string(&json!({
            "id": "chatcmpl_poly_02",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>Quick JSON fallback check.</think>\nHello from Chat Completions API."
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 11,
                "total_tokens": 36
            }
        }))
        .unwrap();
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json_body.len(),
            json_body
        );
        socket.write_all(http.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    let (resp_handle, resp_broker) = build_scoped_broker_for_url(
        &resp_endpoint,
        "poly-resp-handle",
        "sk-synthetic-poly-resp-111",
    );
    let (chat_handle, chat_broker) = build_scoped_broker_for_url(
        &chat_endpoint,
        "poly-chat-handle",
        "sk-synthetic-poly-chat-222",
    );

    let responses_provider = OpenAiResponsesProvider::new(
        OpenAiResponsesConfig::new(
            &resp_endpoint,
            "gpt-5.4",
            ProviderAccountAffinity::new("acct-poly-1").unwrap(),
            resp_handle,
        ),
        resp_broker,
    )
    .unwrap();

    let chat_provider = OpenAiChatCompletionsProvider::new(
        OpenAiChatCompletionsConfig::new(
            &chat_endpoint,
            "qwen3-32b-fp8",
            ProviderAccountAffinity::new("acct-poly-2").unwrap(),
            chat_handle,
        ),
        chat_broker,
    )
    .unwrap();

    let any_resp = AnyOpenAiProvider::from(responses_provider);
    let any_chat = AnyOpenAiProvider::from(chat_provider);
    assert_eq!(any_resp.api_kind(), OpenAiApiKind::Responses);
    assert_eq!(any_chat.api_kind(), OpenAiApiKind::ChatCompletions);

    // Drive BOTH seamlessly through unified `Arc<dyn ModelProvider>`!
    let providers: Vec<Arc<dyn ModelProvider>> =
        vec![any_resp.into_arc_provider(), any_chat.into_arc_provider()];

    let plan = mk_plan(
        1,
        "",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Greet polymorphically".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let mut collected_texts = Vec::new();
    for provider in &providers {
        assert_eq!(provider.provider_id(), PROVIDER_MODULE_ID);
        let constraints = provider.projection_constraints(&plan).await.unwrap();
        assert!(constraints.estimated_input_cost > 0);

        let (tx, _rx) = mpsc::channel(32);
        let res = provider.stream_turn(plan.clone(), tx).await.unwrap();
        assert_eq!(res.finish_reason, ProviderFinishReason::Stop);

        let visible: String = res
            .assistant_content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        collected_texts.push(visible);
    }

    resp_task.await.unwrap();
    chat_task.await.unwrap();

    assert_eq!(
        collected_texts,
        vec![
            "Hello from Responses API.".to_owned(),
            "Hello from Chat Completions API.".to_owned(),
        ]
    );
}

// ============================================================================
// TEST 8: End-to-End Catalog `build_provider()` + Live Epoch Bump + Unclosed `<think>` EOF
// ============================================================================

#[tokio::test]
async fn test_8_catalog_build_provider_end_to_end_live_epochs_and_unclosed_think_eof() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let captured_auth = Arc::new(Mutex::new(None));
    let captured_auth_srv = Arc::clone(&captured_auth);

    // Server streams an unclosed `<think>` block truncated by `finish_reason: "length"` (max_tokens)
    // to verify EOF inside `<think>` routes remaining text to reasoning and NEVER leaks `<think>`!
    let server_task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let req = read_http_request(&mut socket).await;
        *captured_auth_srv.lock().unwrap() = req.headers.get("authorization").cloned();

        let sse = concat!(
            "data: {\"id\":\"chatcmpl-e2e-8\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<thi\"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-e2e-8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>Deep reasoning cut off at max_tokens\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":16,\"total_tokens\":46}}\n\n",
            "data: [DONE]\n\n"
        );
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
        );
        socket.write_all(http.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let config_yml = "modelRoles:\n  default: local-vllm/qwen3-32b-fp8:xhigh\n";
    let models_yml = format!(
        concat!(
            "providers:\n",
            "  local-vllm:\n",
            "    baseUrl: http://{addr}/v1\n",
            "    api: openai-completions\n",
            "    apiKey: \"${{LOCAL_VLLM_TEST_TOKEN}}\"\n",
            "    compat:\n",
            "      thinkingFormat: qwen-chat-template\n",
            "      qwenTemplateReasoningEffort: true\n",
            "      supportsDeveloperRole: false\n",
            "      supportsReasoningEffort: true\n",
            "      stripThinkingHistory: true\n",
            "      maxTokensField: max_tokens\n",
            "    models:\n",
            "      - id: qwen3-32b-fp8\n",
            "        name: Qwen3-32B FP8 (local-vllm)\n",
            "        reasoning: true\n",
            "        contextWindow: 131072\n",
            "        maxTokens: 65536\n",
        ),
        addr = addr
    );
    std::fs::write(tmp.path().join("config.yml"), config_yml).unwrap();
    std::fs::write(tmp.path().join("models.yml"), models_yml).unwrap();

    let epochs = LiveEpochFence::initial();
    // Bump lease & policy epochs before building provider, and bump capability epoch AFTER building!
    epochs.bump_lease().unwrap();
    epochs.bump_policy().unwrap();

    let env_token = "sk-synthetic-env-indirection-token-314159";
    let loaded =
        load_live_model_from_agent_dir_with_env(tmp.path(), None, Some(epochs.clone()), |name| {
            if name == "LOCAL_VLLM_TEST_TOKEN" {
                Some(env_token.to_owned())
            } else {
                None
            }
        })
        .expect("load catalog with ${VAR} apiKey indirection");

    assert_eq!(loaded.profile.thinking_effort, "xhigh");
    let unified_provider = loaded.build_provider().expect("build unified provider");
    assert_eq!(unified_provider.api_kind(), OpenAiApiKind::ChatCompletions);
    assert_eq!(unified_provider.model(), "qwen3-32b-fp8");

    // Advance capability epoch live — `LiveFenceEpochBridge` must propagate the new epoch seamlessly!
    epochs.bump_capability().unwrap();

    let plan = mk_plan(
        1,
        "",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Think deeply".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, rx) = mpsc::channel(32);
    let res = unified_provider
        .stream_turn_typed(plan, tx)
        .await
        .expect("live brokered turn succeeds with synchronized epochs");
    let events = drain_events(rx).await;
    server_task.await.unwrap();

    assert_eq!(
        captured_auth.lock().unwrap().as_deref(),
        Some("Bearer sk-synthetic-env-indirection-token-314159")
    );
    assert_eq!(res.finish_reason, ProviderFinishReason::Length);
    assert_eq!(
        res.assistant_content,
        vec![ContentBlock::Reasoning {
            text: "Deep reasoning cut off at max_tokens".to_owned(),
            signature: None,
        }]
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::TextDelta { .. })),
        "unclosed <think> block at EOF MUST NOT leak into visible TextDelta"
    );
}

// ============================================================================
// TEST 9 (H12): Refusal & `content_filter` Suppress Tool Calls in Chat Completions
// ============================================================================

#[tokio::test]
async fn test_9_h12_chat_completions_refusal_and_content_filter_suppress_tool_calls() {
    let cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1",
        "gpt-5",
        ProviderAccountAffinity::new("acct-h12").unwrap(),
        SecretHandleId::new("openai-h12-handle").unwrap(),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"chat-h12"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
        continuation_ttl_ms: None,
    };
    let alloc = LogicalCallIdAllocator::default();

    // 9A: SSE stream with `delta.tool_calls` AND `delta.refusal`
    let refusal_sse = concat!(
        "data: {\"id\":\"chatcmpl-h12-ref\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_ref_chat_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/passwd\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-h12-ref\",\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"Cannot access sensitive system files.\"},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":9,\"total_tokens\":29}}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = parse_chat_completions_stream(refusal_sse.as_bytes(), &ctx, &alloc, &tx1)
        .await
        .expect("refusal SSE should complete with Refusal finish reason");
    drop(tx1);
    let ev1 = drain_events(rx1).await;
    assert_eq!(res1.finish_reason, ProviderFinishReason::Refusal);
    assert!(
        res1.tool_calls.is_empty(),
        "refused chat turn MUST clear tool_calls"
    );
    assert_eq!(res1.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        res1.replay_attachments,
        [] as [oms_contracts::ReplayAttachment; 0]
    );
    assert!(
        !ev1.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
    assert!(ev1.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { message, .. } if message.contains("sensitive system files")
    )));

    // 9B: SSE stream with `delta.tool_calls` AND `finish_reason: "content_filter"`
    let cf_sse = concat!(
        "data: {\"id\":\"chatcmpl-h12-cf\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_cf_chat_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"secret.txt\\\"}\"}}]},\"finish_reason\":\"content_filter\"}],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":6,\"total_tokens\":21}}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx2, rx2) = mpsc::channel(32);
    let res2 = parse_chat_completions_stream(cf_sse.as_bytes(), &ctx, &alloc, &tx2)
        .await
        .expect("content_filter SSE should complete with ContentFilter finish reason");
    drop(tx2);
    let ev2 = drain_events(rx2).await;
    assert_eq!(res2.finish_reason, ProviderFinishReason::ContentFilter);
    assert!(
        res2.tool_calls.is_empty(),
        "content_filter chat turn MUST clear tool_calls"
    );
    assert_eq!(res2.assistant_content, [] as [ContentBlock; 0]);
    assert!(
        !ev2.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
    assert!(ev2.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic {
            provider_code: Some(code),
            ..
        } if code == "content_filter"
    )));

    // 9C: Non-streaming JSON body containing both `message.refusal` and `message.tool_calls`
    let refusal_json = serde_json::to_vec(&json!({
        "id": "chatcmpl-h12-json",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "refusal": "Policy prohibits this tool call.",
                "tool_calls": [{
                    "id": "call_ref_json_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"secret.txt\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }))
    .unwrap();
    let (tx3, rx3) = mpsc::channel(32);
    let res3 = parse_chat_completions_body(&refusal_json, &ctx, &alloc, &tx3)
        .await
        .expect("refusal JSON body should complete with Refusal");
    drop(tx3);
    let ev3 = drain_events(rx3).await;
    assert_eq!(res3.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(res3.tool_calls, [] as [oms_contracts::ToolCallSpec; 0]);
    assert_eq!(res3.assistant_content, [] as [ContentBlock; 0]);
    assert!(
        !ev3.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
}

// ============================================================================
// TEST 10 (M4): Conflicting `tool_calls[0].id` Rejection & Clean `fn_name` Accumulation
// ============================================================================

#[tokio::test]
async fn test_10_m4_chat_completions_conflicting_tool_call_id_and_fn_name_accumulation() {
    let cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1",
        "gpt-5",
        ProviderAccountAffinity::new("acct-m4").unwrap(),
        SecretHandleId::new("openai-m4-handle").unwrap(),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"chat-m4"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
        continuation_ttl_ms: None,
    };
    let alloc = LogicalCallIdAllocator::default();

    // 10A: Conflicting non-empty `id` on `tool_calls[0]` MUST fail closed with B4 MalformedNativeCorrelation!
    let conflicting_id_sse = concat!(
        "data: {\"id\":\"chatcmpl-conflict\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_first_id\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-conflict\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_second_evil_id\",\"function\":{\"arguments\":\"\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx1, rx1) = mpsc::channel(32);
    let err1 = parse_chat_completions_stream(conflicting_id_sse.as_bytes(), &ctx, &alloc, &tx1)
        .await
        .expect_err("conflicting tool_calls[0].id MUST fail closed");
    drop(tx1);
    let ev1 = drain_events(rx1).await;
    assert!(err1.is_malformed_native_correlation());
    assert!(matches!(
        err1,
        OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::ConflictingCallId,
            native_call_id: Some(ref cid),
            ..
        } if cid == "call_second_evil_id"
    ));
    assert!(!ev1.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 10B: Streamed repeated single-char `fn_name` deltas (`"a"`, `"a"`, `"_tool"` and `"d"`, `"d"`)
    //      MUST NOT drop repeated characters!
    let streamed_name_sse = concat!(
        "data: {\"id\":\"chatcmpl-names\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_aa\",\"type\":\"function\",\"function\":{\"name\":\"a\",\"arguments\":\"\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-names\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"a\",\"arguments\":\"\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-names\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"_tool\",\"arguments\":\"{}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-names\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_dd\",\"type\":\"function\",\"function\":{\"name\":\"d\",\"arguments\":\"\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-names\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"d\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = parse_chat_completions_stream(streamed_name_sse.as_bytes(), &ctx, &alloc, &tx2)
        .await
        .expect("streamed repeated single-char tool names must succeed");
    assert_eq!(res2.tool_calls.len(), 2);
    assert_eq!(res2.tool_calls[0].tool_name, "aa_tool");
    assert_eq!(res2.tool_calls[1].tool_name, "dd");

    // 10C: Server repeating matching `id` + full `name` on subsequent chunks does NOT double the name.
    let repeated_header_sse = concat!(
        "data: {\"id\":\"chatcmpl-repeat\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_rep_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-repeat\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_rep_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx3, _rx3) = mpsc::channel(32);
    let res3 = parse_chat_completions_stream(repeated_header_sse.as_bytes(), &ctx, &alloc, &tx3)
        .await
        .expect("repeated full header with matching id must succeed");
    assert_eq!(res3.tool_calls.len(), 1);
    assert_eq!(res3.tool_calls[0].tool_name, "read_file");
    assert_eq!(res3.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
}

// ============================================================================
// TEST 11 (M4): Chat Completions HTTP 401 Scrubbing & Bounded Lazy SSE Parsing
// ============================================================================

#[tokio::test]
async fn test_11_m4_chat_completions_http_error_scrubbing_and_sse_bounds() {
    // 11A: Live HTTP 401 error excerpt scrubbing
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1/chat/completions");

    let server_task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut socket).await;
        let err_json = serde_json::to_string(&json!({
            "error": {
                "code": "invalid_api_key",
                "message": "Incorrect API key provided: sk-chat-secret999888. Header Authorization: Bearer tok_secret_abc, x-api-key: raw_key_xyz, api_key=my_api_key_42."
            }
        }))
        .unwrap();
        let resp = format!(
            "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            err_json.len(),
            err_json
        );
        socket.write_all(resp.as_bytes()).await.unwrap();
        let _ = socket.shutdown().await;
    });

    let (secret_handle, broker) =
        build_scoped_broker_for_url(&endpoint, "test11-handle", "sk-chat-secret999888");
    let cfg = OpenAiChatCompletionsConfig::new(
        &endpoint,
        "qwen3-32b-fp8",
        ProviderAccountAffinity::new("acct-scrub").unwrap(),
        secret_handle,
    );
    let provider = OpenAiChatCompletionsProvider::new(cfg.clone(), broker).unwrap();

    let plan = mk_plan(
        1,
        "qwen3-32b-fp8",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx, _rx) = mpsc::channel(8);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("HTTP 401 must fail");
    server_task.await.unwrap();

    match err {
        OpenAiError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
        } => {
            assert_eq!(status, 401);
            assert_eq!(provider_code.as_deref(), Some("invalid_api_key"));
            assert!(!body_excerpt.contains("sk-chat-secret999888"));
            assert!(!body_excerpt.contains("tok_secret_abc"));
            assert!(!body_excerpt.contains("raw_key_xyz"));
            assert!(!body_excerpt.contains("my_api_key_42"));
            assert!(body_excerpt.contains("Incorrect API key provided: [REDACTED]."));
            assert!(body_excerpt.contains("Bearer [REDACTED]"));
            assert!(body_excerpt.contains("x-api-key: [REDACTED]"));
            assert!(body_excerpt.contains("api_key=[REDACTED]"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // 11B: Oversize SSE line & body bounds in Chat Completions parser
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"chat-bounds"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
        continuation_ttl_ms: None,
    };
    let alloc = LogicalCallIdAllocator::default();

    // In-band errors, as an object and as a string.
    let long_message = format!("bad sk-in-message {}", "m ".repeat(600));
    for error in [
        json!({ "code": format!("sk-in-code {}", "c ".repeat(200)), "message": long_message }),
        json!(long_message),
    ] {
        let sse = format!("data: {}\n\n", json!({ "error": error }));
        let (tx_err, _rx_err) = mpsc::channel(8);
        let err = parse_chat_completions_stream(sse.as_bytes(), &ctx, &alloc, &tx_err)
            .await
            .expect_err("an in-band error must fail");
        let OpenAiError::ProviderResponseFailed { code, message } = err else {
            panic!("expected ProviderResponseFailed, got {err:?}");
        };
        assert!(message.starts_with("bad [REDACTED] m"), "{message}");
        assert!(message.len() <= 515, "{}", message.len());
        assert!(
            code.is_none_or(|code| code.starts_with("[REDACTED] c") && code.len() <= 131),
            "the code must be scrubbed and bounded"
        );
    }

    let mut oversize_line = String::with_capacity(MAX_SSE_LINE_BYTES + 32);
    oversize_line.push_str("data: ");
    oversize_line.extend(std::iter::repeat_n('y', MAX_SSE_LINE_BYTES + 1));
    oversize_line.push_str("\n\n");
    let (tx_line, _rx_line) = mpsc::channel(8);
    let err_line = parse_chat_completions_stream(oversize_line.as_bytes(), &ctx, &alloc, &tx_line)
        .await
        .expect_err("oversize chat SSE line must be rejected");
    assert!(
        matches!(err_line, OpenAiError::MalformedResponse(ref message) if message.contains("line length"))
    );

    let oversize_body = vec![b':'; MAX_SSE_BODY_BYTES + 1];
    let (tx_body, _rx_body) = mpsc::channel(8);
    let err_body = parse_chat_completions_stream(&oversize_body, &ctx, &alloc, &tx_body)
        .await
        .expect_err("oversize chat SSE body must be rejected");
    assert!(
        matches!(err_body, OpenAiError::MalformedResponse(ref message) if message.contains("body length"))
    );
}

// ============================================================================
// TEST 12 (H31): Chat Completions Explicit `reasoning_effort` & Catalog Respect
// ============================================================================

#[test]
fn test_12_h31_chat_completions_reasoning_effort_and_catalog_opt_out() {
    let plan = mk_plan(
        1,
        "o4-mini",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Verify effort propagation.".to_owned(),
            }],
        )],
        Vec::new(),
    );

    // 12A: Direct endpoint with explicit `.with_reasoning_effort("high")` enables
    // `compat.supports_reasoning_effort` and serializes `"reasoning_effort": "high"`.
    let direct_cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1/chat/completions",
        "o4-mini",
        ProviderAccountAffinity::new("acct-h31-direct").unwrap(),
        SecretHandleId::new("openai-h31-handle").unwrap(),
    )
    .with_compat(ChatCompletionsCompat::default())
    .with_reasoning_effort("high");

    assert!(direct_cfg.compat.supports_reasoning_effort);
    let direct_encoded =
        encode_chat_completions_request(&direct_cfg, &plan, 1_700_100_050_000).unwrap();
    assert_eq!(direct_encoded.body["reasoning_effort"], json!("high"));

    // 12B: Direct endpoint with `"off"` / `"none"` omits `"reasoning_effort"`.
    let off_cfg = OpenAiChatCompletionsConfig::new(
        "https://api.openai.com/v1/chat/completions",
        "o4-mini",
        ProviderAccountAffinity::new("acct-h31-off").unwrap(),
        SecretHandleId::new("openai-h31-handle").unwrap(),
    )
    .with_reasoning_effort("off");
    assert!(!off_cfg.compat.supports_reasoning_effort);
    let off_encoded = encode_chat_completions_request(&off_cfg, &plan, 1_700_100_050_000).unwrap();
    assert!(off_encoded.body.get("reasoning_effort").is_none());

    // 12C: Explicit `.with_supports_reasoning_effort(false)` is respected even when
    // `.with_reasoning_effort("high")` is called afterward.
    let opt_out_cfg = OpenAiChatCompletionsConfig::new(
        "https://legacy.example.com/v1/chat/completions",
        "legacy-model",
        ProviderAccountAffinity::new("acct-h31-optout").unwrap(),
        SecretHandleId::new("openai-h31-handle").unwrap(),
    )
    .with_compat(ChatCompletionsCompat::default().with_supports_reasoning_effort(false))
    .with_reasoning_effort("high");
    assert!(!opt_out_cfg.compat.supports_reasoning_effort);
    let opt_out_encoded =
        encode_chat_completions_request(&opt_out_cfg, &plan, 1_700_100_050_000).unwrap();
    assert!(
        opt_out_encoded.body.get("reasoning_effort").is_none(),
        "explicit with_supports_reasoning_effort(false) must suppress reasoning_effort"
    );

    // 12D: Catalog `models.yml` with `supportsReasoningEffort: false` keeps `"reasoning_effort"`
    // omitted even when a role specifies `:high` (and even if `with_reasoning_effort` is called later).
    let catalog_config_yml = "modelRoles:\n  default: legacy-chat/plain-model:high\n";
    let catalog_models_yml = concat!(
        "providers:\n",
        "  legacy-chat:\n",
        "    baseUrl: https://legacy.example.com/v1\n",
        "    api: openai-completions\n",
        "    apiKey: \"sk-synthetic-h31-catalog-optout\"\n",
        "    compat:\n",
        "      supportsReasoningEffort: false\n",
        "    models:\n",
        "      - id: plain-model\n",
        "        name: Plain Model\n",
        "        reasoning: true\n",
    );
    let loaded_chat =
        load_live_model_from_yaml_strs(Some(catalog_config_yml), catalog_models_yml, None, None)
            .expect("load catalog with supportsReasoningEffort: false");
    let cat_chat_cfg = loaded_chat.profile.to_chat_completions_config().unwrap();
    assert!(!cat_chat_cfg.compat.supports_reasoning_effort);
    let cat_encoded =
        encode_chat_completions_request(&cat_chat_cfg, &plan, 1_700_100_050_000).unwrap();
    assert!(
        cat_encoded.body.get("reasoning_effort").is_none(),
        "catalog supportsReasoningEffort: false must not emit reasoning_effort"
    );
    let cat_chat_after_builder = cat_chat_cfg.with_reasoning_effort("high");
    assert!(!cat_chat_after_builder.compat.supports_reasoning_effort);

    // 12E: Catalog `models.yml` with `api: openai-responses` propagates `:high` into
    // `OpenAiResponsesConfig::reasoning_effort` and emits `"reasoning": { "effort": "high" }`.
    let resp_config_yml = "modelRoles:\n  default: openai-resp/gpt-5.4:high\n";
    let resp_models_yml = concat!(
        "providers:\n",
        "  openai-resp:\n",
        "    baseUrl: https://api.openai.com/v1\n",
        "    api: openai-responses\n",
        "    apiKey: \"sk-synthetic-h31-responses\"\n",
        "    models:\n",
        "      - id: gpt-5.4\n",
        "        name: GPT-5.4\n",
        "        reasoning: true\n",
    );
    let loaded_resp =
        load_live_model_from_yaml_strs(Some(resp_config_yml), resp_models_yml, None, None)
            .expect("load openai-responses catalog");
    let resp_cfg = loaded_resp.profile.to_responses_config().unwrap();
    assert_eq!(resp_cfg.reasoning_effort.as_deref(), Some("high"));
    let resp_encoded = encode_responses_request(&resp_cfg, &plan, 1_700_100_050_000).unwrap();
    assert_eq!(resp_encoded.body["reasoning"], json!({ "effort": "high" }));
}
