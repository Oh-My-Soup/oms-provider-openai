//! Comprehensive unit and fixture tests for `oms-provider-openai`
//! (RFC-0001 v5 §4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId,
    CanonicalMessage, CapabilityEpoch, CapabilitySpec, ConnectionEpoch, ContentBlock,
    ContentDigest, ContractSlot, DeliveryState, EffectLifecycleState, ExecutionContextScope,
    ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LeaseEpoch,
    LogicalCallId, MessageRole, ModuleId, ModuleManifest, MountMode, NetworkProtocol, PolicyEpoch,
    PromptCacheRoutingKey, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderItemId, ProviderRequestPlan, RedirectPolicy, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, RunId, SchedulingClass, SecretHandleId, SessionId,
    SpeculationClass, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TrustClass, TurnId,
};
use oms_provider_openai::{
    AtomicEpochProvider, ContinuationPolicy, DEFAULT_OPENAI_RESPONSES_ENDPOINT, EncodeOptions,
    EpochSnapshot, FallbackReason, FixedClock, InMemoryContributionResolver,
    LogicalCallIdAllocator, MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, MalformedCorrelationKind,
    OPENAI_RESPONSES_API_FAMILY, OpenAiError, OpenAiResponsesConfig, OpenAiResponsesProvider,
    PROVIDER_MODULE_ID, ParseContext, RequestReplayStrategy, RetryPolicy,
    compute_projection_digest, encode_responses_request, encode_responses_request_with_options,
    parse_responses_body, parse_responses_stream,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

// ============================================================================
// Mock Host HTTP/Credential Broker Fixture
// ============================================================================

struct MockHttpBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl MockHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for MockHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        self.queued_responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("MockHttpBroker ran out of queued responses")
    }
}

fn sse_ok(body: &str) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "text/event-stream".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: body.as_bytes().to_vec(),
        final_url: DEFAULT_OPENAI_RESPONSES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn json_ok(body: &Value) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: serde_json::to_vec(body).unwrap(),
        final_url: DEFAULT_OPENAI_RESPONSES_ENDPOINT.to_owned(),
        redirect_count: 0,
    }
}

fn default_config() -> OpenAiResponsesConfig {
    OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("acct-primary").unwrap(),
        SecretHandleId::new("openai-api-key-handle").unwrap(),
    )
    .with_instructions_override("You are a concise, precise engineering assistant.")
    .with_max_output_tokens(2048)
    .with_continuation_ttl_ms(Some(60_000))
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a UTF-8 file through the brokered workspace handle".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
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
        description: "List directory entries through the brokered workspace handle".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "dir": { "type": "string" }
            },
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

fn msg(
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
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn base_plan(
    turn_id: u64,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("cache-route-main").unwrap()),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-workspace-a").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("plan-{turn_id}").as_bytes()),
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
// TEST 1: Streaming SSE Text + Single Tool Call
// ============================================================================

#[tokio::test]
async fn test_1_streaming_sse_text_and_single_tool_call() {
    let sse_fixture = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_turn1_001\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_01\",\"output_index\":0,\"content_index\":0,\"delta\":\"Let me inspect \"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_01\",\"output_index\":0,\"content_index\":0,\"delta\":\"Cargo.toml.\"}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_item_01\",\"type\":\"function_call\",\"call_id\":\"call_native_01\",\"name\":\"read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_item_01\",\"output_index\":1,\"delta\":\"{\\\"path\\\":\"}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_item_01\",\"output_index\":1,\"delta\":\"\\\"Cargo.toml\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_item_01\",\"output_index\":1,\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_turn1_001\",\"status\":\"completed\",\"usage\":{\"input_tokens\":140,\"output_tokens\":28,\"input_tokens_details\":{\"cached_tokens\":64},\"output_tokens_details\":{\"reasoning_tokens\":0}}}}\n\n",
        "data: [DONE]\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(sse_fixture))]));
    let clock = Arc::new(FixedClock::new(1_700_000_100_000));
    let config = default_config();
    let provider = OpenAiResponsesProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_clock(clock);

    assert_eq!(provider.provider_id(), PROVIDER_MODULE_ID);

    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Check Cargo.toml".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    let (tx, rx) = mpsc::channel(32);
    let result = provider.stream_turn(plan.clone(), tx).await.unwrap();
    let events = drain_events(rx).await;

    // Verify exact streaming ProviderEvent sequence & deltas.
    let text_deltas: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text_deltas, vec!["Let me inspect ", "Cargo.toml."]);

    let arg_deltas: Vec<(LogicalCallId, &str)> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::ToolCallArgumentsDelta {
                logical_call_id,
                delta_json,
            } => Some((*logical_call_id, delta_json.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        arg_deltas,
        vec![
            (LogicalCallId::new(1), "{\"path\":"),
            (LogicalCallId::new(1), "\"Cargo.toml\"}"),
        ]
    );

    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(ref id),
            acknowledged_at_unix_ms: 1_700_000_100_000,
        } if id == "resp_turn1_001"
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    // Verify strict LogicalCallId / ProviderCallId / ProviderItemId / ExecutionOwner separation.
    assert_eq!(result.response_id.as_deref(), Some("resp_turn1_001"));
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(result.usage.input_tokens, 140);
    assert_eq!(result.usage.output_tokens, 28);
    assert_eq!(result.usage.cached_input_tokens, 64);
    assert_eq!(result.tool_calls.len(), 1);

    let tc = &result.tool_calls[0];
    assert_eq!(tc.logical_call_id, LogicalCallId::new(1));
    assert_eq!(
        tc.provider_call_id,
        Some(ProviderCallId::new("call_native_01").unwrap())
    );
    assert_eq!(
        tc.provider_item_id,
        Some(ProviderItemId::new("fc_item_01").unwrap())
    );
    assert_eq!(tc.execution_owner, ExecutionOwner::Host);
    assert_eq!(tc.tool_name, "read_file");
    assert_eq!(tc.arguments_json, json!({ "path": "Cargo.toml" }));

    // Verify assistant_content preserves both assistant text and ToolCall in canonical order.
    assert_eq!(result.assistant_content.len(), 2);
    assert_eq!(
        result.assistant_content[0],
        ContentBlock::Text {
            text: "Let me inspect Cargo.toml.".to_owned()
        }
    );
    assert_eq!(
        result.assistant_content[1],
        ContentBlock::ToolCall(tc.clone())
    );

    // Verify durable ReplayAttachments (AppendDelta + CorrelationMetadata) with full ReplayCompatibilityKey.
    assert_eq!(result.replay_attachments.len(), 2);
    let expected_compat = config.compatibility_key();
    let expected_digest = compute_projection_digest(&config, &plan, &[1]);
    assert_eq!(
        result.replay_attachments[0].replay_mode,
        ReplayMode::AppendDelta
    );
    assert_eq!(
        result.replay_attachments[1].replay_mode,
        ReplayMode::CorrelationMetadata
    );
    for att in &result.replay_attachments {
        assert_eq!(att.owner, ModuleId::new(PROVIDER_MODULE_ID).unwrap());
        assert_eq!(att.covered_entries, vec![1]);
        assert_eq!(att.base_projection_digest, expected_digest);
        assert_eq!(att.compatibility_key, expected_compat);
        assert_eq!(
            att.compatibility_key.api_family,
            OPENAI_RESPONSES_API_FAMILY
        );
    }

    // Verify ephemeral Continuation.
    let cont = result
        .continuation
        .expect("expected ephemeral Continuation");
    assert_eq!(cont.connection_epoch, ConnectionEpoch::initial());
    assert_eq!(cont.previous_response_id.as_deref(), Some("resp_turn1_001"));
    assert_eq!(cont.acknowledged_input, vec![1]);
    assert_eq!(cont.projection_digest, expected_digest);
    assert_eq!(cont.expires_at_unix_ms, Some(1_700_000_160_000));

    // Verify outgoing tools schema encoding.
    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let sent_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(
        sent_body["tools"],
        json!([{
            "type": "function",
            "name": "read_file",
            "description": "Read a UTF-8 file through the brokered workspace handle",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            },
            "strict": false
        }])
    );
}

// ============================================================================
// TEST 2: Parallel Multi-Tool Call Streaming + Ordered function_call_output Replay
// ============================================================================

#[tokio::test]
async fn test_2_parallel_multi_tool_calls_and_ordered_function_call_output_replay() {
    // Interleaved parallel tool calls where output_index 1 finishes BEFORE output_index 0.
    let turn1_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_parallel_1\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_a\",\"type\":\"function_call\",\"call_id\":\"call_first\",\"name\":\"read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_b\",\"type\":\"function_call\",\"call_id\":\"call_second\",\"name\":\"list_dir\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_b\",\"output_index\":1,\"delta\":\"{\\\"dir\\\":\\\"src\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_b\",\"output_index\":1,\"arguments\":\"{\\\"dir\\\":\\\"src\\\"}\"}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_a\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_a\",\"output_index\":0,\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_parallel_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":80,\"output_tokens\":40}}}\n\n"
    );

    let turn2_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_parallel_2\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Both files inspected.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_parallel_2\",\"status\":\"completed\"}}\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(turn1_sse)),
        Ok(sse_ok(turn2_sse)),
    ]));
    let clock = Arc::new(FixedClock::new(1_700_000_200_000));
    let provider = OpenAiResponsesProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_clock(clock.clone());

    let tools = vec![sample_read_file_tool(), sample_list_dir_tool()];
    let user_msg = msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Inspect lib.rs and list src/".to_owned(),
        }],
    );

    // Turn 1: Receive parallel tool calls.
    let plan1 = base_plan(1, vec![user_msg.clone()], tools.clone());
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan1, tx1).await.unwrap();
    let ev1 = drain_events(rx1).await;

    assert_eq!(res1.tool_calls.len(), 2);
    // Canonical output_index order preserved despite call_second finishing first!
    assert_eq!(res1.tool_calls[0].logical_call_id, LogicalCallId::new(1));
    assert_eq!(
        res1.tool_calls[0]
            .provider_call_id
            .as_ref()
            .unwrap()
            .as_str(),
        "call_first"
    );
    assert_eq!(res1.tool_calls[0].tool_name, "read_file");

    assert_eq!(res1.tool_calls[1].logical_call_id, LogicalCallId::new(2));
    assert_eq!(
        res1.tool_calls[1]
            .provider_call_id
            .as_ref()
            .unwrap()
            .as_str(),
        "call_second"
    );
    assert_eq!(res1.tool_calls[1].tool_name, "list_dir");

    let proposed_order: Vec<&str> = ev1
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::ToolCallProposed(spec) => {
                spec.provider_call_id.as_ref().map(ProviderCallId::as_str)
            }
            _ => None,
        })
        .collect();
    assert_eq!(proposed_order, vec!["call_first", "call_second"]);

    // Turn 2: Feed ToolResultBlocks in REVERSE execution order (call_second before call_first).
    // Verify provider reorders `function_call_output` strictly into canonical call order!
    let asst_msg = msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        res1.assistant_content,
    );
    let tool_msg_second_first = msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[1].logical_call_id,
            provider_call_id: res1.tool_calls[1].provider_call_id.clone(),
            provider_item_id: res1.tool_calls[1].provider_item_id.clone(),
            tool_name: "list_dir".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("lib.rs\nconfig.rs"),
            },
        })],
    );
    let tool_msg_first_second = msg(
        4,
        Some(3),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[0].logical_call_id,
            provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
            provider_item_id: res1.tool_calls[0].provider_item_id.clone(),
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Denied {
                reason: "outside granted subpath".to_owned(),
                hard_denial: true,
            },
        })],
    );

    clock.advance_ms(5_000); // Still well within 60_000ms TTL.
    let mut plan2 = base_plan(
        2,
        vec![
            user_msg,
            asst_msg,
            tool_msg_second_first,
            tool_msg_first_second,
        ],
        tools,
    );
    plan2.continuation = res1.continuation;
    plan2.replay_attachments = res1.replay_attachments;

    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn(plan2, tx2).await.unwrap();
    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);

    let captured = broker.captured();
    assert_eq!(captured.len(), 2);
    let req2_body: Value = serde_json::from_slice(&captured[1].body).unwrap();

    // Active continuation sends previous_response_id + ONLY the two ordered function_call_output items!
    assert_eq!(req2_body["previous_response_id"], json!("resp_parallel_1"));
    let input_arr = req2_body["input"].as_array().unwrap();
    assert_eq!(input_arr.len(), 2);
    assert_eq!(input_arr[0]["type"], json!("function_call_output"));
    assert_eq!(input_arr[0]["call_id"], json!("call_first"));
    let denied_output: Value =
        serde_json::from_str(input_arr[0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(denied_output["status"], json!("denied"));
    assert_eq!(denied_output["hard_denial"], json!(true));

    assert_eq!(input_arr[1]["type"], json!("function_call_output"));
    assert_eq!(input_arr[1]["call_id"], json!("call_second"));
    assert_eq!(input_arr[1]["output"], json!("lib.rs\nconfig.rs"));
}

// ============================================================================
// TEST 3 (Scenario 2 / B4): Duplicate & Missing/Empty Native call_id Rejection
// ============================================================================

#[tokio::test]
async fn test_3_scenario_2_b4_duplicate_and_missing_native_call_ids_rejected_before_execution() {
    let config = default_config();
    let parse_ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::initial(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"proj-b4"),
        compatibility_key: config.compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_000_300_000,
        continuation_policy: ContinuationPolicy::Enabled {
            ttl_ms: Some(60_000),
        },
    };

    // 3A: Duplicate native `call_id`s in SSE batch -> distinct LogicalCallIds assigned,
    //     entire batch rejected BEFORE execution (zero ToolCallProposed / Completed emitted).
    let duplicate_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_dup\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_dup_99\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_dup_99\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_dup\",\"status\":\"completed\"}}\n\n"
    );

    let alloc = LogicalCallIdAllocator::default();
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = parse_responses_stream(duplicate_sse.as_bytes(), &parse_ctx, &alloc, &tx_dup)
        .await
        .expect_err("duplicate native call_id batch MUST be rejected");
    drop(tx_dup);
    let events_dup = drain_events(rx_dup).await;

    match &err_dup {
        OpenAiError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(*kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(native_call_id.as_deref(), Some("call_dup_99"));
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(
                logical_call_ids[0], logical_call_ids[1],
                "every malformed call MUST receive a distinct internal LogicalCallId"
            );
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateCallId), got {other:?}"),
    }
    assert!(
        !events_dup.iter().any(|event| matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )),
        "ZERO ToolCallProposed or Completed events may be emitted for a malformed batch"
    );

    // Also verify end-to-end through `oms_sdk::Provider::stream_turn`!
    let broker_dup = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(duplicate_sse))]));
    let provider_dup = OpenAiResponsesProvider::new(config.clone(), broker_dup).unwrap();
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );
    let (tx_p, rx_p) = mpsc::channel(32);
    let sdk_err = provider_dup
        .stream_turn(plan.clone(), tx_p)
        .await
        .expect_err("Provider::stream_turn MUST reject duplicate call_id batch");
    let events_p = drain_events(rx_p).await;
    assert!(
        sdk_err.to_string().contains("MalformedNativeCorrelation"),
        "expected MalformedNativeCorrelation in SdkError, got: {sdk_err}"
    );
    assert!(!events_p.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 3B: Missing native `call_id` on host-owned function_call -> rejected BEFORE execution,
    //     never fabricating a synthetic native call_id!
    let missing_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_missing\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_missing\",\"type\":\"function_call\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_missing\",\"status\":\"completed\"}}\n\n"
    );

    let (tx_miss, rx_miss) = mpsc::channel(32);
    let err_miss = parse_responses_stream(missing_sse.as_bytes(), &parse_ctx, &alloc, &tx_miss)
        .await
        .expect_err("missing native call_id MUST be rejected");
    drop(tx_miss);
    let events_miss = drain_events(rx_miss).await;

    match &err_miss {
        OpenAiError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(*kind, MalformedCorrelationKind::MissingOrEmptyCallId);
            assert_eq!(*native_call_id, None);
            assert_eq!(logical_call_ids.len(), 1);
            assert_eq!(logical_call_ids[0], LogicalCallId::new(3));
        }
        other => panic!("expected MalformedNativeCorrelation(MissingOrEmptyCallId), got {other:?}"),
    }
    assert!(!events_miss.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // 3C: Empty/whitespace native `call_id` in non-streaming JSON body -> also rejected!
    let empty_json = serde_json::to_vec(&json!({
        "id": "resp_empty_json",
        "status": "completed",
        "output": [{
            "id": "fc_empty",
            "type": "function_call",
            "call_id": "   ",
            "name": "read_file",
            "arguments": "{\"path\":\"a.rs\"}"
        }]
    }))
    .unwrap();

    let (tx_emp, rx_emp) = mpsc::channel(32);
    let err_emp = parse_responses_body(&empty_json, &parse_ctx, &alloc, &tx_emp)
        .await
        .expect_err("empty/whitespace native call_id in JSON body MUST be rejected");
    drop(tx_emp);
    let events_emp = drain_events(rx_emp).await;
    assert!(err_emp.is_malformed_native_correlation());
    assert!(matches!(
        err_emp,
        OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            ..
        }
    ));
    assert!(!events_emp.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

// ============================================================================
// TEST 4 (Scenario 12): Active Continuation vs. Expired / Invalidated Fallback
// ============================================================================

#[tokio::test]
async fn test_4_scenario_12_continuation_active_vs_expired_and_invalidated_fallback() {
    let config = default_config();
    let tools = vec![sample_read_file_tool()];

    let mem_blob = BlobRef::new("blob:sha256:session-start-mem").unwrap();
    let mem_receipt = InjectionReceipt {
        injection_id: "inj-session-start-1".to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"oms-memory-local"),
        config_digest: ContentDigest::sha256_of(b"mem-cfg"),
        renderer_version: semver::Version::new(0, 1, 0),
        placement: PromptRegion::SessionStartMemory,
        ordering_key: "0001".to_owned(),
        rendered_content_ref: mem_blob.clone(),
        rendered_content_digest: ContentDigest::sha256_of(
            b"Remember: workspace uses rustc 1.100.1",
        ),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: DeliveryState::Submitted,
        delivered_at_unix_ms: None,
    };

    let mut resolver = InMemoryContributionResolver::new();
    resolver.insert(mem_blob, "Remember: workspace uses rustc 1.100.1");

    // Turn 1: User asks question, provider returns response + tool call + encrypted reasoning block.
    let user_msg = msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read README.md".to_owned(),
        }],
    );

    let mut plan1 = base_plan(1, vec![user_msg.clone()], tools.clone());
    plan1.rendered_contributions = vec![mem_receipt.clone()];

    let turn1_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_cont_01\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_r1\",\"type\":\"function_call\",\"call_id\":\"call_readme\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_cont_01\",\"status\":\"completed\"}}\n\n"
    );

    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(turn1_sse))]));
    let clock = Arc::new(FixedClock::new(1_700_000_500_000));
    let provider = OpenAiResponsesProvider::new(config.clone(), broker)
        .unwrap()
        .with_clock(clock.clone())
        .with_contribution_resolver(Arc::new(resolver.clone()));

    let (tx1, _rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan1, tx1).await.unwrap();
    let active_cont = res1.continuation.expect("turn 1 continuation");
    assert_eq!(active_cont.expires_at_unix_ms, Some(1_700_000_560_000));

    // Build Turn 2 canonical transcript INCLUDING:
    // - Assistant message with signed/encrypted reasoning payload + ToolCall
    // - ToolResult message
    // - Foreign provider SignedBlock ReplayAttachment (MUST NEVER leak as plain text!)
    // - Adopted InjectionReceipt (note delivery_state moved Submitted -> CanonicallyAdopted!)
    let mut adopted_receipt = mem_receipt.clone();
    adopted_receipt.delivery_state = DeliveryState::CanonicallyAdopted;
    adopted_receipt.delivered_at_unix_ms = Some(1_700_000_500_000);

    let asst_msg = msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        vec![
            ContentBlock::Reasoning {
                text: "SECRET_CHAIN_OF_THOUGHT_DO_NOT_SERIALIZE".to_owned(),
                signature: Some("enc_sig_opaque_payload_xyz".to_owned()),
            },
            ContentBlock::ToolCall(res1.tool_calls[0].clone()),
        ],
    );
    let tool_msg = msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res1.tool_calls[0].logical_call_id,
            provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
            provider_item_id: res1.tool_calls[0].provider_item_id.clone(),
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("# OMS v2 README"),
            },
        })],
    );

    let foreign_signed_attachment = ReplayAttachment {
        owner: ModuleId::new("oms/provider-anthropic").unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_thinking".to_owned(),
        covered_entries: vec![1, 2],
        base_projection_digest: ContentDigest::sha256_of(b"foreign-proj"),
        compatibility_key: ReplayCompatibilityKey {
            provider_impl: "oms/provider-anthropic".to_owned(),
            api_family: "anthropic_messages".to_owned(),
            endpoint: "https://api.anthropic.com/v1/messages".to_owned(),
            account_scope: ProviderAccountAffinity::new("acct-anthropic").unwrap(),
            model_compat_class: "claude-4".to_owned(),
            encoding_rev: "v1".to_owned(),
        },
        payload_ref: BlobRef::new("blob:sha256:foreign-signed-secret").unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    };

    let mut plan2 = base_plan(2, vec![user_msg, asst_msg, tool_msg], tools);
    plan2.rendered_contributions = vec![adopted_receipt];
    plan2.continuation = Some(active_cont.clone());
    plan2.replay_attachments = res1.replay_attachments;
    plan2.replay_attachments.push(foreign_signed_attachment);

    // 4A: Active unexpired continuation -> uses previous_response_id + ONLY delta function_call_output!
    let active_encoded = encode_responses_request_with_options(
        &config,
        &plan2,
        &EncodeOptions::new(1_700_000_510_000)
            .with_connection_epoch(ConnectionEpoch::initial())
            .with_contribution_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(active_encoded.strategy, RequestReplayStrategy::Continuation);
    assert_eq!(
        active_encoded.body["previous_response_id"],
        json!("resp_cont_01")
    );
    let active_inputs = active_encoded.body["input"].as_array().unwrap();
    assert_eq!(
        active_inputs.len(),
        1,
        "Continuation mode MUST send only the delta function_call_output (no duplicated history)"
    );
    assert_eq!(active_inputs[0]["type"], json!("function_call_output"));
    assert_eq!(active_inputs[0]["call_id"], json!("call_readme"));
    assert_eq!(active_inputs[0]["output"], json!("# OMS v2 README"));

    // 4B: Expired continuation (`now_unix_ms >= expires_at_unix_ms`) -> automatic fallback to
    //     Canonical Full-History Fallback Mode with ZERO previous_response_id, ZERO duplicates,
    //     and ZERO plaintext downgrade of encrypted/signed payloads!
    let expired_encoded = encode_responses_request_with_options(
        &config,
        &plan2,
        &EncodeOptions::new(1_700_000_560_000) // exactly at expiry
            .with_connection_epoch(ConnectionEpoch::initial())
            .with_contribution_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        expired_encoded.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::Expired
        }
    );
    assert!(
        expired_encoded.body.get("previous_response_id").is_none(),
        "expired fallback MUST omit previous_response_id"
    );

    let full_json_str = serde_json::to_string(&expired_encoded.body).unwrap();
    assert!(
        !full_json_str.contains("SECRET_CHAIN_OF_THOUGHT_DO_NOT_SERIALIZE"),
        "signed/encrypted reasoning MUST NEVER be serialized as plain text"
    );
    assert!(
        !full_json_str.contains("enc_sig_opaque_payload_xyz"),
        "reasoning signature MUST NEVER leak as plain text"
    );
    assert!(
        !full_json_str.contains("foreign-signed-secret"),
        "foreign ReplayAttachment MUST NEVER be serialized into request body"
    );

    let fallback_inputs = expired_encoded.body["input"].as_array().unwrap();
    // Expect exactly 4 unique items:
    // [0] user (SessionStartMemory contribution, without system or developer authority)
    // [1] user ("Read README.md")
    // [2] function_call ("call_readme")
    // [3] function_call_output ("call_readme")
    assert_eq!(
        fallback_inputs.len(),
        4,
        "expected exactly 4 non-duplicated canonical items, got: {fallback_inputs:?}"
    );
    assert_eq!(fallback_inputs[0]["role"], json!("user"));
    assert_eq!(
        fallback_inputs[0]["content"][0]["text"],
        json!("Remember: workspace uses rustc 1.100.1")
    );
    assert_eq!(fallback_inputs[1]["role"], json!("user"));
    assert_eq!(
        fallback_inputs[1]["content"][0]["text"],
        json!("Read README.md")
    );
    assert_eq!(fallback_inputs[2]["type"], json!("function_call"));
    assert_eq!(fallback_inputs[2]["call_id"], json!("call_readme"));
    assert_eq!(fallback_inputs[3]["type"], json!("function_call_output"));
    assert_eq!(fallback_inputs[3]["call_id"], json!("call_readme"));

    // 4C: Invalidated continuation (mismatched projection_digest OR stale connection_epoch) ->
    //     also cleanly falls back with zero previous_response_id and zero duplicates!
    let mut invalidated_plan = plan2.clone();
    invalidated_plan
        .continuation
        .as_mut()
        .unwrap()
        .projection_digest = ContentDigest::sha256_of(b"stale-invalidated-digest");

    let inv_encoded =
        encode_responses_request(&config, &invalidated_plan, 1_700_000_510_000).unwrap();
    assert_eq!(
        inv_encoded.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::ProjectionDigestMismatch
        }
    );
    assert!(inv_encoded.body.get("previous_response_id").is_none());

    // Connection epoch mismatch (e.g. after session reconnect) also invalidates continuation.
    let epoch_mismatch_encoded = encode_responses_request_with_options(
        &config,
        &plan2,
        &EncodeOptions::new(1_700_000_510_000)
            .with_connection_epoch(ConnectionEpoch::new(2))
            .with_contribution_resolver(&resolver),
    )
    .unwrap();
    assert_eq!(
        epoch_mismatch_encoded.strategy,
        RequestReplayStrategy::CanonicalFullHistoryFallback {
            reason: FallbackReason::ConnectionEpochMismatch
        }
    );
    assert!(
        epoch_mismatch_encoded
            .body
            .get("previous_response_id")
            .is_none()
    );
}

// ============================================================================
// TEST 5 (R19 / B5): Brokered SecretHandleId & RedirectPolicy::DenyAll Enforcement
// ============================================================================

#[tokio::test]
async fn test_5_brokered_secret_handle_and_redirect_policy_deny_all() {
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(json_ok(&json!({
        "id": "resp_sec_01",
        "status": "completed",
        "output": [{
            "id": "msg_sec",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "Secured!" }]
        }],
        "usage": { "input_tokens": 12, "output_tokens": 4 }
    })))]));

    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(9),
        policy_epoch: PolicyEpoch::new(4),
        capability_epoch: CapabilityEpoch::new(3),
    }));

    let config = default_config();
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    // Verify insecure AllowListedOrigins policy is rejected by config validation.
    let bad_cfg = config
        .clone()
        .with_redirect_policy(RedirectPolicy::AllowListedOrigins {
            origins: vec!["https://evil.example.com".to_owned()],
        });
    assert!(matches!(
        bad_cfg.validate(),
        Err(OpenAiError::InvalidConfig(_))
    ));

    let provider = OpenAiResponsesProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_epoch_provider(epochs);

    let plan = base_plan(
        1,
        vec![msg(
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

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn(plan, tx).await.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let req = &captured[0];

    // Verify broker receives opaque SecretHandleId (NEVER raw API key/Authorization header!).
    assert_eq!(req.method, "POST");
    assert_eq!(req.url, DEFAULT_OPENAI_RESPONSES_ENDPOINT);
    assert_eq!(
        req.secret_handle,
        Some(SecretHandleId::new("openai-api-key-handle").unwrap())
    );
    assert_eq!(req.credential_header.as_deref(), Some("authorization"));
    assert_eq!(req.credential_prefix.as_deref(), Some("Bearer "));
    assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);

    // Ensure NO raw authorization / api-key header is ever injected by the provider itself.
    for key in req.headers.keys() {
        let lower = key.to_ascii_lowercase();
        assert_ne!(lower, "authorization");
        assert_ne!(lower, "x-api-key");
        assert_ne!(lower, "api-key");
    }

    // Verify live fencing epochs are propagated to the broker for dispatch-time revalidation.
    assert_eq!(req.lease_epoch, LeaseEpoch::new(9));
    assert_eq!(req.policy_epoch, PolicyEpoch::new(4));
    assert_eq!(req.capability_epoch, CapabilityEpoch::new(3));
}

// ============================================================================
// TEST 6: Manifest Validation, ProjectionConstraints, Refusal & Error Handling
// ============================================================================

#[tokio::test]
async fn test_6_manifest_projection_constraints_refusal_and_edge_cases() {
    // 6A: Validate oms-module.toml strictly against oms_contracts::ModuleManifest.
    let manifest_str = include_str!("../oms-module.toml");
    let manifest =
        ModuleManifest::from_toml_str(manifest_str).expect("oms-module.toml must be valid");
    assert_eq!(
        manifest.module_id,
        ModuleId::new(PROVIDER_MODULE_ID).unwrap()
    );
    assert_eq!(
        manifest.module_package_version,
        semver::Version::new(0, 1, 0)
    );
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);
    assert_eq!(manifest.interfaces[0].slot, ContractSlot::Provider);
    assert!(
        manifest.interfaces[0]
            .version_range
            .matches(&semver::Version::new(0, 1, 0))
    );

    let has_network_connect = manifest.interfaces[0]
        .capabilities
        .iter()
        .any(|capability| {
            matches!(
                capability,
                CapabilitySpec::NetworkConnect {
                    origin,
                    protocol: NetworkProtocol::Https,
                    redirect_policy: RedirectPolicy::DenyAll,
                } if origin == "https://api.openai.com"
            )
        });
    let has_secret_use = manifest.interfaces[0]
        .capabilities
        .iter()
        .any(|capability| {
            matches!(
                capability,
                CapabilitySpec::SecretUse {
                    destination_origin,
                    ..
                } if destination_origin == "https://api.openai.com"
            )
        });
    assert!(has_network_connect, "manifest must require NetworkConnect");
    assert!(has_secret_use, "manifest must require SecretUse");

    // Verify TOML roundtrip.
    let serialized = manifest.to_toml_string().unwrap();
    let reparsed = ModuleManifest::from_toml_str(&serialized).unwrap();
    assert_eq!(manifest, reparsed);

    // 6B: Validate projection_constraints preserves atomic (tool_call, tool_result) groups
    //     and warm prefix boundaries.
    let broker = Arc::new(MockHttpBroker::new(vec![]));
    let provider = OpenAiResponsesProvider::new(default_config(), broker).unwrap();

    let sys_msg = msg(
        1,
        None,
        1,
        MessageRole::System,
        vec![ContentBlock::Text {
            text: "System prompt".to_owned(),
        }],
    );
    let user_msg = msg(
        2,
        Some(1),
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Run tool".to_owned(),
        }],
    );
    let asst_tool_msg = msg(
        3,
        Some(2),
        1,
        MessageRole::Assistant,
        vec![ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: LogicalCallId::new(1),
            provider_call_id: Some(ProviderCallId::new("call_atomic_1").unwrap()),
            provider_item_id: Some(ProviderItemId::new("fc_atomic_1").unwrap()),
            execution_owner: ExecutionOwner::Host,
            tool_name: "read_file".to_owned(),
            arguments_json: json!({"path": "a.rs"}),
        })],
    );
    let tool_res_msg = msg(
        4,
        Some(3),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: LogicalCallId::new(1),
            provider_call_id: Some(ProviderCallId::new("call_atomic_1").unwrap()),
            provider_item_id: Some(ProviderItemId::new("fc_atomic_1").unwrap()),
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::OutcomeUnknown {
                reason: "process crashed after MayHaveDispatched".to_owned(),
                last_observed_state: EffectLifecycleState::DispatchCommitted,
            },
        })],
    );
    let follow_up_msg = msg(
        5,
        Some(4),
        3,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Continue".to_owned(),
        }],
    );

    let plan = base_plan(
        3,
        vec![
            sys_msg,
            user_msg,
            asst_tool_msg,
            tool_res_msg,
            follow_up_msg,
        ],
        vec![sample_read_file_tool()],
    );
    let constraints = provider.projection_constraints(&plan).await.unwrap();
    assert_eq!(constraints.atomic_exchange_groups, vec![vec![3, 4]]);
    assert!(constraints.warm_prefix_boundaries.contains(&0)); // after System message
    assert!(constraints.warm_prefix_boundaries.contains(&3)); // after atomic group [3, 4]
    assert!(constraints.estimated_input_cost > 0);

    // 6C: Refusal diagnostics NEVER enter canonical assistant_content as ordinary text.
    let refusal_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_refusal\",\"status\":\"in_progress\"}}\n\n",
        "event: response.refusal.delta\n",
        "data: {\"type\":\"response.refusal.delta\",\"delta\":\"Cannot comply with policy violation.\"}\n\n",
        "event: response.refusal.done\n",
        "data: {\"type\":\"response.refusal.done\",\"refusal\":\"Cannot comply with policy violation.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_refusal\",\"status\":\"completed\"}}\n\n"
    );
    let broker_ref = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(refusal_sse))]));
    let provider_ref = OpenAiResponsesProvider::new(default_config(), broker_ref).unwrap();
    let (tx_ref, rx_ref) = mpsc::channel(16);
    let res_ref = provider_ref
        .stream_turn(plan.clone(), tx_ref)
        .await
        .unwrap();
    let ev_ref = drain_events(rx_ref).await;
    assert_eq!(res_ref.finish_reason, ProviderFinishReason::Refusal);
    assert!(
        res_ref.assistant_content.is_empty(),
        "refusal diagnostic MUST NOT enter canonical assistant_content"
    );
    assert!(ev_ref.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { message, .. } if message.contains("policy violation")
    )));

    // 6D: SSE `response.failed` and `error` events return typed ProviderResponseFailed error.
    let failed_sse = concat!(
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_fail\",\"status\":\"failed\",\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"Too many requests\"}}}\n\n"
    );
    let broker_fail = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(failed_sse))]));
    let provider_fail = OpenAiResponsesProvider::new(default_config(), broker_fail).unwrap();
    let (tx_f, _rx_f) = mpsc::channel(16);
    let fail_err = provider_fail
        .stream_turn_typed(plan, tx_f)
        .await
        .expect_err("response.failed must return Err");
    assert!(matches!(
        fail_err,
        OpenAiError::ProviderResponseFailed {
            code: Some(ref code),
            ..
        } if code == "rate_limit_exceeded"
    ));

    // 6E: Embedded InjectionReceipt in CanonicalMessage is never duplicated when also
    //     listed in plan.rendered_contributions.
    let dup_blob = BlobRef::new("blob:sha256:embedded-mem").unwrap();
    let dup_receipt = InjectionReceipt {
        injection_id: "inj-embedded-1".to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"oms-memory-local"),
        config_digest: ContentDigest::sha256_of(b"cfg"),
        renderer_version: semver::Version::new(0, 1, 0),
        placement: PromptRegion::SessionStartMemory,
        ordering_key: "0001".to_owned(),
        rendered_content_ref: dup_blob.clone(),
        rendered_content_digest: ContentDigest::sha256_of(b"Already embedded memory"),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: DeliveryState::CanonicallyAdopted,
        delivered_at_unix_ms: Some(1_700_000_000_000),
    };
    let mut embedded_msg = msg(
        1,
        None,
        1,
        MessageRole::Developer,
        vec![ContentBlock::Text {
            text: "Already embedded memory".to_owned(),
        }],
    );
    embedded_msg.injection_receipts.push(dup_receipt.clone());
    let mut plan_dedup = base_plan(
        1,
        vec![
            embedded_msg,
            msg(
                2,
                Some(1),
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Hello".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    plan_dedup.rendered_contributions = vec![dup_receipt];
    let mut resolver = InMemoryContributionResolver::new();
    resolver.insert(dup_blob, "Already embedded memory");
    let encoded_dedup = encode_responses_request_with_options(
        &default_config(),
        &plan_dedup,
        &EncodeOptions::new(1_700_000_000_100).with_contribution_resolver(&resolver),
    )
    .unwrap();
    let serialized_dedup = serde_json::to_string(&encoded_dedup.body).unwrap();
    assert_eq!(
        serialized_dedup.matches("Already embedded memory").count(),
        1,
        "embedded InjectionReceipt must appear exactly once"
    );

    // 6F: HTTP non-2xx error from broker returns structured OpenAiError::HttpStatus.
    let err_broker = Arc::new(MockHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 429,
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&json!({
            "error": {
                "code": "rate_limit_exceeded",
                "message": "Rate limit reached"
            }
        }))
        .unwrap(),
        final_url: DEFAULT_OPENAI_RESPONSES_ENDPOINT.to_owned(),
        redirect_count: 0,
    })]));
    let err_provider = OpenAiResponsesProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        err_broker,
    )
    .unwrap();
    let (tx_http, _rx_http) = mpsc::channel(8);
    let http_err = err_provider
        .stream_turn_typed(plan_dedup, tx_http)
        .await
        .expect_err("HTTP 429 must fail");
    assert!(matches!(
        http_err,
        OpenAiError::HttpStatus {
            status: 429,
            provider_code: Some(ref code),
            ..
        } if code == "rate_limit_exceeded"
    ));

    // 6G: SameOriginOnly redirect policy is also accepted by config validation.
    let same_origin_cfg = default_config().with_redirect_policy(RedirectPolicy::SameOriginOnly);
    assert!(same_origin_cfg.validate().is_ok());
}

// ============================================================================
// TEST 7: Refusal & `content_filter` Suppress Tool Calls in Responses API
// ============================================================================

#[tokio::test]
async fn test_7_responses_refusal_and_content_filter_suppress_tool_calls() {
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Attempt sensitive tool call".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    // 7A: SSE turn containing BOTH a valid host `function_call` AND a refusal!
    let refusal_with_tool_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_ref\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_ref_1\",\"type\":\"function_call\",\"call_id\":\"call_ref_1\",\"name\":\"read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_ref_1\",\"delta\":\"{\\\"path\\\":\\\"/etc/shadow\\\"}\"}\n\n",
        "event: response.refusal.delta\n",
        "data: {\"type\":\"response.refusal.delta\",\"delta\":\"Refused due to safety policy.\"}\n\n",
        "event: response.refusal.done\n",
        "data: {\"type\":\"response.refusal.done\",\"refusal\":\"Refused due to safety policy.\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ref\",\"status\":\"completed\",\"output\":[{\"id\":\"fc_ref_1\",\"type\":\"function_call\",\"call_id\":\"call_ref_1\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/shadow\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":8}}}\n\n"
    );

    // 7B: SSE turn ending with `incomplete_details.reason == "content_filter"` alongside a tool call!
    let content_filter_with_tool_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_cf\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_cf_1\",\"type\":\"function_call\",\"call_id\":\"call_cf_1\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"secret.txt\\\"}\"}}\n\n",
        "event: response.incomplete\n",
        "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_cf\",\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"content_filter\"},\"output\":[{\"id\":\"fc_cf_1\",\"type\":\"function_call\",\"call_id\":\"call_cf_1\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"secret.txt\\\"}\"}],\"usage\":{\"input_tokens\":12,\"output_tokens\":5}}}\n\n"
    );

    // 7C: Non-streaming JSON body containing BOTH a message refusal AND a function_call.
    let refusal_with_tool_json = Ok(json_ok(&json!({
        "id": "resp_json",
        "status": "completed",
        "output": [
            {
                "id": "msg_ref_j",
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "refusal", "refusal": "Policy block in JSON body." }]
            },
            {
                "id": "fc_ref_j",
                "type": "function_call",
                "call_id": "call_ref_json_1",
                "name": "read_file",
                "arguments": "{\"path\":\"secret.txt\"}"
            }
        ],
        "usage": { "input_tokens": 9, "output_tokens": 4 }
    })));

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(refusal_with_tool_sse)),
        Ok(sse_ok(content_filter_with_tool_sse)),
        refusal_with_tool_json,
    ]));
    let provider = OpenAiResponsesProvider::new(default_config(), broker).unwrap();

    // Assert 7A: Refusal suppresses tool calls
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan.clone(), tx1).await.unwrap();
    let ev1 = drain_events(rx1).await;
    assert_eq!(res1.finish_reason, ProviderFinishReason::Refusal);
    assert!(
        res1.tool_calls.is_empty(),
        "refused turn MUST clear tool_calls"
    );
    assert_eq!(res1.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(res1.replay_attachments, [] as [ReplayAttachment; 0]);
    assert!(res1.continuation.is_none());
    assert!(
        !ev1.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_))),
        "refused turn MUST NOT emit ToolCallProposed"
    );
    assert!(ev1.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { message, .. } if message.contains("safety policy")
    )));

    // Assert 7B: content_filter suppresses tool calls
    let (tx2, rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn(plan.clone(), tx2).await.unwrap();
    let ev2 = drain_events(rx2).await;
    assert_eq!(res2.finish_reason, ProviderFinishReason::ContentFilter);
    assert!(
        res2.tool_calls.is_empty(),
        "content_filter turn MUST clear tool_calls"
    );
    assert_eq!(res2.assistant_content, [] as [ContentBlock; 0]);
    assert!(
        !ev2.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_))),
        "content_filter turn MUST NOT emit ToolCallProposed"
    );
    assert!(ev2.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic {
            provider_code: Some(code),
            ..
        } if code == "content_filter"
    )));

    // Assert 7C: JSON refusal suppresses tool calls
    let (tx3, rx3) = mpsc::channel(32);
    let res3 = provider.stream_turn(plan, tx3).await.unwrap();
    let ev3 = drain_events(rx3).await;
    assert_eq!(res3.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(res3.tool_calls, [] as [ToolCallSpec; 0]);
    assert_eq!(res3.assistant_content, [] as [ContentBlock; 0]);
    assert!(
        !ev3.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
}

// ============================================================================
// TEST 8: HTTP Error Excerpt Credential Scrubbing
// ============================================================================

#[tokio::test]
async fn test_8_http_error_excerpt_credential_scrubbing() {
    let plan = base_plan(
        1,
        vec![msg(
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

    let json_401 = Ok(HttpBrokerResponse {
        status: 401,
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&json!({
            "error": {
                "code": "invalid_api_key",
                "message": "Incorrect API key provided: sk-proj-supersecret987654321. You can find your API key at https://platform.openai.com/account/api-keys."
            }
        }))
        .unwrap(),
        final_url: DEFAULT_OPENAI_RESPONSES_ENDPOINT.to_owned(),
        redirect_count: 0,
    });

    let raw_403 = Ok(HttpBrokerResponse {
        status: 403,
        headers: BTreeMap::new(),
        body: b"Upstream rejected Authorization: Bearer eyJhbGciOi.payload.sig999, x-api-key: raw_header_secret_11, api_key=my_query_secret_22&mode=fast, AIzaSyGoogleLeakKey333, task-123".to_vec(),
        final_url: DEFAULT_OPENAI_RESPONSES_ENDPOINT.to_owned(),
        redirect_count: 0,
    });

    let broker = Arc::new(MockHttpBroker::new(vec![json_401, raw_403]));
    let provider = OpenAiResponsesProvider::new(default_config(), broker).unwrap();

    // 8A: JSON 401 with OpenAI "Incorrect API key provided: sk-..."
    let (tx1, _rx1) = mpsc::channel(8);
    let err1 = provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("HTTP 401 must fail");
    match err1 {
        OpenAiError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
            retryable,
            retry_after,
        } => {
            assert_eq!(status, 401);
            assert!(!retryable);
            assert_eq!(retry_after, None);
            assert_eq!(provider_code.as_deref(), Some("invalid_api_key"));
            assert!(!body_excerpt.contains("sk-proj"));
            assert!(!body_excerpt.contains("supersecret987654321"));
            assert!(body_excerpt.contains("Incorrect API key provided: [REDACTED]."));
            assert!(body_excerpt.contains("You can find your API key"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // 8B: Raw 403 containing Bearer, x-api-key, api_key=, AIza tokens
    let (tx2, _rx2) = mpsc::channel(8);
    let err2 = provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("HTTP 403 must fail");
    match err2 {
        OpenAiError::HttpStatus {
            status,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 403);
            assert!(!body_excerpt.contains("eyJhbGciOi"));
            assert!(!body_excerpt.contains("sig999"));
            assert!(!body_excerpt.contains("raw_header_secret_11"));
            assert!(!body_excerpt.contains("my_query_secret_22"));
            assert!(!body_excerpt.contains("AIzaSyGoogleLeakKey333"));
            assert!(body_excerpt.contains("Bearer [REDACTED]"));
            assert!(body_excerpt.contains("x-api-key: [REDACTED]"));
            assert!(body_excerpt.contains("api_key=[REDACTED]&mode=fast"));
            assert!(body_excerpt.contains("task-123"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }
}

// ============================================================================
// TEST 9: `output_item.added` (`id: None`) + `response.completed` (`id: Some("fc_1")`)
// ============================================================================

#[tokio::test]
async fn test_9_responses_output_item_added_none_id_merges_with_completed_id() {
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: default_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_000_000_000,
        continuation_policy: ContinuationPolicy::Enabled {
            ttl_ms: Some(60_000),
        },
    };

    // 9A: `output_item.added` omits `id`, then `response.completed` supplies `id: "fc_1"`
    //     for the same `(function_call, call_id)`. Must merge into 1 call with ZERO false DuplicateCallId!
    let merge_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_merge_01\",\"status\":\"in_progress\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_merge_01\",\"name\":\"read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_merge_01\",\"status\":\"completed\",\"output\":[{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_merge_01\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}],\"usage\":{\"input_tokens\":14,\"output_tokens\":7}}}\n\n"
    );

    let alloc = LogicalCallIdAllocator::default();
    let (tx1, rx1) = mpsc::channel(32);
    let res1 = parse_responses_stream(merge_sse.as_bytes(), &ctx, &alloc, &tx1)
        .await
        .expect(
            "output_item.added (id: None) + response.completed (id: Some(fc_1)) MUST merge cleanly",
        );
    drop(tx1);
    let _ = drain_events(rx1).await;

    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.tool_calls.len(), 1);
    assert_eq!(res1.tool_calls[0].logical_call_id, LogicalCallId::new(1));
    assert_eq!(
        res1.tool_calls[0].provider_call_id,
        Some(ProviderCallId::new("call_merge_01").unwrap())
    );
    assert_eq!(
        res1.tool_calls[0].provider_item_id,
        Some(ProviderItemId::new("fc_1").unwrap())
    );
    assert_eq!(
        res1.tool_calls[0].arguments_json,
        json!({"path": "src/lib.rs"})
    );

    // 9B: Genuine duplicate `call_id` with `id: None` during streaming MUST STILL fail closed!
    let genuine_dup_sse = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_dup_none\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_dup_none\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_dup_02\",\"status\":\"completed\",\"output\":[{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_dup_none\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"},{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_dup_none\",\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}]}}\n\n"
    );
    let (tx2, _rx2) = mpsc::channel(32);
    let err2 = parse_responses_stream(genuine_dup_sse.as_bytes(), &ctx, &alloc, &tx2)
        .await
        .expect_err("genuine duplicate call_id must still fail closed");
    assert!(matches!(
        err2,
        OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            ..
        }
    ));

    // 9C: Non-streaming JSON body with two `id: None` function_calls sharing `call_id` MUST STILL fail closed!
    let dup_body = serde_json::to_vec(&json!({
        "id": "resp_dup_body",
        "status": "completed",
        "output": [
            { "type": "function_call", "call_id": "call_dup_body", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" },
            { "type": "function_call", "call_id": "call_dup_body", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}" }
        ]
    }))
    .unwrap();
    let (tx3, _rx3) = mpsc::channel(32);
    let err3 = parse_responses_body(&dup_body, &ctx, &alloc, &tx3)
        .await
        .expect_err("non-streaming duplicate call_id without item_id must fail closed");
    assert!(matches!(
        err3,
        OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            ..
        }
    ));
}

#[tokio::test]
async fn test_9b_hosted_tool_streamed_without_id_is_stored_once() {
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: default_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_000_000_000,
        continuation_policy: ContinuationPolicy::Enabled {
            ttl_ms: Some(60_000),
        },
    };
    let added = json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": { "type": "web_search_call", "status": "in_progress" }
    });
    for (item, expected_calls) in [
        (
            json!({ "type": "web_search_call", "status": "completed", "id": "ws_1" }),
            1,
        ),
        (
            json!({ "type": "web_search_call", "status": "completed" }),
            1,
        ),
        // A different hosted tool at the same position is a separate call.
        (json!({ "type": "file_search_call", "id": "fs_1" }), 2),
    ] {
        let completed = json!({
            "type": "response.completed",
            "response": { "id": "resp_1", "status": "completed", "output": [item] }
        });
        let sse = format!("data: {added}\n\ndata: {completed}\n\n");
        let (tx, _rx) = mpsc::channel(32);
        let result = parse_responses_stream(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            &tx,
        )
        .await
        .unwrap();
        assert_eq!(result.tool_calls.len(), expected_calls);
        let last = result.tool_calls.last().unwrap();
        assert_eq!(last.arguments_json, item);
        assert_eq!(
            last.provider_item_id.as_ref().map(ProviderItemId::as_str),
            item.get("id").and_then(Value::as_str)
        );
    }
}

#[tokio::test]
async fn test_9c_in_band_errors_are_scrubbed_and_bounded() {
    let error = json!({
        "code": format!("bad sk-in-code {}", "c ".repeat(200)),
        "message": format!("bad sk-in-message {}", "m ".repeat(600))
    });
    let failed = json!({ "type": "response.failed", "response": { "error": error } });
    let event = json!({ "type": "error", "error": error });
    for body in [
        sse_ok(&format!("data: {failed}\n\n")),
        sse_ok(&format!("data: {event}\n\n")),
        json_ok(&json!({ "error": error })),
    ] {
        let broker = Arc::new(MockHttpBroker::new(vec![Ok(body)]));
        let provider = OpenAiResponsesProvider::new(default_config(), broker).unwrap();
        let plan = base_plan(
            1,
            vec![msg(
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
        match provider.stream_turn_typed(plan, tx).await.unwrap_err() {
            OpenAiError::ProviderResponseFailed { code, message } => {
                let code = code.unwrap();
                assert!(code.starts_with("bad [REDACTED] c"), "{code}");
                assert!(code.len() <= 131, "{}", code.len());
                assert!(message.starts_with("bad [REDACTED] m"), "{message}");
                assert!(message.len() <= 515, "{}", message.len());
            }
            other => panic!("expected ProviderResponseFailed, got {other:?}"),
        }
    }
}

// ============================================================================
// TEST 10: Bounded Lazy SSE Line & Body Limits (Responses API)
// ============================================================================

#[tokio::test]
async fn test_10_responses_sse_bounds_and_lazy_line_parsing() {
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: default_config().compatibility_key(),
        delivered_injection_ids: BTreeSet::new(),
        now_unix_ms: 1_700_000_000_000,
        continuation_policy: ContinuationPolicy::Disabled,
    };
    let alloc = LogicalCallIdAllocator::default();

    // 10A: Oversize single SSE line (> MAX_SSE_LINE_BYTES) rejected fail-closed.
    let mut oversize_line = String::with_capacity(MAX_SSE_LINE_BYTES + 64);
    oversize_line.push_str("data: ");
    oversize_line.extend(std::iter::repeat_n('x', MAX_SSE_LINE_BYTES + 1));
    oversize_line.push_str("\n\n");
    let (tx1, _rx1) = mpsc::channel(8);
    let err_line = parse_responses_stream(oversize_line.as_bytes(), &ctx, &alloc, &tx1)
        .await
        .expect_err("oversize SSE line must be rejected");
    assert!(
        matches!(err_line, OpenAiError::MalformedResponse(ref message) if message.contains("line length"))
    );

    // 10B: Oversize SSE body (> MAX_SSE_BODY_BYTES) rejected immediately before UTF-8 scanning.
    let oversize_body = vec![b':'; MAX_SSE_BODY_BYTES + 1];
    let (tx2, _rx2) = mpsc::channel(8);
    let err_body = parse_responses_stream(&oversize_body, &ctx, &alloc, &tx2)
        .await
        .expect_err("oversize SSE body must be rejected");
    assert!(
        matches!(err_body, OpenAiError::MalformedResponse(ref message) if message.contains("body length"))
    );

    // 10C: Mixed CRLF, LF, and bare CR line endings parse cleanly via lazy line iteration.
    let mixed_eol_sse = concat!(
        "event: response.created\r\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_eol\",\"status\":\"in_progress\"}}\r\n\r\n",
        "event: response.output_text.delta\r",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Hello EOL\"}\r\r",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_eol\",\"status\":\"completed\"}}\n\n"
    );
    let (tx3, _rx3) = mpsc::channel(16);
    let res = parse_responses_stream(mixed_eol_sse.as_bytes(), &ctx, &alloc, &tx3)
        .await
        .expect("mixed CRLF/LF/CR SSE stream must parse lazily");
    assert_eq!(res.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res.assistant_content,
        vec![ContentBlock::Text {
            text: "Hello EOL".to_owned(),
        }]
    );
}

// ============================================================================
// TEST 11: OpenAI Responses `reasoning.effort` Wire Serialization
// ============================================================================

#[tokio::test]
async fn test_11_responses_reasoning_effort_serialization_and_omission() {
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Analyze invariants.".to_owned(),
            }],
        )],
        Vec::new(),
    );

    // 11A: Default (`None`) omits `"reasoning"`.
    let cfg_none = default_config();
    assert_eq!(cfg_none.reasoning_effort, None);
    let enc_none = encode_responses_request(&cfg_none, &plan, 1_700_000_000_000).unwrap();
    assert!(
        enc_none.body.get("reasoning").is_none(),
        "reasoning must be omitted when reasoning_effort is None"
    );

    // 11B: `"off"`, `"none"`, `"disabled"`, and empty string omit `"reasoning"`.
    for disabled in ["off", "OFF", "none", "None", "disabled", "  "] {
        let cfg_off = default_config().with_reasoning_effort(disabled);
        let enc_off = encode_responses_request(&cfg_off, &plan, 1_700_000_000_000).unwrap();
        assert!(
            enc_off.body.get("reasoning").is_none(),
            "reasoning must be omitted for disabled effort `{disabled}`"
        );
    }

    // 11C: All normalized levels serialize `"reasoning": { "effort": ... }`.
    for (input, expected) in [
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        (" HIGH ", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
    ] {
        let cfg = default_config().with_reasoning_effort(input);
        let enc = encode_responses_request(&cfg, &plan, 1_700_000_000_000).unwrap();
        assert_eq!(
            enc.body["reasoning"],
            json!({ "effort": expected }),
            "expected reasoning.effort = `{expected}` for input `{input}`"
        );
    }

    // 11D: Changing reasoning_effort changes projection digest (clean continuation invalidation).
    let digest_none = compute_projection_digest(&cfg_none, &plan, &[1]);
    let cfg_high = default_config().with_reasoning_effort("high");
    let digest_high = compute_projection_digest(&cfg_high, &plan, &[1]);
    assert_ne!(
        digest_none, digest_high,
        "changing reasoning_effort must alter projection digest"
    );

    // 11E: Serde roundtrip of OpenAiResponsesConfig preserves reasoning_effort and skips None.
    let serialized_none = serde_json::to_string(&cfg_none).unwrap();
    assert!(!serialized_none.contains("reasoning_effort"));
    let serialized_high = serde_json::to_string(&cfg_high).unwrap();
    assert!(serialized_high.contains("\"reasoning_effort\":\"high\""));
    let roundtrip: OpenAiResponsesConfig = serde_json::from_str(&serialized_high).unwrap();
    assert_eq!(roundtrip, cfg_high);

    // 11F: End-to-end wire check through OpenAiResponsesProvider::stream_turn.
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(json_ok(&json!({
        "id": "resp_wire_1",
        "status": "completed",
        "output": [{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "Done." }]
        }],
        "usage": { "input_tokens": 12, "output_tokens": 4 }
    })))]));
    let provider = OpenAiResponsesProvider::new(cfg_high, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let _ = provider.stream_turn(plan, tx).await.unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let wire_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(wire_body["reasoning"], json!({ "effort": "high" }));
}
