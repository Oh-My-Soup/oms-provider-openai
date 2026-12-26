//! Streaming, continuation fallback and replay of encrypted reasoning
//! (RFC-0001 §4.4 Slots 1 and 2, Scenario 12).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    ContentBlock, ContentDigest, Continuation, DeliveryState, ExecutionContextScope,
    ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LogicalCallId,
    MessageRole, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult, ReplayMode, RunId,
    SecretHandleId, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_openai::{
    DEFAULT_OPENAI_RESPONSES_ENDPOINT, EncodeOptions, FixedClock, InMemoryContributionResolver,
    InMemoryReplayPayloadStore, OpenAiChatCompletionsConfig, OpenAiChatCompletionsProvider,
    OpenAiError, OpenAiResponsesConfig, OpenAiResponsesProvider, ReplayPayloadStore,
    RequestReplayStrategy, ResponsesCompactionOptions, RetryPolicy, compute_projection_digest,
    encode_responses_compaction_request, encode_responses_request_with_options, model_family,
    parse_responses_compaction_response,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type Chunks = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

/// Broker that answers with queued responses, whose bodies arrive in chunks.
#[derive(Default)]
struct ChunkBroker {
    requests: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<(u16, Chunks)>>,
}

impl ChunkBroker {
    fn push(&self, status: u16, chunks: Chunks) {
        self.responses.lock().unwrap().push_back((status, chunks));
    }

    fn push_body(&self, status: u16, body: &str) {
        self.push(status, closed_chunks(&[body.as_bytes()]));
    }

    fn bodies(&self) -> Vec<Value> {
        self.raw_bodies()
            .iter()
            .map(|body| serde_json::from_str(body).unwrap())
            .collect()
    }

    fn raw_bodies(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| String::from_utf8(request.body.clone()).unwrap())
            .collect()
    }
}

#[async_trait]
impl HttpCredentialBroker for ChunkBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "the provider must stream the response".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.requests.lock().unwrap().push(req);
        let (status, chunks) = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("a queued response");
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn closed_chunks(parts: &[&[u8]]) -> Chunks {
    let (sender, receiver) = mpsc::channel(parts.len().max(1));
    for part in parts {
        sender.try_send(Ok(part.to_vec())).unwrap();
    }
    receiver
}

fn frame(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

/// The spaces, the escape and the field order must survive the round trip.
const REASONING_ITEM: &str = r#"{"type":"reasoning", "id":"rs_1","summary":[{"type":"summary_text","text":"Plan"}],"encrypted_content":"enc-\u0041"}"#;

/// Stream with encrypted reasoning, text with multi-byte characters and a tool call.
fn tool_turn_sse(response_id: &str) -> String {
    let reasoning_done = format!(
        r#"data: {{"type":"response.output_item.done","output_index":0,"item":{REASONING_ITEM}}}"#
    );
    [
        frame(&json!({"type": "response.created", "response": {"id": response_id}})),
        // The content in this event is not complete yet.
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}
        })),
        format!("{reasoning_done}\r\n\r\n"),
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 1, "delta": "Straße 🦀"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 2,
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {"id": response_id, "status": "completed", "usage": {"input_tokens": 3}}
        })),
    ]
    .concat()
}

fn text_turn_sse(response_id: &str) -> String {
    let delta = json!({"type": "response.output_text.delta", "output_index": 0, "delta": "Done"});
    let completed = json!({
        "type": "response.completed", "response": {"id": response_id, "status": "completed"}
    });
    frame(&delta) + &frame(&completed)
}

fn config() -> OpenAiResponsesConfig {
    OpenAiResponsesConfig::new(
        DEFAULT_OPENAI_RESPONSES_ENDPOINT,
        "gpt-5.4",
        ProviderAccountAffinity::new("account-a").unwrap(),
        SecretHandleId::new("key").unwrap(),
    )
    .with_reasoning_effort("high")
}

fn provider(config: OpenAiResponsesConfig, broker: &Arc<ChunkBroker>) -> OpenAiResponsesProvider {
    let broker: Arc<dyn HttpCredentialBroker> = broker.clone();
    OpenAiResponsesProvider::new(config, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_000)))
}

fn message(
    entry_id: u64,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: entry_id,
        injection_receipts: Vec::new(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("workspace").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn first_plan() -> ProviderRequestPlan {
    plan(
        1,
        vec![message(1, 1, MessageRole::User, vec![text("Read a.rs")])],
    )
}

fn tool_result(call: &ToolCallSpec) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: call.logical_call_id,
        provider_call_id: call.provider_call_id.clone(),
        provider_item_id: None,
        tool_name: call.tool_name.clone(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text("fn main() {}"),
        },
    })
}

/// The request after a tool turn, with the state that the turn returned.
fn second_plan(first: &ProviderTurnResult) -> ProviderRequestPlan {
    let mut messages = first_plan().messages;
    messages.push(message(
        2,
        1,
        MessageRole::Assistant,
        first.assistant_content.clone(),
    ));
    messages.push(message(
        3,
        1,
        MessageRole::Tool,
        vec![tool_result(&first.tool_calls[0])],
    ));
    let mut second = plan(2, messages);
    second.replay_attachments = first.replay_attachments.clone();
    second.continuation = first.continuation.clone();
    second
}

async fn run(
    provider: &OpenAiResponsesProvider,
    plan: ProviderRequestPlan,
) -> (Result<ProviderTurnResult, OpenAiError>, Vec<ProviderEvent>) {
    let (sender, receiver) = mpsc::channel(64);
    let result = provider.stream_turn_typed(plan, sender).await;
    (result, drain(receiver))
}

/// Take the events that arrived. The time of the acknowledgement is set to 0, because it differs
/// between runs.
fn drain(mut receiver: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => {
                ProviderEvent::RequestAcknowledged {
                    response_id,
                    acknowledged_at_unix_ms: 0,
                }
            }
            event => event,
        })
        .collect()
}

/// Run the first turn. Its reasoning is in `store`.
async fn finish_first_turn(store: &Arc<InMemoryReplayPayloadStore>) -> ProviderTurnResult {
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, &tool_turn_sse("resp_1"));
    let store: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker).with_replay_store(store);
    run(&provider, first_plan()).await.0.unwrap()
}

/// `body` in two chunks for each position, and in chunks of one byte.
fn splits(body: &str) -> Vec<Chunks> {
    let bytes = body.as_bytes();
    let mut splits: Vec<Chunks> = (0..=bytes.len())
        .map(|position| {
            let (start, end) = bytes.split_at(position);
            closed_chunks(&[start, end])
        })
        .collect();
    splits.push(closed_chunks(&bytes.chunks(1).collect::<Vec<_>>()));
    splits
}

#[tokio::test]
async fn responses_events_do_not_depend_on_chunk_boundaries() {
    let body = tool_turn_sse("resp_1");
    let mut expected = None;
    for chunks in splits(&body) {
        let broker = Arc::new(ChunkBroker::default());
        broker.push(200, chunks);
        let (result, events) = run(&provider(config(), &broker), first_plan()).await;
        let actual = (result.unwrap(), events);
        assert_eq!(*expected.get_or_insert_with(|| actual.clone()), actual);
    }

    let (result, events) = expected.unwrap();
    assert_eq!(
        result.assistant_content[..2],
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: Some("enc-A".to_owned()),
            },
            text("Straße 🦀"),
        ]
    );
    assert_eq!(result.tool_calls.len(), 1);
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Straße 🦀".to_owned()
    }));
}

#[tokio::test]
async fn chat_events_do_not_depend_on_chunk_boundaries() {
    let chunk = |delta: Value| frame(&json!({"id": "chat_1", "choices": [{"delta": delta}]}));
    let body = [
        chunk(json!({"content": "<think>Überlegen</think>\nStraße 🦀"})),
        chunk(json!({"tool_calls": [{
            "index": 0, "id": "call_1",
            "function": {"name": "read_file", "arguments": "{\"path\":"}
        }]})),
        chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"a.rs\"}"}}]})),
        frame(&json!({
            "id": "chat_1",
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}]
        })),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();

    let mut expected = None;
    for chunks in splits(&body) {
        let broker = Arc::new(ChunkBroker::default());
        broker.push(200, chunks);
        let provider = chat_provider(&broker);
        let (sender, receiver) = mpsc::channel(64);
        let result = provider.stream_turn_typed(first_plan(), sender).await;
        let actual = (result.unwrap(), drain(receiver));
        assert_eq!(*expected.get_or_insert_with(|| actual.clone()), actual);
    }

    let (result, _) = expected.unwrap();
    assert!(result.assistant_content.contains(&text("Straße 🦀")));
    assert_eq!(result.tool_calls[0].arguments_json, json!({"path": "a.rs"}));
}

fn chat_provider(broker: &Arc<ChunkBroker>) -> OpenAiChatCompletionsProvider {
    let config = OpenAiChatCompletionsConfig::new(
        "https://llm.example.com/v1",
        "gpt-5.4",
        ProviderAccountAffinity::new("account-a").unwrap(),
        SecretHandleId::new("key").unwrap(),
    )
    .with_instructions_override("Be brief.");
    let broker: Arc<dyn HttpCredentialBroker> = broker.clone();
    OpenAiChatCompletionsProvider::new(config, broker).unwrap()
}

#[tokio::test]
async fn text_is_sent_before_the_response_ends() {
    let responses_text = frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "delta": "Hello"
    }));
    let responses_end = frame(&json!({
        "type": "response.completed", "response": {"id": "resp_1", "status": "completed"}
    }));
    let chat_text = frame(&json!({"id": "chat_1", "choices": [{"delta": {"content": "Hello"}}]}));

    for (is_chat, start, end) in [
        (false, responses_text, responses_end),
        (
            true,
            chat_text,
            chat_frame(&json!({}), Some("stop")) + "data: [DONE]\n\n",
        ),
    ] {
        let broker = Arc::new(ChunkBroker::default());
        let (chunk_sender, chunks) = mpsc::channel(1);
        broker.push(200, chunks);
        let (event_sender, mut events) = mpsc::channel(64);
        let turn = tokio::spawn(async move {
            if is_chat {
                let provider = chat_provider(&broker);
                provider.stream_turn_typed(first_plan(), event_sender).await
            } else {
                let provider = provider(config(), &broker);
                provider.stream_turn_typed(first_plan(), event_sender).await
            }
        });

        chunk_sender.send(Ok(start.into_bytes())).await.unwrap();
        assert!(matches!(
            events.recv().await,
            Some(ProviderEvent::RequestAcknowledged { .. })
        ));
        assert_eq!(
            events.recv().await,
            Some(ProviderEvent::TextDelta {
                delta: "Hello".to_owned()
            })
        );

        // The connection stays open after the end of the response.
        chunk_sender.send(Ok(end.into_bytes())).await.unwrap();
        let result = turn.await.unwrap().unwrap();
        assert_eq!(result.assistant_content, [text("Hello")]);
    }
}

#[tokio::test]
async fn a_failed_transfer_is_an_error_after_the_events_that_arrived() {
    let broker = Arc::new(ChunkBroker::default());
    let (chunk_sender, chunks) = mpsc::channel(2);
    let delta = json!({"type": "response.output_text.delta", "output_index": 0, "delta": "Hel"});
    chunk_sender
        .try_send(Ok(frame(&delta).into_bytes()))
        .unwrap();
    let reset = SdkError::Internal("connection reset".to_owned());
    chunk_sender.try_send(Err(reset.clone())).unwrap();
    broker.push(200, chunks);

    let (result, events) = run(&provider(config(), &broker), first_plan()).await;
    assert_eq!(result, Err(OpenAiError::Broker(reset)));
    assert!(events.contains(&ProviderEvent::TextDelta {
        delta: "Hel".to_owned()
    }));
}

#[tokio::test]
async fn a_lost_response_falls_back_to_the_full_history_once() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let lost = json!({"error": {
        "code": "previous_response_not_found",
        "message": "Previous response with id 'resp_1' not found."
    }});
    let http_error = lost.to_string();
    let stream_error = frame(&json!({"type": "error", "error": lost["error"]}));

    for (status, rejection) in [(400, &http_error), (404, &http_error), (200, &stream_error)] {
        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(status, rejection);
        broker.push_body(200, &text_turn_sse("resp_2"));
        let result = run(&provider(config(), &broker), second_plan(&first))
            .await
            .0;
        assert_eq!(result.unwrap().response_id.as_deref(), Some("resp_2"));

        let bodies = broker.bodies();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["previous_response_id"], "resp_1");
        assert_eq!(bodies[0]["input"].as_array().unwrap().len(), 1);
        assert_eq!(bodies[1].get("previous_response_id"), None);
        let history = bodies[1]["input"].to_string();
        for once in ["Read a.rs", "\"function_call\"", "fn main() {}"] {
            assert_eq!(history.matches(once).count(), 1, "{once} in {history}");
        }
    }

    // The full history is not sent a second time, and other errors do not cause it.
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(400, &http_error);
    broker.push_body(400, &http_error);
    let provider = provider(config().with_retry_policy(RetryPolicy::no_retry()), &broker);
    assert!(run(&provider, second_plan(&first)).await.0.is_err());
    assert_eq!(broker.bodies().len(), 2);

    broker.push_body(429, r#"{"error":{"message":"Rate limit reached"}}"#);
    assert!(run(&provider, second_plan(&first)).await.0.is_err());
    assert_eq!(broker.bodies().len(), 3);
}

#[tokio::test]
async fn a_response_that_was_not_stored_is_not_continued() {
    let broker = Arc::new(ChunkBroker::default());
    let body = json!({"id": "resp_1", "status": "completed", "store": false, "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}
    ]});
    broker.push_body(200, &body.to_string());
    let result = run(&provider(config(), &broker), first_plan()).await.0;
    assert_eq!(result.unwrap().continuation, None);
}

#[tokio::test]
async fn encrypted_reasoning_is_sent_back_verbatim_after_a_restart() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let signed: Vec<_> = first
        .replay_attachments
        .iter()
        .filter(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
        .collect();
    assert_eq!(signed.len(), 1);
    for attachment in &first.replay_attachments {
        assert!(store.contains(&attachment.payload_ref));
    }

    let mut second = second_plan(&first);
    second.continuation = None;
    let sent_body = |config: OpenAiResponsesConfig, plan: ProviderRequestPlan| {
        let store: Arc<dyn ReplayPayloadStore> = store.clone();
        async move {
            let broker = Arc::new(ChunkBroker::default());
            broker.push_body(200, &text_turn_sse("resp_2"));
            let provider = provider(config, &broker).with_replay_store(store);
            run(&provider, plan).await.0.unwrap();
            broker.raw_bodies().remove(0)
        }
    };

    let body = sent_body(config(), second.clone()).await;
    assert_eq!(body.matches(REASONING_ITEM).count(), 1, "{body}");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    let kinds: Vec<&str> = parsed["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "reasoning",
            "message",
            "function_call",
            "function_call_output"
        ]
    );
    assert_eq!(parsed["include"], json!(["reasoning.encrypted_content"]));

    // A snapshot of the same model may read it. Another account, endpoint or model may not.
    let mut snapshot = second.clone();
    snapshot.model = "gpt-5.4-2026-03-05".to_owned();
    assert!(sent_body(config(), snapshot).await.contains(REASONING_ITEM));

    let mut other_account = config();
    other_account.account_affinity = ProviderAccountAffinity::new("account-b").unwrap();
    let mut other_endpoint = config();
    other_endpoint.endpoint_url = "https://proxy.example.com/v1/responses".to_owned();
    let mut other_model = second.clone();
    other_model.model = "gpt-5.4-mini".to_owned();
    for (config, plan) in [
        (other_account, second.clone()),
        (other_endpoint, second.clone()),
        (config(), other_model),
    ] {
        let body = sent_body(config, plan).await;
        assert!(!body.contains("rs_1") && !body.contains("enc-"), "{body}");
        assert!(!body.contains("Plan"), "{body}");
    }

    // A payload that was changed in the store is not sent either.
    store.store_bytes(signed[0].payload_ref.clone(), b"{}".to_vec());
    assert!(!sent_body(config(), second).await.contains("rs_1"));
}

#[tokio::test]
async fn reasoning_without_the_output_that_followed_it_is_not_sent() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let hosted_call = ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(9),
        provider_call_id: None,
        provider_item_id: None,
        execution_owner: ExecutionOwner::Provider,
        tool_name: "web_search_call".to_owned(),
        arguments_json: json!({}),
    });
    let reasoning = first.assistant_content[0].clone();

    for (content, is_sent) in [
        (vec![reasoning.clone()], false),
        (vec![reasoning.clone(), hosted_call, text("Found")], false),
        (vec![reasoning, text("Found")], true),
    ] {
        let mut messages = first_plan().messages;
        messages.push(message(2, 1, MessageRole::Assistant, content));
        messages.push(message(3, 2, MessageRole::User, vec![text("Go on")]));
        let mut next = plan(2, messages);
        next.replay_attachments = first.replay_attachments.clone();

        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(200, &text_turn_sse("resp_2"));
        let store: Arc<dyn ReplayPayloadStore> = store.clone();
        let provider = provider(config(), &broker).with_replay_store(store);
        run(&provider, next).await.0.unwrap();
        assert_eq!(broker.raw_bodies()[0].contains(REASONING_ITEM), is_sent);
    }
}

#[tokio::test]
async fn refused_reasoning_is_left_out_of_a_second_request() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let mut second = second_plan(&first);
    second.continuation = None;

    let broker = Arc::new(ChunkBroker::default());
    let shared: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker).with_replay_store(shared);
    let refused = json!({"error": {
        "code": "invalid_encrypted_content",
        "message": "The content for item rs_1 could not be verified."
    }});
    broker.push_body(400, &refused.to_string());
    broker.push_body(200, &text_turn_sse("resp_2"));
    run(&provider, second.clone()).await.0.unwrap();
    let bodies = broker.raw_bodies();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].contains(REASONING_ITEM));
    assert!(!bodies[1].contains("rs_1") && !bodies[1].contains("\"include\""));

    // The refusal was about one item, so the next request asks for reasoning again.
    broker.push_body(200, &text_turn_sse("resp_3"));
    run(&provider, second).await.0.unwrap();
    assert!(broker.raw_bodies()[2].contains("\"include\""));

    // A model without support is asked only once.
    let unsupported =
        r#"{"error":{"message":"Encrypted content is not supported with this model."}}"#;
    broker.push_body(400, unsupported);
    broker.push_body(200, &text_turn_sse("resp_4"));
    broker.push_body(200, &text_turn_sse("resp_5"));
    run(&provider, first_plan()).await.0.unwrap();
    run(&provider, first_plan()).await.0.unwrap();
    let bodies = broker.raw_bodies();
    assert_eq!(bodies.len(), 6);
    assert!(bodies[3].contains("\"include\""));
    assert!(!bodies[4].contains("\"include\"") && !bodies[5].contains("\"include\""));
}

fn receipt(id: &str, placement: PromptRegion, delivery_state: DeliveryState) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(0, 1, 0),
        placement,
        ordering_key: id.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state,
        delivered_at_unix_ms: None,
    }
}

fn resolver(receipts: &[InjectionReceipt]) -> Arc<InMemoryContributionResolver> {
    let mut resolver = InMemoryContributionResolver::new();
    for receipt in receipts {
        resolver.insert(
            receipt.rendered_content_ref.clone(),
            format!("text of {}", receipt.injection_id),
        );
    }
    Arc::new(resolver)
}

/// Texts of the input items of a request, for messages with their role.
fn input_texts(body: &Value) -> Vec<String> {
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| match item["role"].as_str() {
            Some(role) => format!("{role}: {}", item["content"][0]["text"].as_str().unwrap()),
            None => item["type"].as_str().unwrap().to_owned(),
        })
        .collect()
}

#[tokio::test]
async fn a_repeated_recall_is_sent_unless_the_continued_responses_have_it() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let adopted = |id: &str, region| receipt(id, region, DeliveryState::CanonicallyAdopted);
    let all = [
        adopted("notes", PromptRegion::SessionStartMemory),
        adopted("recall a", PromptRegion::TurnLocalRecall),
        adopted("recall x", PromptRegion::TurnLocalRecall),
    ];
    let broker = Arc::new(ChunkBroker::default());
    let shared: Arc<dyn ReplayPayloadStore> = store.clone();
    let provider = provider(config(), &broker)
        .with_replay_store(shared)
        .with_contribution_resolver(resolver(&all));

    // The full history of this run has no recall x, although an earlier run adopted it.
    broker.push_body(200, &tool_turn_sse("resp_1"));
    let mut first_request = first_plan();
    first_request.rendered_contributions = all[..2].to_vec();
    let first = run(&provider, first_request).await.0.unwrap();

    // The next request recalls x again, and the one after that repeats it.
    broker.push_body(200, &text_turn_sse("resp_2"));
    let mut second = second_plan(&first);
    second.rendered_contributions = all.to_vec();
    let result = run(&provider, second.clone()).await.0.unwrap();

    broker.push_body(200, &text_turn_sse("resp_3"));
    let mut third = second.clone();
    third.messages.push(message(
        4,
        2,
        MessageRole::Assistant,
        result.assistant_content,
    ));
    third
        .messages
        .push(message(5, 3, MessageRole::User, vec![text("Go on")]));
    third.continuation = result.continuation;
    run(&provider, third.clone()).await.0.unwrap();

    let bodies = broker.bodies();
    assert_eq!(
        input_texts(&bodies[0]),
        [
            "user: text of notes",
            "user: text of recall a",
            "user: Read a.rs"
        ]
    );
    assert_eq!(bodies[1]["previous_response_id"], "resp_1");
    assert_eq!(
        input_texts(&bodies[1]),
        ["function_call_output", "user: text of recall x"]
    );
    assert_eq!(bodies[2]["previous_response_id"], "resp_2");
    assert_eq!(input_texts(&bodies[2]), ["user: Go on"]);

    // An older version did not record what the server has, so the full history is sent. Recall
    // is next to the last user message, after the earlier exchanges.
    broker.push_body(200, &text_turn_sse("resp_4"));
    let continuation = third.continuation.as_mut().unwrap();
    continuation.delivered_injection_ids = None;
    let stored = serde_json::to_string(continuation).unwrap();
    assert_eq!(
        serde_json::from_str::<Continuation>(&stored).unwrap(),
        *continuation
    );
    run(&provider, third).await.0.unwrap();
    let body = broker.bodies().remove(3);
    assert_eq!(body.get("previous_response_id"), None);
    assert_eq!(
        input_texts(&body),
        [
            "user: text of notes",
            "user: Read a.rs",
            "reasoning",
            "assistant: Straße 🦀",
            "function_call",
            "function_call_output",
            "assistant: Done",
            "user: text of recall a",
            "user: text of recall x",
            "user: Go on",
        ]
    );
}

#[tokio::test]
async fn chat_sends_memory_in_the_user_role_and_rules_in_the_system_role() {
    let mut first = first_plan();
    first.rendered_contributions = vec![
        receipt(
            "rules",
            PromptRegion::SystemInstructions,
            DeliveryState::Frozen,
        ),
        receipt(
            "memory",
            PromptRegion::SessionStartMemory,
            DeliveryState::Frozen,
        ),
        receipt(
            "recall",
            PromptRegion::TurnLocalRecall,
            DeliveryState::Frozen,
        ),
    ];
    first.messages.insert(
        0,
        message(9, 9, MessageRole::Assistant, vec![text("Earlier")]),
    );
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, r#"{"choices":[{"message":{"content":"Hi"}}]}"#);
    let provider =
        chat_provider(&broker).with_contribution_resolver(resolver(&first.rendered_contributions));
    let (sender, _receiver) = mpsc::channel(64);
    provider.stream_turn_typed(first, sender).await.unwrap();

    let messages = broker.bodies()[0]["messages"].clone();
    assert_eq!(messages[0]["role"], "system");
    let system_text = messages[0]["content"].as_str().unwrap();
    assert!(system_text.contains("text of rules") && !system_text.contains("text of memory"));
    assert_eq!(
        messages[1],
        json!({"role": "user", "content": "text of memory"})
    );
    assert_eq!(messages[2]["content"], "Earlier");
    assert_eq!(messages[3]["content"], "text of recall");
    assert_eq!(messages[4]["content"], "Read a.rs");
}

#[tokio::test]
async fn a_missing_contribution_text_stops_the_request() {
    let mut first = first_plan();
    first.rendered_contributions = vec![receipt(
        "lost",
        PromptRegion::TurnLocalRecall,
        DeliveryState::Frozen,
    )];
    let broker = Arc::new(ChunkBroker::default());
    let provider = provider(config(), &broker).with_contribution_resolver(resolver(&[]));
    let error = run(&provider, first).await.0.unwrap_err();
    assert!(matches!(error, OpenAiError::UnresolvedContribution(_)));
    assert_eq!(broker.bodies(), [] as [Value; 0]);
}

#[tokio::test]
async fn history_of_a_provider_without_call_ids_gets_derived_ids() {
    // Older versions stored an ID of their own for calls of Ollama.
    for stored_id in [None, Some("ollama-call-1")] {
        let call = ToolCallSpec {
            logical_call_id: LogicalCallId::new(7),
            provider_call_id: stored_id.map(|id| ProviderCallId::new(id).unwrap()),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: "read_file".to_owned(),
            arguments_json: json!({"path": "a.rs"}),
        };
        let mut messages = first_plan().messages;
        messages.push(message(
            2,
            1,
            MessageRole::Assistant,
            vec![ContentBlock::ToolCall(call.clone())],
        ));
        messages.push(message(3, 1, MessageRole::Tool, vec![tool_result(&call)]));

        let broker = Arc::new(ChunkBroker::default());
        broker.push_body(200, &text_turn_sse("resp_1"));
        broker.push_body(200, r#"{"choices":[{"message":{"content":"Hi"}}]}"#);
        let responses = provider(config(), &broker);
        run(&responses, plan(2, messages.clone())).await.0.unwrap();
        let (sender, _receiver) = mpsc::channel(64);
        chat_provider(&broker)
            .stream_turn_typed(plan(2, messages), sender)
            .await
            .unwrap();

        let bodies = broker.bodies();
        assert_eq!(bodies[0]["input"][1]["call_id"], "oms_call_7");
        assert_eq!(bodies[0]["input"][2]["call_id"], "oms_call_7");
        let chat = &bodies[1]["messages"];
        assert_eq!(chat[2]["tool_calls"][0]["id"], "oms_call_7");
        assert_eq!(chat[3]["tool_call_id"], "oms_call_7");
    }
}

#[tokio::test]
async fn stored_reasoning_does_not_keep_the_history_from_compaction() {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let first = finish_first_turn(&store).await;
    let with_attachments = second_plan(&first);
    let mut without_attachments = with_attachments.clone();
    without_attachments.replay_attachments.clear();

    let provider = provider(config(), &Arc::new(ChunkBroker::default()));
    assert_eq!(
        provider.compute_projection_constraints(&with_attachments),
        provider.compute_projection_constraints(&without_attachments)
    );
}

#[test]
fn the_model_family_is_the_name_without_a_snapshot_date() {
    for (model, family) in [
        ("gpt-5.4", "gpt-5.4"),
        (" GPT-5.4-2026-03-05 ", "gpt-5.4"),
        ("gpt-5.4-mini", "gpt-5.4-mini"),
        ("gpt-5.4-2026-3-05", "gpt-5.4-2026-3-05"),
        ("-2026-03-05", "-2026-03-05"),
        ("ü-2026-03-05", "ü"),
        ("", ""),
    ] {
        assert_eq!(model_family(model), family, "{model}");
    }
}

fn malformed(result: Result<ProviderTurnResult, OpenAiError>) -> String {
    match result {
        Err(OpenAiError::MalformedResponse(message)) => message,
        other => panic!("expected a malformed response, got {other:?}"),
    }
}

fn has_finished(events: &[ProviderEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )
    })
}

async fn run_chat(body: &str) -> (Result<ProviderTurnResult, OpenAiError>, Vec<ProviderEvent>) {
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, body);
    let (sender, receiver) = mpsc::channel(64);
    let result = chat_provider(&broker)
        .stream_turn_typed(first_plan(), sender)
        .await;
    (result, drain(receiver))
}

async fn run_responses(
    body: &str,
) -> (Result<ProviderTurnResult, OpenAiError>, Vec<ProviderEvent>) {
    let broker = Arc::new(ChunkBroker::default());
    broker.push_body(200, body);
    run(&provider(config(), &broker), first_plan()).await
}

fn chat_frame(delta: &Value, finish_reason: Option<&str>) -> String {
    frame(&json!({
        "id": "chat_1", "choices": [{"delta": delta, "finish_reason": finish_reason}]
    }))
}

#[tokio::test]
async fn a_stream_that_ends_too_early_is_an_error() {
    // The arguments of the call were still to come, so it must not run without any.
    let call = frame(&json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
            "arguments": ""
        }
    }));
    let (result, events) = run_responses(&call).await;
    let error = result.unwrap_err();
    assert!(matches!(
        &error,
        OpenAiError::IncompleteStream(message) if message.contains("ended before")
    ));
    assert!(matches!(SdkError::from(error), SdkError::ConnectionLost(_)));
    assert!(!has_finished(&events));

    let chat_call = json!({"tool_calls": [{
        "index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": ""}
    }]});
    let (result, events) = run_chat(&chat_frame(&chat_call, None)).await;
    let error = result.unwrap_err();
    assert!(matches!(
        &error,
        OpenAiError::IncompleteStream(message) if message.contains("ended before")
    ));
    assert!(matches!(SdkError::from(error), SdkError::ConnectionLost(_)));
    assert!(!has_finished(&events));

    // Some compatible servers send a finish reason but no `[DONE]`.
    let text_delta = json!({"content": "Hello"});
    let (result, _) = run_chat(&chat_frame(&text_delta, Some("stop"))).await;
    assert_eq!(result.unwrap().assistant_content, [text("Hello")]);
}

#[tokio::test]
async fn a_call_that_the_token_limit_cut_off_does_not_run() {
    for arguments in ["", "{\"path\":"] {
        let call = json!({
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
            "arguments": arguments
        });
        let response = json!({
            "id": "resp_1", "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"}, "output": [call]
        });
        let (result, events) = run_responses(&response.to_string()).await;
        assert!(malformed(result).contains("inside the arguments"));
        assert!(!has_finished(&events));

        let chat_call = json!({"tool_calls": [{
            "index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": arguments}
        }]});
        let (result, events) = run_chat(&chat_frame(&chat_call, Some("length"))).await;
        assert!(malformed(result).contains("inside the arguments"));
        assert!(!has_finished(&events));
    }

    // The limit came after the last call was complete.
    let complete = json!({"tool_calls": [{
        "index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"n\":1}"}
    }]});
    let (result, _) = run_chat(&chat_frame(&complete, Some("length"))).await;
    assert_eq!(
        result.unwrap().tool_calls[0].arguments_json,
        json!({"n": 1})
    );
}

#[tokio::test]
async fn items_with_new_ids_in_the_complete_response_are_stored_once() {
    let call = |id: &str| {
        json!({
            "type": "function_call", "id": id, "call_id": "call_1", "name": "read_file",
            "arguments": "{\"path\":\"a.rs\"}"
        })
    };
    let body = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "item_id": "msg_a",
            "delta": "Hello"
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 1, "item": call("fc_a")
        })),
        frame(&json!({"type": "response.completed", "response": {
            "id": "resp_1", "status": "completed", "output": [
                {"type": "message", "id": "msg_b",
                 "content": [{"type": "output_text", "text": "Hello"}]},
                call("fc_b")
            ]
        }})),
    ]
    .concat();
    let (result, _) = run_responses(&body).await;
    let result = result.unwrap();
    assert_eq!(result.assistant_content.len(), 2);
    assert_eq!(result.assistant_content[0], text("Hello"));
    assert_eq!(result.tool_calls.len(), 1);
}

#[tokio::test]
async fn an_item_after_the_largest_index_is_an_error() {
    let body = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": u64::MAX, "delta": "a"
        })),
        frame(&json!({
            "type": "response.output_item.added",
            "item": {"type": "function_call", "call_id": "call_1", "name": "read_file"}
        })),
        frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}})),
    ]
    .concat();
    malformed(run_responses(&body).await.0);
}

#[tokio::test]
async fn chat_calls_without_an_index_are_told_apart_by_their_id() {
    let call = |id: Option<&str>, name: Option<&str>, arguments: &str| {
        let call = json!({"id": id, "function": {"name": name, "arguments": arguments}});
        chat_frame(&json!({"tool_calls": [call]}), None)
    };
    let body = [
        call(Some("call_1"), Some("read_file"), "{\"path\":"),
        call(Some("call_1"), None, "\"a.rs\"}"),
        call(Some("call_2"), Some("list_dir"), "{\"path\":"),
        call(None, None, "\"src\"}"),
        chat_frame(&json!({}), Some("tool_calls")),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();
    let calls = run_chat(&body).await.0.unwrap().tool_calls;
    let calls: Vec<_> = calls
        .iter()
        .map(|call| (call.tool_name.as_str(), &call.arguments_json))
        .collect();
    assert_eq!(
        calls,
        [
            ("read_file", &json!({"path": "a.rs"})),
            ("list_dir", &json!({"path": "src"}))
        ]
    );
}

#[tokio::test]
async fn an_error_about_arguments_has_a_scrubbed_tool_name() {
    let name = format!("sk-in-name {}", "n ".repeat(400));
    let call = json!({"tool_calls": [{
        "index": 0, "id": "call_1", "function": {"name": name, "arguments": "{"}
    }]});
    let chat = run_chat(&chat_frame(&call, Some("tool_calls"))).await.0;
    let response = json!({"id": "resp_1", "status": "completed", "output": [
        {"type": "function_call", "call_id": "call_1", "name": name, "arguments": "{"}
    ]});
    let responses = run_responses(&response.to_string()).await.0;
    for message in [malformed(chat), malformed(responses)] {
        assert!(message.contains("`[REDACTED] n"), "{message}");
        assert!(message.len() < 400, "{}", message.len());
    }
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    let mut responses = config();
    responses.endpoint_url = "user:hunter2@llm.example.com".to_owned();
    let mut chat = OpenAiChatCompletionsConfig::new(
        "https://llm.example.com/v1",
        "gpt-5.4",
        ProviderAccountAffinity::new("account-a").unwrap(),
        SecretHandleId::new("key").unwrap(),
    );
    chat.endpoint_url = responses.endpoint_url.clone();
    for error in [responses.validate(), chat.validate()] {
        let message = error.unwrap_err().to_string();
        assert!(message.contains("must start with https://"), "{message}");
        assert!(!message.contains("hunter2"), "{message}");
    }
}

#[tokio::test]
async fn a_call_does_not_run_without_arguments_that_the_last_event_leaves_out() {
    let call = json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
        "arguments": ""
    });
    let added = frame(&json!({
        "type": "response.output_item.added", "output_index": 0, "item": call
    }));
    let delta = frame(&json!({
        "type": "response.function_call_arguments.delta", "output_index": 0,
        "delta": "{\"path\":\"a.rs\"}"
    }));
    let arguments_done = frame(&json!({
        "type": "response.function_call_arguments.done", "output_index": 0, "arguments": ""
    }));
    let completed = frame(&json!({"type": "response.completed", "response": {
        "id": "resp_1", "status": "completed", "output": [call]
    }}));
    let body = [added.as_str(), &delta, &arguments_done, &completed].concat();
    let (result, _) = run_responses(&body).await;
    assert_eq!(
        result.unwrap().tool_calls[0].arguments_json,
        json!({"path": "a.rs"})
    );

    // Only the name of the event says that the reply was cut off.
    let incomplete = frame(&json!({
        "type": "response.incomplete", "response": {"id": "resp_1"}
    }));
    let (result, events) = run_responses(&[added, incomplete].concat()).await;
    assert!(malformed(result).contains("inside the arguments"));
    assert!(!has_finished(&events));
}

#[tokio::test]
async fn arguments_that_arrive_before_their_call_are_kept() {
    let arguments = "{\"path\":\"a.rs\"}";
    let completed = frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}}));
    for (key, value) in [("output_index", json!(0)), ("item_id", json!("fc_1"))] {
        let mut added = json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": ""
            }
        });
        let mut delta = json!({
            "type": "response.function_call_arguments.delta", "delta": arguments
        });
        let mut done = json!({
            "type": "response.function_call_arguments.done", "arguments": arguments
        });
        for event in [&mut added, &mut delta, &mut done] {
            event[key] = value.clone();
        }
        let added = frame(&added);
        for early in [frame(&delta), frame(&done)] {
            for body in [
                [early.as_str(), &added, &completed].concat(),
                [added.as_str(), &early, &completed].concat(),
            ] {
                let calls = run_responses(&body).await.0.unwrap().tool_calls;
                assert_eq!(calls.len(), 1, "{body}");
                assert_eq!(calls[0].arguments_json, json!({"path": "a.rs"}), "{body}");
            }
        }
    }
}

#[tokio::test]
async fn a_done_marker_without_the_final_response_is_connection_lost() {
    let call = |index: u64, arguments: &str| {
        frame(&json!({
            "type": "response.output_item.added", "output_index": index,
            "item": {
                "type": "function_call", "id": format!("fc_{index}"),
                "call_id": format!("call_{index}"), "name": "read_file", "arguments": arguments
            }
        }))
    };
    let marker = "data: [DONE]\n\n";
    let hello = frame(&json!({
        "type": "response.output_text.delta", "output_index": 0, "delta": "Hello"
    }));
    for body in [
        [call(0, "").as_str(), marker].concat(),
        [call(0, "{}").as_str(), marker].concat(),
        [hello.as_str(), marker].concat(),
    ] {
        let (result, events) = run_responses(&body).await;
        let error = result.unwrap_err();
        assert!(matches!(&error, OpenAiError::IncompleteStream(_)));
        assert!(matches!(SdkError::from(error), SdkError::ConnectionLost(_)));
        assert!(!has_finished(&events));
    }

    // A completed event remains authoritative; a trailing marker is never consumed.
    let completed = frame(&json!({"type": "response.completed", "response": {"id": "resp_1"}}));
    let body = [call(0, "").as_str(), &completed, marker].concat();
    let calls = run_responses(&body).await.0.unwrap().tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_json, json!({}));
}

#[tokio::test]
async fn a_chat_reply_without_a_finish_reason_is_connection_lost() {
    let call = |index: u64, arguments: &str| {
        json!({
            "index": index, "id": format!("call_{index}"),
            "function": {"name": "read_file", "arguments": arguments}
        })
    };
    let reply = |calls: &[Value], finish_reason: Option<&str>| {
        chat_frame(&json!({"tool_calls": calls}), finish_reason) + "data: [DONE]\n\n"
    };
    for calls in [
        vec![call(0, "")],
        vec![call(0, "{}")],
        vec![call(0, ""), call(1, "{}")],
    ] {
        let (result, events) = run_chat(&reply(&calls, None)).await;
        let error = result.unwrap_err();
        assert!(matches!(&error, OpenAiError::IncompleteStream(_)));
        assert!(matches!(SdkError::from(error), SdkError::ConnectionLost(_)));
        assert!(!has_finished(&events));
    }

    // A finish reason makes an empty argument string an authoritative empty object.
    let calls = run_chat(&reply(&[call(0, "")], Some("tool_calls")))
        .await
        .0
        .unwrap()
        .tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_json, json!({}));
}

#[tokio::test]
async fn responses_deltas_without_output_index_keep_reasoning_merged_and_preserve_text() {
    // Reasoning deltas omitting `output_index` must resolve via `item_id` instead of allocating
    // a new index per delta and colliding with the following assistant message.
    let body = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "summary": []}
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1", "delta": "Thinking..."
        })),
        frame(&json!({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1", "delta": " done."
        })),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": {"id": "msg_1", "type": "message", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 1, "item_id": "msg_1", "delta": "Final answer"
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_1", "status": "completed",
                "output": [
                    {
                        "id": "rs_1", "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Thinking... done."}]
                    },
                    {
                        "id": "msg_1", "type": "message",
                        "content": [{"type": "output_text", "text": "Final answer"}]
                    }
                ]
            }
        })),
    ]
    .concat();
    let result = run_responses(&body).await.0.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Thinking... done.".to_owned(),
                signature: None,
            },
            text("Final answer"),
        ]
    );

    // `output_text.delta` omitting `output_index` after a reasoning item at index 0 must not
    // default to index 0 and silently drop the text.
    let text_after_reasoning = [
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "summary": []}
        })),
        frame(&json!({
            "type": "response.reasoning_text.delta",
            "item_id": "rs_1", "delta": "Plan"
        })),
        frame(&json!({
            "type": "response.output_text.delta",
            "item_id": "msg_1", "delta": "Hello "
        })),
        frame(&json!({
            "type": "response.output_text.delta",
            "item_id": "msg_1", "delta": "world"
        })),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_2", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&text_after_reasoning).await.0.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Hello world"),
        ]
    );

    // `output_text.done` omitting `output_index` after a function call at index 0 must also
    // preserve the text instead of dropping it onto index 0.
    let done_after_call = [
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"
            }
        })),
        frame(&json!({
            "type": "response.output_text.done",
            "item_id": "msg_1", "text": "Checking file."
        })),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_3", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&done_after_call).await.0.unwrap();
    assert_eq!(result.tool_calls.len(), 1);
    assert!(result.assistant_content.contains(&text("Checking file.")));

    // Multi-delta reasoning and text with neither `output_index` nor `item_id` merge cleanly.
    let anonymous_deltas = [
        frame(&json!({"type": "response.reasoning_text.delta", "delta": "Step "})),
        frame(&json!({"type": "response.reasoning_text.delta", "delta": "one"})),
        frame(&json!({"type": "response.output_text.delta", "delta": "Answer "})),
        frame(&json!({"type": "response.output_text.delta", "delta": "here"})),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_4", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&anonymous_deltas).await.0.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Step one".to_owned(),
                signature: None,
            },
            text("Answer here"),
        ]
    );

    // Even if a server reuses an occupied index for a different item kind, neither item is lost.
    let colliding_index = [
        frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "Plan"})),
        frame(&json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"id": "msg_1", "type": "message", "content": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta",
            "output_index": 0, "item_id": "msg_1", "delta": "Final answer"
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_5", "status": "completed",
                "output": [{
                    "id": "msg_1", "type": "message",
                    "content": [{"type": "output_text", "text": "Final answer"}]
                }]
            }
        })),
    ]
    .concat();
    let result = run_responses(&colliding_index).await.0.unwrap();
    assert_eq!(
        result.assistant_content,
        [
            ContentBlock::Reasoning {
                text: "Plan".to_owned(),
                signature: None,
            },
            text("Final answer"),
        ]
    );
}

#[tokio::test]
async fn unsupported_output_item_done_does_not_fragment_or_close_text_or_reasoning() {
    // An unsupported item finishing at index 0 while `items` is empty must not poison
    // `done_indices` and split subsequent text deltas that omit `output_index`.
    let text_after_unsupported = [
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"id": "mcp_1", "type": "mcp_list_tools", "server_label": "docs", "tools": []}
        })),
        frame(&json!({"type": "response.output_text.delta", "delta": "Hello "})),
        frame(&json!({"type": "response.output_text.delta", "delta": "world"})),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_u1", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&text_after_unsupported).await.0.unwrap();
    assert_eq!(result.assistant_content, [text("Hello world")]);

    // Same for reasoning deltas omitting `output_index` after an unsupported item at index 0.
    let reasoning_after_unsupported = [
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"id": "shell_1", "type": "local_shell_call", "status": "completed"}
        })),
        frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "Step "})),
        frame(&json!({"type": "response.reasoning_summary_text.delta", "delta": "one"})),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_u2", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&reasoning_after_unsupported).await.0.unwrap();
    assert_eq!(
        result.assistant_content,
        [ContentBlock::Reasoning {
            text: "Step one".to_owned(),
            signature: None,
        }]
    );

    // An unsupported `output_item.done` reusing the index of an open text item must not close it.
    let unsupported_reusing_text_index = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "delta": "First "
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"id": "mcp_call_1", "type": "mcp_call", "name": "lookup"}
        })),
        frame(&json!({"type": "response.output_text.delta", "delta": "second"})),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_u3", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&unsupported_reusing_text_index)
        .await
        .0
        .unwrap();
    assert_eq!(result.assistant_content, [text("First second")]);

    // An unsupported `output_item.done` reusing the index of an open reasoning item must not
    // close it either.
    let unsupported_reusing_reasoning_index = [
        frame(&json!({
            "type": "response.reasoning_text.delta", "output_index": 0, "delta": "Think "
        })),
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"id": "future_1", "type": "future_server_item"}
        })),
        frame(&json!({"type": "response.reasoning_text.delta", "delta": "more"})),
        frame(&json!({
            "type": "response.completed", "response": {"id": "resp_u4", "status": "completed"}
        })),
    ]
    .concat();
    let result = run_responses(&unsupported_reusing_reasoning_index)
        .await
        .0
        .unwrap();
    assert_eq!(
        result.assistant_content,
        [ContentBlock::Reasoning {
            text: "Think more".to_owned(),
            signature: None,
        }]
    );

    // Unsupported items in `response.completed.output` alongside a streamed message must not
    // claim indices or duplicate/drop the message.
    let completed_with_unsupported = [
        frame(&json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": {"id": "mcp_1", "type": "mcp_list_tools", "server_label": "docs", "tools": []}
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "Final "
        })),
        frame(&json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "delta": "answer"
        })),
        frame(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp_u5", "status": "completed",
                "output": [
                    {"id": "mcp_1", "type": "mcp_list_tools", "server_label": "docs", "tools": []},
                    {
                        "id": "msg_1", "type": "message",
                        "content": [{"type": "output_text", "text": "Final answer"}]
                    }
                ]
            }
        })),
    ]
    .concat();
    let result = run_responses(&completed_with_unsupported).await.0.unwrap();
    assert_eq!(result.assistant_content, [text("Final answer")]);
}

fn has_proposed_tool(events: &[ProviderEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
}

#[tokio::test]
async fn aborted_chat_turn_suppresses_tool_calls_and_reports_termination_reason() {
    let stream_with = |arguments: &str, finish_reason: &str| {
        let call = json!({
            "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "cleanup", "arguments": arguments}
            }]
        });
        [
            chat_frame(&call, None),
            chat_frame(&json!({}), Some(finish_reason)),
            "data: [DONE]\n\n".to_owned(),
        ]
        .concat()
    };

    // Control: the same call with a normal finish reason is proposed and executed.
    let (control, control_events) = run_chat(&stream_with("", "tool_calls")).await;
    let control = control.unwrap();
    assert_eq!(control.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(control.tool_calls.len(), 1);
    assert!(has_proposed_tool(&control_events));

    for (raw_reason, expected_reason) in [
        ("error", ProviderFinishReason::Error),
        ("cancelled", ProviderFinishReason::Cancelled),
        ("upstream_abort", ProviderFinishReason::Error),
    ] {
        for arguments in ["", "{\"force\":", "{\"force\":true}"] {
            let (result, events) = run_chat(&stream_with(arguments, raw_reason)).await;
            let result = result.unwrap();
            assert_eq!(
                result.finish_reason, expected_reason,
                "raw={raw_reason} args={arguments}"
            );
            assert!(
                result.tool_calls.is_empty(),
                "raw={raw_reason} args={arguments}"
            );
            assert!(
                !result
                    .assistant_content
                    .iter()
                    .any(|block| matches!(block, ContentBlock::ToolCall(_))),
                "raw={raw_reason} args={arguments}"
            );
            assert!(
                !has_proposed_tool(&events),
                "raw={raw_reason} args={arguments}"
            );
        }

        // Non-streaming JSON body with the same aborted finish reason also suppresses tool calls.
        let json_body = json!({
            "id": "chat_json_1",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "cleanup", "arguments": ""}
                    }]
                },
                "finish_reason": raw_reason
            }]
        });
        let (result, events) = run_chat(&json_body.to_string()).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, expected_reason);
        assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
        assert!(!has_proposed_tool(&events));
    }

    // Partial text before cancellation survives while the aborted tool call is suppressed.
    let partial_cancelled = [
        chat_frame(&json!({"content": "Partial"}), None),
        chat_frame(
            &json!({
                "tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "cleanup", "arguments": ""}
                }]
            }),
            Some("cancelled"),
        ),
        "data: [DONE]\n\n".to_owned(),
    ]
    .concat();
    let (result, events) = run_chat(&partial_cancelled).await;
    let result = result.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(result.assistant_content, [text("Partial")]);
    assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
    assert!(!has_proposed_tool(&events));

    // An unknown finish reason without tool calls maps to Error rather than Stop.
    let unknown_text =
        chat_frame(&json!({"content": "Partial"}), Some("unexpected_reason")) + "data: [DONE]\n\n";
    let result = run_chat(&unknown_text).await.0.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Error);
    assert_eq!(result.assistant_content, [text("Partial")]);
}

#[tokio::test]
async fn cancelled_responses_turn_suppresses_host_tool_calls() {
    let json_response = |status: &str, arguments: &str| {
        json!({
            "id": "resp_1",
            "status": status,
            "output": [{
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": arguments
            }]
        })
        .to_string()
    };

    // Control: a completed response proposes the host tool call.
    let (control, control_events) = run_responses(&json_response("completed", "")).await;
    let control = control.unwrap();
    assert_eq!(control.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(control.tool_calls.len(), 1);
    assert!(has_proposed_tool(&control_events));

    for arguments in ["", "{\"force\":", "{\"force\":true}"] {
        let (result, events) = run_responses(&json_response("cancelled", arguments)).await;
        let result = result.unwrap();
        assert_eq!(
            result.finish_reason,
            ProviderFinishReason::Cancelled,
            "args={arguments}"
        );
        assert!(result.tool_calls.is_empty(), "args={arguments}");
        assert_eq!(result.continuation, None);
        assert_eq!(
            result.replay_attachments,
            [] as [oms_contracts::ReplayAttachment; 0]
        );
        assert!(
            !result
                .assistant_content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolCall(_)))
        );
        assert!(!has_proposed_tool(&events));
    }

    // `status: "incomplete"` with `reason: "cancelled"` also suppresses all host effects.
    let incomplete_cancelled = json!({
        "id": "resp_inc",
        "status": "incomplete",
        "incomplete_details": {"reason": "cancelled"},
        "output": [{
            "id": "fc_1", "type": "function_call", "call_id": "call_1",
            "name": "cleanup", "arguments": "{\"force\":true}"
        }]
    })
    .to_string();
    let (result, events) = run_responses(&incomplete_cancelled).await;
    let result = result.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
    assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
    assert_eq!(result.continuation, None);
    assert_eq!(
        result.replay_attachments,
        [] as [oms_contracts::ReplayAttachment; 0]
    );
    assert!(!has_proposed_tool(&events));

    // Streaming `response.cancelled` (with or without trailing `[DONE]`) keeps partial text,
    // suppresses host tool calls, and drops continuation.
    for arguments in ["", "{\"force\":true}"] {
        let partial = frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "delta": "Partial"
        }));
        let added = frame(&json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": {
                "id": "fc_1", "type": "function_call", "call_id": "call_1",
                "name": "cleanup", "arguments": arguments
            }
        }));
        let cancelled = frame(&json!({
            "type": "response.cancelled",
            "response": {"id": "resp_1", "status": "cancelled"}
        }));
        for body in [
            [partial.as_str(), &added, &cancelled].concat(),
            [partial.as_str(), &added, &cancelled, "data: [DONE]\n\n"].concat(),
        ] {
            let (result, events) = run_responses(&body).await;
            let result = result.unwrap();
            assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
            assert_eq!(result.assistant_content, [text("Partial")]);
            assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
            assert_eq!(result.continuation, None);
            assert_eq!(
                result.replay_attachments,
                [] as [oms_contracts::ReplayAttachment; 0]
            );
            assert!(!has_proposed_tool(&events));
        }
    }
}

#[tokio::test]
async fn documented_incomplete_limits_preserve_output_and_complete_calls() {
    for reason in [
        "max_output_tokens",
        "max_messages",
        "reasoning_deadline_exceeded",
    ] {
        let streamed = [
            frame(&json!({
                "type": "response.output_text.delta", "output_index": 0, "delta": "Partial "
            })),
            frame(&json!({
                "type": "response.output_text.delta", "output_index": 0, "delta": "answer"
            })),
            frame(&json!({
                "type": "response.incomplete",
                "response": {
                    "id": "resp_limit",
                    "status": "incomplete",
                    "incomplete_details": {"reason": reason}
                }
            })),
        ]
        .concat();
        let result = run_responses(&streamed)
            .await
            .0
            .unwrap_or_else(|error| panic!("reason={reason} failed: {error:?}"));
        assert_eq!(
            result.finish_reason,
            ProviderFinishReason::Length,
            "reason={reason}"
        );
        assert_eq!(
            result.assistant_content,
            [text("Partial answer")],
            "reason={reason}"
        );

        let with_complete_call = json!({
            "id": "resp_limit_call",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [
                {
                    "id": "msg_1", "type": "message",
                    "content": [{"type": "output_text", "text": "Before call"}]
                },
                {
                    "id": "fc_1", "type": "function_call", "call_id": "call_1",
                    "name": "cleanup", "arguments": "{\"force\":true}"
                }
            ]
        })
        .to_string();
        let result = run_responses(&with_complete_call)
            .await
            .0
            .unwrap_or_else(|error| panic!("complete call for reason={reason} failed: {error:?}"));
        assert_eq!(result.assistant_content[0], text("Before call"));
        assert_eq!(result.tool_calls.len(), 1, "reason={reason}");
        assert_eq!(result.tool_calls[0].arguments_json, json!({"force": true}));
    }
}

#[tokio::test]
async fn non_terminal_and_unknown_responses_statuses_fail_closed() {
    for status in ["queued", "in_progress", "aborted"] {
        for arguments in ["", "{\"force\":", "{\"force\":true}"] {
            let response = json!({
                "id": "resp_1",
                "status": status,
                "output": [{
                    "id": "fc_1", "type": "function_call", "call_id": "call_1",
                    "name": "cleanup", "arguments": arguments
                }]
            });
            let completed = json!({"type": "response.completed", "response": response});
            for body in [response.to_string(), frame(&completed)] {
                let (result, events) = run_responses(&body).await;
                let message = malformed(result);
                assert!(
                    message.contains(status),
                    "status={status} args={arguments} got={message}"
                );
                assert!(!has_finished(&events), "status={status} args={arguments}");
                assert!(!has_proposed_tool(&events));
            }
        }
    }
}

#[tokio::test]
async fn unexpected_incomplete_reasons_fail_closed_for_every_terminal_status_shape() {
    for reason in ["upstream_error", "steered"] {
        for status in [Some("incomplete"), Some("completed"), None] {
            let mut response = json!({
                "id": "resp_inc",
                "incomplete_details": {"reason": reason},
                "output": [{
                    "id": "fc_1", "type": "function_call", "call_id": "call_1",
                    "name": "cleanup", "arguments": "{\"force\":true}"
                }]
            });
            if let Some(status) = status {
                response["status"] = json!(status);
            }
            let terminal = json!({"type": "response.completed", "response": response});
            for body in [response.to_string(), frame(&terminal)] {
                let (result, events) = run_responses(&body).await;
                let message = malformed(result);
                assert!(
                    message.contains(reason),
                    "status={status:?} reason={reason} got={message}"
                );
                assert!(!has_finished(&events), "status={status:?} reason={reason}");
                assert!(!has_proposed_tool(&events));
            }
        }
    }
}

#[tokio::test]
async fn responses_terminal_metadata_of_the_wrong_type_fails_closed() {
    let output = json!([{
        "id": "fc_1", "type": "function_call", "call_id": "call_1",
        "name": "cleanup", "arguments": "{\"force\":true}"
    }]);
    for (field, value) in [
        ("status", json!(7)),
        ("status", json!(["cancelled"])),
        ("incomplete_details", json!("cancelled")),
        ("incomplete_details", json!({"reason": ["cancelled"]})),
    ] {
        let mut response = json!({"id": "resp_1", "status": "completed", "output": output});
        response[field] = value;
        let terminal = json!({"type": "response.completed", "response": response});
        for body in [response.to_string(), frame(&terminal)] {
            let (result, events) = run_responses(&body).await;
            malformed(result);
            assert!(!has_finished(&events), "body={body}");
            assert!(!has_proposed_tool(&events));
        }
    }
}

#[tokio::test]
async fn responses_status_and_incomplete_reason_are_trimmed_and_blank_values_ignored() {
    let call_output = || {
        json!([{
            "id": "fc_1", "type": "function_call", "call_id": "call_1",
            "name": "lookup", "arguments": "{\"q\":\"status\"}"
        }])
    };

    // Blank or whitespace-only `status` must not regress to Error or drop valid tool calls.
    for blank in ["", "   "] {
        let body = json!({
            "id": "resp_blank_status",
            "status": blank,
            "output": call_output()
        })
        .to_string();
        let (result, events) = run_responses(&body).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
        assert_eq!(result.tool_calls.len(), 1);
        assert!(has_proposed_tool(&events));

        // Blank `incomplete_details.reason` on a completed response must keep valid tool calls.
        let body = json!({
            "id": "resp_blank_reason",
            "status": "completed",
            "incomplete_details": {"reason": blank},
            "output": call_output()
        })
        .to_string();
        let (result, events) = run_responses(&body).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
        assert_eq!(result.tool_calls.len(), 1);
        assert!(has_proposed_tool(&events));
    }

    // Streaming `response.incomplete` with a blank status string still falls back to `incomplete`.
    let blank_incomplete_stream = [
        frame(&json!({
            "type": "response.output_text.delta", "output_index": 0, "delta": "Cut short"
        })),
        frame(&json!({
            "type": "response.incomplete",
            "response": {"id": "resp_inc_blank", "status": "   ", "incomplete_details": {"reason": ""}}
        })),
    ]
    .concat();
    let result = run_responses(&blank_incomplete_stream).await.0.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Length);
    assert_eq!(result.assistant_content, [text("Cut short")]);

    // Whitespace-padded `" failed "` must fail with ProviderResponseFailed in both JSON and SSE.
    let failed_json = json!({
        "id": "resp_failed",
        "status": " failed ",
        "error": {"code": "server_error", "message": "backend exploded"},
        "output": call_output()
    })
    .to_string();
    let (result, events) = run_responses(&failed_json).await;
    assert!(matches!(
        result,
        Err(OpenAiError::ProviderResponseFailed { .. })
    ));
    assert!(!has_finished(&events));
    assert!(!has_proposed_tool(&events));

    let failed_sse = frame(&json!({
        "type": "response.completed",
        "response": {
            "id": "resp_failed_sse",
            "status": " failed ",
            "error": {"code": "server_error", "message": "backend exploded"},
            "output": call_output()
        }
    }));
    let (result, events) = run_responses(&failed_sse).await;
    assert!(matches!(
        result,
        Err(OpenAiError::ProviderResponseFailed { .. })
    ));
    assert!(!has_finished(&events));
    assert!(!has_proposed_tool(&events));

    // Whitespace-padded `" content_filter "` in either `status` or `incomplete_details.reason`
    // must enforce refusal isolation (no assistant text, no tool calls, RefusalDiagnostic emitted).
    for filtered_body in [
        json!({
            "id": "resp_cf_status",
            "status": " content_filter ",
            "output": [
                {
                    "id": "msg_1", "type": "message",
                    "content": [{"type": "output_text", "text": "Leaked text"}]
                },
                {
                    "id": "fc_1", "type": "function_call", "call_id": "call_1",
                    "name": "lookup", "arguments": "{}"
                }
            ]
        })
        .to_string(),
        json!({
            "id": "resp_cf_reason",
            "status": " incomplete ",
            "incomplete_details": {"reason": " content_filter "},
            "output": [
                {
                    "id": "msg_1", "type": "message",
                    "content": [{"type": "output_text", "text": "Leaked text"}]
                },
                {
                    "id": "fc_1", "type": "function_call", "call_id": "call_1",
                    "name": "lookup", "arguments": "{}"
                }
            ]
        })
        .to_string(),
    ] {
        let (result, events) = run_responses(&filtered_body).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, ProviderFinishReason::ContentFilter);
        assert_eq!(result.assistant_content, [] as [ContentBlock; 0]);
        assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
        assert_eq!(result.continuation, None);
        assert!(!has_proposed_tool(&events));
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic {
                provider_code: Some(code),
                ..
            } if code == "content_filter"
        )));
    }

    // Whitespace-padded `" completed "`, `" cancelled "`, and `" max_output_tokens "` classify
    // identically to their trimmed forms.
    let padded_completed = json!({
        "id": "resp_padded_completed",
        "status": " completed ",
        "output": call_output()
    })
    .to_string();
    let (result, events) = run_responses(&padded_completed).await;
    let result = result.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(result.tool_calls.len(), 1);
    assert!(has_proposed_tool(&events));

    for cancelled_body in [
        json!({
            "id": "resp_padded_cancelled_status",
            "status": " cancelled ",
            "output": call_output()
        })
        .to_string(),
        json!({
            "id": "resp_padded_cancelled_reason",
            "status": " incomplete ",
            "incomplete_details": {"reason": " cancelled "},
            "output": call_output()
        })
        .to_string(),
    ] {
        let (result, events) = run_responses(&cancelled_body).await;
        let result = result.unwrap();
        assert_eq!(result.finish_reason, ProviderFinishReason::Cancelled);
        assert_eq!(result.tool_calls, [] as [ToolCallSpec; 0]);
        assert!(!has_proposed_tool(&events));
    }

    let padded_max_tokens = json!({
        "id": "resp_padded_length",
        "status": " incomplete ",
        "incomplete_details": {"reason": " max_output_tokens "},
        "output": [{
            "id": "msg_1", "type": "message",
            "content": [{"type": "output_text", "text": "Truncated text"}]
        }]
    })
    .to_string();
    let result = run_responses(&padded_max_tokens).await.0.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Length);
    assert_eq!(result.assistant_content, [text("Truncated text")]);

    let padded_cutoff_call = json!({
        "id": "resp_padded_cutoff",
        "status": " incomplete ",
        "incomplete_details": {"reason": " max_output_tokens "},
        "output": [{
            "id": "fc_1", "type": "function_call", "call_id": "call_1",
            "name": "lookup", "arguments": "{\"q\":"
        }]
    })
    .to_string();
    let (result, events) = run_responses(&padded_cutoff_call).await;
    assert!(malformed(result).contains("inside the arguments"));
    assert!(!has_finished(&events));
    assert!(!has_proposed_tool(&events));
}

#[test]
fn responses_continuation_and_compaction_preserve_parallel_tool_result_order_across_turn_local_split()
 {
    let cfg = config();
    let call_a = LogicalCallId::new(1);
    let call_b = LogicalCallId::new(2);
    let native_a = ProviderCallId::new("call_a").unwrap();
    let native_b = ProviderCallId::new("call_b").unwrap();

    let prefix_messages = vec![
        message(1, 1, MessageRole::User, vec![text("Run tools")]),
        message(
            2,
            1,
            MessageRole::Assistant,
            vec![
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
        ),
    ];

    let mut full_messages = prefix_messages.clone();
    full_messages.push(message(
        3,
        2,
        MessageRole::User,
        vec![text("steering note")],
    ));
    full_messages.push(message(
        4,
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: call_b,
            provider_call_id: Some(native_b),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("result-b"),
            },
        })],
    ));
    full_messages.push(message(
        5,
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: call_a,
            provider_call_id: Some(native_a),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text("result-a"),
            },
        })],
    ));

    // 1. Continuation mode where `known = [1, 2]` and `new = [User(3), Tool(4, call_b), Tool(5, call_a)]`
    //    so `turn_local_position(new) == 0` (`earlier == []`).
    let mut cont_plan = plan(2, full_messages.clone());
    let prefix_digest = compute_projection_digest(&cfg, &cont_plan, &[1, 2]);
    cont_plan.continuation = Some(Continuation {
        previous_response_id: Some("resp_prev_order".to_owned()),
        remote_conversation_id: None,
        acknowledged_input: vec![1, 2],
        projection_digest: prefix_digest,
        delivered_injection_ids: Some(std::collections::BTreeSet::new()),
        connection_epoch: oms_contracts::ConnectionEpoch::initial(),
        expires_at_unix_ms: Some(10_000),
    });

    let encoded_cont = encode_responses_request_with_options(
        &cfg,
        &cont_plan,
        &EncodeOptions::new(1_000).with_connection_epoch(oms_contracts::ConnectionEpoch::initial()),
    )
    .unwrap();
    assert_eq!(encoded_cont.strategy, RequestReplayStrategy::Continuation);
    let cont_call_ids: Vec<&str> = encoded_cont.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| item.get("call_id").and_then(Value::as_str))
        .collect();
    assert_eq!(cont_call_ids, vec!["call_a", "call_b"]);

    // 2. Compaction request with NativeCompaction covering `[1, 2]` also preserves `[call_a, call_b]`.
    let prefix_plan = plan(1, prefix_messages);
    let replay_store = InMemoryReplayPayloadStore::new();
    let encoded_compact_req = encode_responses_compaction_request(
        &cfg,
        &prefix_plan,
        &EncodeOptions::new(1_000),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();
    let compact_result = parse_responses_compaction_response(
        br#"{"output":[{"type":"compaction","id":"cmp_resp","encrypted_content":"enc_resp"}]}"#,
        TurnId::new(1),
        &encoded_compact_req,
        Some(&replay_store),
    )
    .unwrap();

    let mut compact_followup_plan = plan(2, full_messages);
    compact_followup_plan.replay_attachments = vec![compact_result.replay_attachment.unwrap()];
    let encoded_compact = encode_responses_compaction_request(
        &cfg,
        &compact_followup_plan,
        &EncodeOptions::new(1_000).with_replay_store(&replay_store),
        &ResponsesCompactionOptions::new(),
    )
    .unwrap();
    let compact_call_ids: Vec<&str> = encoded_compact.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| item.get("call_id").and_then(Value::as_str))
        .collect();
    assert_eq!(compact_call_ids, vec!["call_a", "call_b"]);
}
