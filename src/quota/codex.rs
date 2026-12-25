//! `OpenAI` Codex `ChatGPT` `OAuth` `/wham/usage` and `/wham/rate-limit-reset-credits` `JSON`
//! parsers (`CS-34`, `CS-35`, `CS-36`, `CS-37`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    MAX_QUOTA_RESPONSE_BYTES, MAX_QUOTA_WINDOWS, MAX_RESET_CREDITS, ProviderQuotaSnapshot,
    QuotaCreditBalance, QuotaResetCredits, QuotaSource, QuotaStatus, QuotaUnit, QuotaWindow,
    evaluate_quota_status, format_window_duration_label,
};
use crate::error::OpenAiError;

/// Minimum UNIX timestamp treated as milliseconds (`>= 10^12`).
const EPOCH_MS_THRESHOLD: u64 = 1_000_000_000_000;

/// Single saved Codex rate-limit reset credit returned by `GET /wham/rate-limit-reset-credits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexResetCredit {
    /// Opaque credit identifier (for example `RateLimitResetCredit_...`).
    pub id: String,
    /// Backend reset family (for example `codex_rate_limits`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_type: Option<String>,
    /// Backend status (`available`, `redeemed`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// ISO-8601 grant timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted_at: Option<String>,
    /// ISO-8601 expiry timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    /// ISO-8601 redemption start timestamp when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redeem_started_at: Option<String>,
    /// ISO-8601 redemption completion timestamp when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redeemed_at: Option<String>,
    /// Human-facing card title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Human-facing card description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Result of `GET /wham/rate-limit-reset-credits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexResetCreditList {
    pub credits: Vec<CodexResetCredit>,
    pub available_count: u32,
}

/// Outcome of `POST /wham/rate-limit-reset-credits/consume`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexResetConsumeResult {
    /// `true` strictly when HTTP status is 2xx and `code == "reset"` (a rate-limit window was
    /// actually reset).
    pub ok: bool,
    /// Backend business outcome code (`"reset"`, `"already_redeemed"`, `"no_credit"`,
    /// `"nothing_to_reset"`, or `"http_<status>"`).
    pub code: String,
    /// HTTP status returned by the consume endpoint.
    pub status: u16,
}

struct ParsedCodexWindow {
    used_percent: Option<f64>,
    limit_window_seconds: Option<u64>,
    reset_after_seconds: Option<u64>,
    reset_at: Option<u64>,
}

struct ParsedSpendCap {
    used: Option<f64>,
    limit: Option<f64>,
    remaining: Option<f64>,
    used_fraction: Option<f64>,
    reached: Option<bool>,
    reset_at: Option<u64>,
    reset_after_seconds: Option<u64>,
}

/// Parse an `OpenAI` Codex `/wham/usage` `JSON` payload into a typed [`ProviderQuotaSnapshot`].
pub fn parse_codex_usage_json(
    json_bytes: &[u8],
    now_unix_ms: u64,
) -> Result<ProviderQuotaSnapshot, OpenAiError> {
    if json_bytes.len() > MAX_QUOTA_RESPONSE_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "Codex usage response length {} exceeds maximum allowed {MAX_QUOTA_RESPONSE_BYTES} bytes",
            json_bytes.len()
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid Codex usage JSON payload: {error}"))
    })?;
    let Some(root) = payload.as_object() else {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for Codex usage response".to_owned(),
        ));
    };

    let plan_type = root
        .get("plan_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);

    let rate_limit = root.get("rate_limit").and_then(Value::as_object);
    let plan_allowed = rate_limit.and_then(|obj| obj.get("allowed").and_then(Value::as_bool));
    let plan_limit_reached =
        rate_limit.and_then(|obj| obj.get("limit_reached").and_then(Value::as_bool));
    let primary = rate_limit.and_then(|obj| obj.get("primary_window").and_then(parse_window_json));
    let secondary =
        rate_limit.and_then(|obj| obj.get("secondary_window").and_then(parse_window_json));

    let spend_cap = parse_spend_cap_json(&payload);
    let credits = parse_credits_json(&payload);

    let credit_overage = has_plan_credit_overage(
        &payload,
        plan_limit_reached,
        credits.as_ref(),
        spend_cap.as_ref(),
    );

    // Credit-billed workspace seats carry no plan windows: `spend_control.reached` is the verdict.
    let spend_cap_reached = if rate_limit.is_none() {
        spend_cap.as_ref().and_then(|cap| cap.reached)
    } else {
        None
    };

    let raw_allowed = if rate_limit.is_some() {
        plan_allowed
    } else {
        spend_cap_reached.map(|reached| !reached)
    };
    let raw_limit_reached = if rate_limit.is_some() {
        plan_limit_reached
    } else {
        spend_cap_reached
    };

    let (effective_allowed, effective_limit_reached) = if credit_overage {
        (Some(true), Some(false))
    } else {
        (raw_allowed, raw_limit_reached)
    };

    let plan_explicitly_allowed =
        is_codex_request_allowed(plan_allowed, plan_limit_reached, credit_overage);

    let mut windows: Vec<QuotaWindow> = Vec::new();
    if let Some(ref win) = primary {
        windows.push(build_codex_window(
            "openai-codex:primary",
            "primary",
            win,
            plan_explicitly_allowed,
            None,
            None,
            None,
            now_unix_ms,
        ));
    }
    if let Some(ref win) = secondary {
        windows.push(build_codex_window(
            "openai-codex:secondary",
            "secondary",
            win,
            plan_explicitly_allowed,
            None,
            None,
            None,
            now_unix_ms,
        ));
    }

    if let Some(additional_arr) = root.get("additional_rate_limits").and_then(Value::as_array) {
        for extra in additional_arr {
            if windows.len() >= MAX_QUOTA_WINDOWS {
                break;
            }
            let Some(extra_obj) = extra.as_object() else {
                continue;
            };
            let Some(extra_rl) = extra_obj.get("rate_limit").and_then(Value::as_object) else {
                continue;
            };
            let limit_name = extra_obj
                .get("limit_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let metered_feature = extra_obj
                .get("metered_feature")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let slug = additional_limit_slug(limit_name, metered_feature);
            let display = additional_display_name(&slug, limit_name);
            let model_scope = limit_name.or(metered_feature).map(ToOwned::to_owned);
            let extra_allowed = extra_rl.get("allowed").and_then(Value::as_bool);
            let extra_limit_reached = extra_rl.get("limit_reached").and_then(Value::as_bool);
            let extra_explicitly_allowed =
                is_codex_request_allowed(extra_allowed, extra_limit_reached, false);

            for key in ["primary", "secondary"] {
                if windows.len() >= MAX_QUOTA_WINDOWS {
                    break;
                }
                let field_name = if key == "primary" {
                    "primary_window"
                } else {
                    "secondary_window"
                };
                if let Some(win) = extra_rl.get(field_name).and_then(parse_window_json) {
                    windows.push(build_codex_window(
                        &format!("openai-codex:{slug}:{key}"),
                        key,
                        &win,
                        extra_explicitly_allowed,
                        Some(&display),
                        model_scope.clone(),
                        Some(slug.clone()),
                        now_unix_ms,
                    ));
                }
            }
        }
    }

    if let Some(ref cap) = spend_cap {
        if windows.len() < MAX_QUOTA_WINDOWS {
            windows.push(build_spend_cap_window(cap, now_unix_ms));
        }
    }

    let reset_credits = root
        .get("rate_limit_reset_credits")
        .and_then(Value::as_object)
        .and_then(|block| block.get("available_count"))
        .and_then(json_value_to_u32)
        .map(|available_count| QuotaResetCredits {
            available_count,
            credits: Vec::new(),
        });

    if windows.is_empty()
        && effective_allowed.is_none()
        && effective_limit_reached.is_none()
        && reset_credits.is_none()
    {
        return Err(OpenAiError::MalformedResponse(
            "Codex usage payload contained no rate_limit, spend_control, or reset credit data"
                .to_owned(),
        ));
    }

    Ok(ProviderQuotaSnapshot {
        provider: "openai-codex".to_owned(),
        source: QuotaSource::CodexUsageEndpoint,
        fetched_at_unix_ms: now_unix_ms,
        plan_type,
        allowed: effective_allowed,
        limit_reached: effective_limit_reached,
        credit_overage,
        retry_after_ms: None,
        windows,
        credits,
        reset_credits,
    })
}

/// Parse a `GET /wham/rate-limit-reset-credits` `JSON` response body.
pub fn parse_codex_reset_credits_json(
    json_bytes: &[u8],
) -> Result<CodexResetCreditList, OpenAiError> {
    if json_bytes.len() > MAX_QUOTA_RESPONSE_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "Codex reset credits response length {} exceeds maximum allowed {MAX_QUOTA_RESPONSE_BYTES} bytes",
            json_bytes.len()
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid Codex reset credits JSON payload: {error}"))
    })?;
    let Some(root) = payload.as_object() else {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for Codex reset credits response".to_owned(),
        ));
    };

    let mut credits: Vec<CodexResetCredit> = Vec::new();
    if let Some(arr) = root.get("credits").and_then(Value::as_array) {
        for item in arr.iter().take(MAX_RESET_CREDITS) {
            if let Some(credit) = parse_single_reset_credit(item) {
                credits.push(credit);
            }
        }
    }

    let available_count = root
        .get("available_count")
        .and_then(json_value_to_u32)
        .unwrap_or_else(|| {
            let count = credits
                .iter()
                .filter(|credit| credit.status.as_deref().unwrap_or("available") == "available")
                .count();
            u32::try_from(count).unwrap_or(u32::MAX)
        });

    Ok(CodexResetCreditList {
        credits,
        available_count,
    })
}

/// Parse a `POST /wham/rate-limit-reset-credits/consume` `JSON` response body.
pub(super) fn parse_codex_reset_consume_json(
    json_bytes: &[u8],
    status: u16,
) -> CodexResetConsumeResult {
    let is_success_status = (200..300).contains(&status);
    let parsed_code = serde_json::from_slice::<Value>(json_bytes)
        .ok()
        .and_then(|val| {
            val.get("code")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(ToOwned::to_owned)
        });
    let code = match parsed_code {
        Some(raw) if !is_success_status && raw.eq_ignore_ascii_case("reset") => {
            format!("http_{status}")
        }
        Some(raw) => raw,
        None if is_success_status => "reset".to_owned(),
        None => format!("http_{status}"),
    };
    CodexResetConsumeResult {
        ok: is_success_status && code == "reset",
        code,
        status,
    }
}

/// Select the best banked reset credit to redeem next: the available credit that expires soonest
/// (by ISO-8601 timestamp), falling back to an undated available credit, and finally the first
/// entry when none are marked available.
pub fn pick_soonest_expiring_credit(credits: &[CodexResetCredit]) -> Option<&CodexResetCredit> {
    let mut best_dated: Option<(&CodexResetCredit, &str)> = None;
    let mut first_undated: Option<&CodexResetCredit> = None;

    for credit in credits {
        if credit.status.as_deref().unwrap_or("available") != "available" {
            continue;
        }
        if let Some(expires_at) = credit
            .expires_at
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            if best_dated.is_none_or(|(_, current_best)| expires_at < current_best) {
                best_dated = Some((credit, expires_at));
            }
        } else if first_undated.is_none() {
            first_undated = Some(credit);
        }
    }

    best_dated
        .map(|(credit, _)| credit)
        .or(first_undated)
        .or_else(|| credits.first())
}

fn parse_single_reset_credit(value: &Value) -> Option<CodexResetCredit> {
    let obj = value.as_object()?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())?
        .to_owned();
    let opt_str = |key: &str| {
        obj.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(ToOwned::to_owned)
    };
    Some(CodexResetCredit {
        id,
        reset_type: opt_str("reset_type"),
        status: opt_str("status"),
        granted_at: opt_str("granted_at"),
        expires_at: opt_str("expires_at"),
        redeem_started_at: opt_str("redeem_started_at"),
        redeemed_at: opt_str("redeemed_at"),
        title: opt_str("title"),
        description: opt_str("description"),
    })
}

fn parse_window_json(value: &Value) -> Option<ParsedCodexWindow> {
    let obj = value.as_object()?;
    let used_percent = obj.get("used_percent").and_then(json_value_to_f64);
    let limit_window_seconds = obj.get("limit_window_seconds").and_then(json_value_to_u64);
    let reset_after_seconds = obj.get("reset_after_seconds").and_then(json_value_to_u64);
    let reset_at = obj.get("reset_at").and_then(json_value_to_u64);
    if used_percent.is_none()
        && limit_window_seconds.is_none()
        && reset_after_seconds.is_none()
        && reset_at.is_none()
    {
        return None;
    }
    Some(ParsedCodexWindow {
        used_percent,
        limit_window_seconds,
        reset_after_seconds,
        reset_at,
    })
}

fn parse_credits_json(payload: &Value) -> Option<QuotaCreditBalance> {
    let obj = payload.get("credits").and_then(Value::as_object)?;
    let has_credits = obj
        .get("has_credits")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let unlimited = obj
        .get("unlimited")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let overage_limit_reached = obj
        .get("overage_limit_reached")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let balance = obj.get("balance").and_then(json_value_to_f64);
    Some(QuotaCreditBalance {
        has_credits,
        unlimited,
        overage_limit_reached,
        balance,
    })
}

fn parse_spend_cap_json(payload: &Value) -> Option<ParsedSpendCap> {
    let spend_control = payload.get("spend_control").and_then(Value::as_object)?;
    let individual = spend_control
        .get("individual_limit")
        .and_then(Value::as_object)?;

    let used = individual.get("used").and_then(json_value_to_f64);
    let limit = individual.get("limit").and_then(json_value_to_f64);
    let remaining = individual.get("remaining").and_then(json_value_to_f64);
    let used_percent = individual.get("used_percent").and_then(json_value_to_f64);

    let raw_fraction = match (used, limit) {
        (Some(used_val), Some(limit_val)) if limit_val > 0.0 => Some(used_val / limit_val),
        _ => match used_percent {
            Some(pct) => Some(pct / 100.0),
            None => remaining.and_then(|rem| (rem <= 0.0).then_some(1.0)),
        },
    };
    if used.is_none() && limit.is_none() && remaining.is_none() && raw_fraction.is_none() {
        return None;
    }

    Some(ParsedSpendCap {
        used,
        limit,
        remaining,
        used_fraction: raw_fraction.map(|frac| frac.clamp(0.0, 1.0)),
        reached: spend_control.get("reached").and_then(Value::as_bool),
        reset_at: individual.get("reset_at").and_then(json_value_to_u64),
        reset_after_seconds: individual
            .get("reset_after_seconds")
            .and_then(json_value_to_u64),
    })
}

fn has_plan_credit_overage(
    payload: &Value,
    plan_limit_reached: Option<bool>,
    credits: Option<&QuotaCreditBalance>,
    spend_cap: Option<&ParsedSpendCap>,
) -> bool {
    if plan_limit_reached != Some(true) {
        return false;
    }
    let Some(credit_info) = credits else {
        return false;
    };
    if !credit_info.unlimited && !credit_info.has_credits {
        return false;
    }
    if credit_info.overage_limit_reached {
        return false;
    }
    if payload
        .pointer("/spend_control/reached")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return false;
    }
    if let Some(cap) = spend_cap {
        if cap.reached.is_none() && cap.used_fraction.unwrap_or(0.0) >= 1.0 {
            return false;
        }
    }
    true
}

const fn is_codex_request_allowed(
    allowed: Option<bool>,
    limit_reached: Option<bool>,
    credit_overage: bool,
) -> bool {
    if credit_overage && matches!(limit_reached, Some(true)) {
        return true;
    }
    matches!((allowed, limit_reached), (Some(true), Some(false)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal builder assembling one normalized QuotaWindow from parsed fields"
)]
fn build_codex_window(
    id: &str,
    key: &str,
    window: &ParsedCodexWindow,
    explicitly_allowed: bool,
    display_suffix: Option<&str>,
    model_scope: Option<String>,
    tier: Option<String>,
    now_unix_ms: u64,
) -> QuotaWindow {
    let base_label = match window.limit_window_seconds {
        Some(seconds) => format_window_duration_label(seconds).1,
        None if key == "primary" => "Primary window".to_owned(),
        None => "Secondary window".to_owned(),
    };
    let label = match display_suffix {
        Some(suffix) => format!("{base_label} ({suffix})"),
        None => base_label,
    };
    let window_duration_ms = window
        .limit_window_seconds
        .map(|seconds| seconds.saturating_mul(1_000));
    let resets_at_unix_ms =
        resolve_reset_ms(window.reset_at, window.reset_after_seconds, now_unix_ms);

    let (used, limit, remaining, used_fraction, remaining_fraction) = match window.used_percent {
        Some(raw_pct) => {
            let clamped = raw_pct.clamp(0.0, 100.0);
            let used_frac = clamped / 100.0;
            let rem_frac = (1.0 - used_frac).max(0.0);
            (
                Some(clamped),
                Some(100.0),
                Some((100.0 - clamped).max(0.0)),
                Some(used_frac),
                Some(rem_frac),
            )
        }
        None => (None, None, None, None, None),
    };

    QuotaWindow {
        id: id.to_owned(),
        label,
        unit: QuotaUnit::Percent,
        used,
        limit,
        remaining,
        used_fraction,
        remaining_fraction,
        window_duration_ms,
        resets_at_unix_ms,
        status: evaluate_quota_status(used_fraction, explicitly_allowed),
        model_scope,
        tier,
    }
}

fn build_spend_cap_window(cap: &ParsedSpendCap, now_unix_ms: u64) -> QuotaWindow {
    let resets_at_unix_ms = resolve_reset_ms(cap.reset_at, cap.reset_after_seconds, now_unix_ms);
    let remaining_fraction = cap.used_fraction.map(|frac| (1.0 - frac).max(0.0));
    let status = match cap.reached {
        Some(true) => QuotaStatus::Exhausted,
        Some(false) => evaluate_quota_status(cap.used_fraction, true),
        None => evaluate_quota_status(cap.used_fraction, false),
    };

    QuotaWindow {
        id: "openai-codex:spend-cap".to_owned(),
        label: "Spend cap".to_owned(),
        unit: QuotaUnit::Credits,
        used: cap.used,
        limit: cap.limit,
        remaining: cap.remaining,
        used_fraction: cap.used_fraction,
        remaining_fraction,
        window_duration_ms: None,
        resets_at_unix_ms,
        status,
        model_scope: None,
        tier: Some("credits".to_owned()),
    }
}

fn resolve_reset_ms(
    reset_at: Option<u64>,
    reset_after_seconds: Option<u64>,
    now_unix_ms: u64,
) -> Option<u64> {
    if let Some(ts) = reset_at {
        if ts > 0 {
            return Some(if ts >= EPOCH_MS_THRESHOLD {
                ts
            } else {
                ts.saturating_mul(1_000)
            });
        }
    }
    reset_after_seconds.map(|secs| now_unix_ms.saturating_add(secs.saturating_mul(1_000)))
}

fn additional_limit_slug(limit_name: Option<&str>, metered_feature: Option<&str>) -> String {
    let probe = format!(
        "{} {}",
        limit_name.unwrap_or_default(),
        metered_feature.unwrap_or_default()
    )
    .to_ascii_lowercase();
    if probe.contains("spark") || probe.contains("bengalfox") {
        return "spark".to_owned();
    }
    let raw = metered_feature.or(limit_name).unwrap_or("extra");
    let lower = raw.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("codex-")
        .or_else(|| lower.strip_prefix("codex_"))
        .unwrap_or(&lower);
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_dash = false;
        } else if !slug.is_empty() && !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('-');
    if trimmed.is_empty() {
        "extra".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn additional_display_name(slug: &str, limit_name: Option<&str>) -> String {
    if slug == "spark" {
        return "Spark".to_owned();
    }
    if let Some(name) = limit_name {
        return name.to_owned();
    }
    let mut out = String::with_capacity(slug.len());
    let mut capitalize = true;
    for ch in slug.chars() {
        if ch == '-' {
            out.push(' ');
            capitalize = true;
        } else if capitalize {
            out.push(ch.to_ascii_uppercase());
            capitalize = false;
        } else {
            out.push(ch);
        }
    }
    out
}

fn json_value_to_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(num) => num.as_f64().filter(|val| val.is_finite()),
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|val| val.is_finite()),
        _ => None,
    }
}

fn json_value_to_u64(value: &Value) -> Option<u64> {
    match value {
        Value::Number(num) => num.as_u64(),
        Value::String(text) => text.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn json_value_to_u32(value: &Value) -> Option<u32> {
    json_value_to_u64(value).and_then(|val| u32::try_from(val).ok())
}
