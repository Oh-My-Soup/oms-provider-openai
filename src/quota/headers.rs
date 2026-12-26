//! Case-insensitive `OpenAI` `x-ratelimit-*` and Codex `x-codex-{primary,secondary}-*` HTTP
//! response header parser (`CS-34`, `CS-35`, `CS-36`, `CS-37`).

use std::collections::BTreeMap;

use super::{
    MAX_QUOTA_WINDOWS, ProviderQuotaSnapshot, QuotaSource, QuotaStatus, QuotaUnit, QuotaWindow,
    evaluate_quota_status, format_window_duration_label,
};

/// Upper bound in bytes on any single duration/number header token parsed (`CS-37`).
const MAX_HEADER_VALUE_BYTES: usize = 64;

/// Minimum UNIX timestamp treated as milliseconds (`>= 10^12`).
const EPOCH_MS_THRESHOLD: u64 = 1_000_000_000_000;

/// Minimum UNIX timestamp treated as seconds (`>= 10^9`).
const EPOCH_SECONDS_THRESHOLD: u64 = 1_000_000_000;

/// Parse `OpenAI` `x-ratelimit-*` and/or Codex `x-codex-{primary,secondary}-*` HTTP response
/// headers into a typed [`ProviderQuotaSnapshot`].
///
/// Header lookup is strictly ASCII case-insensitive. Returns `None` when no recognized quota or
/// rate-limit headers are present.
pub fn parse_rate_limit_headers(
    headers: &BTreeMap<String, String>,
    now_unix_ms: u64,
    response_status: Option<u16>,
) -> Option<ProviderQuotaSnapshot> {
    let mut windows: Vec<QuotaWindow> = Vec::new();
    let request_succeeded = response_status.is_some_and(|status| (200..300).contains(&status));

    // 1. Parse Codex `x-codex-{primary,secondary}-*` headers when present.
    let mut saw_codex_headers = false;
    for key in ["primary", "secondary"] {
        if let Some(window) = parse_codex_window_headers(headers, key, request_succeeded) {
            saw_codex_headers = true;
            if windows.len() < MAX_QUOTA_WINDOWS {
                windows.push(window);
            }
        }
    }

    // 2. Parse standard OpenAI `x-ratelimit-*-requests` and `x-ratelimit-*-tokens` headers.
    let mut saw_openai_headers = false;
    if let Some(window) = parse_openai_counter_headers(
        headers,
        "requests",
        "Requests",
        QuotaUnit::Requests,
        now_unix_ms,
    ) {
        saw_openai_headers = true;
        if windows.len() < MAX_QUOTA_WINDOWS {
            windows.push(window);
        }
    }
    if let Some(window) =
        parse_openai_counter_headers(headers, "tokens", "Tokens", QuotaUnit::Tokens, now_unix_ms)
    {
        saw_openai_headers = true;
        if windows.len() < MAX_QUOTA_WINDOWS {
            windows.push(window);
        }
    }

    // 3. Detect any other `x-ratelimit-limit-*` zero-allowance header (for example
    // `x-ratelimit-limit-req-minute: 0` or model-tier zero caps).
    let mut zero_allowance_detected = false;
    for (name, value) in headers {
        let lower = name.to_ascii_lowercase();
        if let Some(suffix) = lower.strip_prefix("x-ratelimit-limit-") {
            if parse_u64_header(value) == Some(0) {
                zero_allowance_detected = true;
                saw_openai_headers = true;
                if suffix != "requests"
                    && suffix != "tokens"
                    && !windows.iter().any(|existing| existing.id == suffix)
                    && windows.len() < MAX_QUOTA_WINDOWS
                {
                    windows.push(QuotaWindow {
                        id: suffix.to_owned(),
                        label: suffix.replace('-', " "),
                        unit: QuotaUnit::Unknown,
                        used: Some(0.0),
                        limit: Some(0.0),
                        remaining: Some(0.0),
                        used_fraction: Some(1.0),
                        remaining_fraction: Some(0.0),
                        window_duration_ms: None,
                        resets_at_unix_ms: None,
                        status: QuotaStatus::Exhausted,
                        model_scope: None,
                        tier: None,
                    });
                }
            }
        }
    }

    // 4. Parse generic `x-ratelimit-reset-ms`, `x-ratelimit-reset`, `retry-after-ms`, `retry-after`.
    let retry_after_ms = parse_retry_after_header_ms(headers);
    let generic_reset_at = get_header_ci(headers, "x-ratelimit-reset-ms")
        .and_then(|val| parse_reset_timestamp_ms(val, now_unix_ms, true))
        .or_else(|| {
            get_header_ci(headers, "x-ratelimit-reset")
                .and_then(|val| parse_reset_timestamp_ms(val, now_unix_ms, false))
        });

    if windows.is_empty() && retry_after_ms.is_none() && generic_reset_at.is_none() {
        return None;
    }

    // Attach generic reset timestamp when a retry-after / generic reset arrived without named buckets.
    if windows.is_empty() {
        let resets_at = generic_reset_at
            .or_else(|| retry_after_ms.map(|delay| now_unix_ms.saturating_add(delay)));
        let status = if response_status == Some(429) {
            QuotaStatus::Exhausted
        } else {
            QuotaStatus::Unknown
        };
        windows.push(QuotaWindow {
            id: "retry-after".to_owned(),
            label: "Rate limit".to_owned(),
            unit: QuotaUnit::Unknown,
            used: None,
            limit: None,
            remaining: None,
            used_fraction: (status == QuotaStatus::Exhausted).then_some(1.0),
            remaining_fraction: (status == QuotaStatus::Exhausted).then_some(0.0),
            window_duration_ms: None,
            resets_at_unix_ms: resets_at,
            status,
            model_scope: None,
            tier: None,
        });
    }

    let (provider, source) = if saw_codex_headers && !saw_openai_headers {
        (
            "openai-codex".to_owned(),
            QuotaSource::CodexRateLimitHeaders,
        )
    } else {
        ("openai".to_owned(), QuotaSource::RateLimitHeaders)
    };

    let limit_reached = if response_status == Some(429) || zero_allowance_detected {
        Some(true)
    } else if request_succeeded {
        Some(false)
    } else {
        None
    };
    let allowed = if request_succeeded {
        Some(true)
    } else if response_status == Some(429) || zero_allowance_detected {
        Some(false)
    } else {
        None
    };

    Some(ProviderQuotaSnapshot {
        provider,
        source,
        fetched_at_unix_ms: now_unix_ms,
        plan_type: None,
        allowed,
        limit_reached,
        credit_overage: false,
        retry_after_ms,
        windows,
        credits: None,
        reset_credits: None,
    })
}

/// Parse an `OpenAI` Go-style duration string (for example `"6m0s"`, `"7.66s"`, `"120ms"`,
/// `"1h2m3s"`, `"2d4h"`, `"500us"`, `"500µs"`) into milliseconds using checked integer arithmetic
/// (`CS-35`, `CS-36`, `CS-37`).
pub fn parse_openai_duration_ms(raw: &str) -> Option<u64> {
    const NS_PER_MS: u128 = 1_000_000;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_HEADER_VALUE_BYTES {
        return None;
    }

    let mut total_ns: u128 = 0;
    let mut cursor = trimmed;
    let mut parsed_any = false;

    while !cursor.is_empty() {
        let (whole, frac, frac_scale, after_num) = take_decimal_number(cursor)?;
        let (unit_ns, rest) = take_duration_unit_ns(after_num)?;
        parsed_any = true;

        let whole_ns = whole.checked_mul(unit_ns)?;
        let frac_ns = if frac > 0 && frac_scale > 0 {
            let numer = frac.checked_mul(unit_ns)?;
            numer.checked_add(frac_scale / 2)? / frac_scale
        } else {
            0
        };
        total_ns = total_ns.saturating_add(whole_ns).saturating_add(frac_ns);
        cursor = rest;
    }

    if !parsed_any {
        return None;
    }
    let rounded_ms = total_ns.saturating_add(NS_PER_MS / 2) / NS_PER_MS;
    Some(u64::try_from(rounded_ms).unwrap_or(u64::MAX))
}

fn take_decimal_number(input: &str) -> Option<(u128, u128, u128, &str)> {
    let bytes = input.as_bytes();
    let mut idx = 0usize;
    let mut whole: u128 = 0;
    let mut saw_digit = false;

    while let Some(&byte) = bytes.get(idx) {
        if !byte.is_ascii_digit() {
            break;
        }
        saw_digit = true;
        whole = whole
            .checked_mul(10)?
            .checked_add(u128::from(byte.saturating_sub(b'0')))?;
        idx = idx.saturating_add(1);
    }

    let mut frac: u128 = 0;
    let mut frac_scale: u128 = 1;
    if bytes.get(idx) == Some(&b'.') {
        idx = idx.saturating_add(1);
        let mut frac_digits = 0u32;
        while let Some(&byte) = bytes.get(idx) {
            if !byte.is_ascii_digit() {
                break;
            }
            saw_digit = true;
            if frac_digits < 9 {
                frac = frac
                    .checked_mul(10)?
                    .checked_add(u128::from(byte.saturating_sub(b'0')))?;
                frac_scale = frac_scale.checked_mul(10)?;
                frac_digits = frac_digits.saturating_add(1);
            }
            idx = idx.saturating_add(1);
        }
    }

    if !saw_digit {
        return None;
    }
    Some((whole, frac, frac_scale, input.get(idx..)?))
}

/// Returns `(nanoseconds_per_unit, remainder)` for a duration unit prefix.
fn take_duration_unit_ns(input: &str) -> Option<(u128, &str)> {
    let lower_two: String = input
        .chars()
        .take(2)
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    if lower_two == "ms" {
        return Some((1_000_000, input.get(2..)?));
    }
    if lower_two == "us" {
        return Some((1_000, input.get(2..)?));
    }
    if lower_two == "ns" {
        return Some((1, input.get(2..)?));
    }
    if let Some(rest) = input
        .strip_prefix("µs")
        .or_else(|| input.strip_prefix("μs"))
    {
        return Some((1_000, rest));
    }
    let first = input.as_bytes().first()?;
    let rest = input.get(1..)?;
    match first.to_ascii_lowercase() {
        b'd' => Some((86_400_000_000_000, rest)),
        b'h' => Some((3_600_000_000_000, rest)),
        b'm' => Some((60_000_000_000, rest)),
        b's' => Some((1_000_000_000, rest)),
        _ => None,
    }
}

fn parse_openai_counter_headers(
    headers: &BTreeMap<String, String>,
    bucket: &str,
    label: &str,
    unit: QuotaUnit,
    now_unix_ms: u64,
) -> Option<QuotaWindow> {
    let limit_key = format!("x-ratelimit-limit-{bucket}");
    let remaining_key = format!("x-ratelimit-remaining-{bucket}");
    let reset_key = format!("x-ratelimit-reset-{bucket}");

    let limit_u64 = get_header_ci(headers, &limit_key).and_then(parse_u64_header);
    let remaining_u64 = get_header_ci(headers, &remaining_key).and_then(parse_u64_header);
    let resets_at_unix_ms = get_header_ci(headers, &reset_key)
        .and_then(|val| parse_reset_timestamp_ms(val, now_unix_ms, false));

    if limit_u64.is_none() && remaining_u64.is_none() && resets_at_unix_ms.is_none() {
        return None;
    }

    let used_u64 = match (limit_u64, remaining_u64) {
        (Some(lim), Some(rem)) => Some(lim.saturating_sub(rem)),
        _ => None,
    };

    let (used_fraction, remaining_fraction) = match (limit_u64, remaining_u64, used_u64) {
        (Some(0), _, _) | (None, Some(0), _) => (Some(1.0), Some(0.0)),
        (Some(lim), _, Some(used)) => {
            let bps_u128 = u128::from(used)
                .saturating_mul(10_000)
                .checked_div(u128::from(lim))
                .unwrap_or(10_000)
                .min(10_000);
            let bps = u32::try_from(bps_u128).unwrap_or(10_000);
            let used_frac = f64::from(bps) / 10_000.0;
            let rem_frac = f64::from(10_000u32.saturating_sub(bps)) / 10_000.0;
            (Some(used_frac), Some(rem_frac))
        }
        _ => (None, None),
    };

    let display_limit = get_header_ci(headers, &limit_key)
        .and_then(parse_nonneg_f64_header)
        .filter(|_| limit_u64.is_some());
    let display_remaining = get_header_ci(headers, &remaining_key)
        .and_then(parse_nonneg_f64_header)
        .filter(|_| remaining_u64.is_some());
    let display_used = used_u64.and_then(|val| val.to_string().parse::<f64>().ok());

    let status = if limit_u64 == Some(0) || remaining_u64 == Some(0) {
        QuotaStatus::Exhausted
    } else {
        evaluate_quota_status(used_fraction, false)
    };

    Some(QuotaWindow {
        id: bucket.to_owned(),
        label: label.to_owned(),
        unit,
        used: display_used,
        limit: display_limit,
        remaining: display_remaining,
        used_fraction,
        remaining_fraction,
        window_duration_ms: None,
        resets_at_unix_ms,
        status,
        model_scope: None,
        tier: None,
    })
}

fn parse_codex_window_headers(
    headers: &BTreeMap<String, String>,
    key: &str,
    request_succeeded: bool,
) -> Option<QuotaWindow> {
    let percent_key = format!("x-codex-{key}-used-percent");
    let used_percent_raw = get_header_ci(headers, &percent_key)?;
    let used_percent = parse_nonneg_f64_header(used_percent_raw)?.clamp(0.0, 100.0);
    let used_fraction = used_percent / 100.0;
    let remaining_fraction = (1.0 - used_fraction).max(0.0);

    let window_minutes =
        get_header_ci(headers, &format!("x-codex-{key}-window-minutes")).and_then(parse_u64_header);
    let window_duration_ms = window_minutes.map(|mins| mins.saturating_mul(60_000));
    let label = match window_minutes {
        Some(mins) => format_window_duration_label(mins.saturating_mul(60)).1,
        None if key == "primary" => "Primary window".to_owned(),
        None => "Secondary window".to_owned(),
    };
    let resets_at_unix_ms =
        get_header_ci(headers, &format!("x-codex-{key}-reset-at")).and_then(parse_epoch_header_ms);

    Some(QuotaWindow {
        id: format!("openai-codex:{key}"),
        label,
        unit: QuotaUnit::Percent,
        used: Some(used_percent),
        limit: Some(100.0),
        remaining: Some((100.0 - used_percent).max(0.0)),
        used_fraction: Some(used_fraction),
        remaining_fraction: Some(remaining_fraction),
        window_duration_ms,
        resets_at_unix_ms,
        status: evaluate_quota_status(Some(used_fraction), request_succeeded),
        model_scope: None,
        tier: None,
    })
}

fn parse_retry_after_header_ms(headers: &BTreeMap<String, String>) -> Option<u64> {
    if let Some(raw_ms) = get_header_ci(headers, "retry-after-ms") {
        if let Some(ms) = parse_u64_header(raw_ms) {
            return Some(ms);
        }
    }
    if let Some(raw_secs) = get_header_ci(headers, "retry-after") {
        if let Some(secs) = parse_u64_header(raw_secs) {
            return Some(secs.saturating_mul(1_000));
        }
        if let Some(ms) = parse_openai_duration_ms(raw_secs) {
            return Some(ms);
        }
    }
    None
}

fn parse_reset_timestamp_ms(raw: &str, now_unix_ms: u64, default_millis: bool) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_HEADER_VALUE_BYTES {
        return None;
    }
    if let Some(duration_ms) = parse_openai_duration_ms(trimmed) {
        return Some(now_unix_ms.saturating_add(duration_ms));
    }
    let (whole, frac, frac_scale, rest) = take_decimal_number(trimmed)?;
    if !rest.is_empty() {
        return None;
    }
    let whole_u64 = u64::try_from(whole).ok()?;
    if whole_u64 >= EPOCH_MS_THRESHOLD {
        return Some(whole_u64);
    }
    if !default_millis && whole_u64 >= EPOCH_SECONDS_THRESHOLD {
        return Some(whole_u64.saturating_mul(1_000));
    }
    let scale_ms: u128 = if default_millis { 1 } else { 1_000 };
    let whole_ms = whole.checked_mul(scale_ms)?;
    let frac_ms = if frac > 0 && frac_scale > 0 {
        frac.checked_mul(scale_ms)?.checked_add(frac_scale / 2)? / frac_scale
    } else {
        0
    };
    let delta_ms = u64::try_from(whole_ms.saturating_add(frac_ms)).unwrap_or(u64::MAX);
    Some(now_unix_ms.saturating_add(delta_ms))
}

fn parse_epoch_header_ms(raw: &str) -> Option<u64> {
    let value = parse_u64_header(raw)?;
    if value == 0 {
        return None;
    }
    if value >= EPOCH_MS_THRESHOLD {
        Some(value)
    } else {
        Some(value.saturating_mul(1_000))
    }
}

fn parse_u64_header(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_HEADER_VALUE_BYTES {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn parse_nonneg_f64_header(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_HEADER_VALUE_BYTES {
        return None;
    }
    let parsed = trimmed.parse::<f64>().ok()?;
    (parsed.is_finite() && parsed >= 0.0).then_some(parsed)
}

fn get_header_ci<'a>(headers: &'a BTreeMap<String, String>, target: &str) -> Option<&'a str> {
    if let Some(exact) = headers.get(target) {
        return Some(exact.as_str());
    }
    headers
        .iter()
        .find_map(|(name, value)| name.eq_ignore_ascii_case(target).then_some(value.as_str()))
}
