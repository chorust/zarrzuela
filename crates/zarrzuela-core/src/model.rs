//! Core domain types, validation invariants, sanitized errors, reports, and replay manifests.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default per-scan working memory budget (256 MiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: u64 = 268_435_456;

/// Supported replay manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Maximum length of a sanitized public error message (in Unicode scalar values).
const MAX_ERROR_MESSAGE_CHARS: usize = 1024;

/// Typed error codes exposed by the SQL and host contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidSelection,
    UnknownSource,
    UnsupportedLayout,
    Unavailable,
    AccessDenied,
    SourceChanged,
    CorruptData,
    Transport,
    BudgetExceeded,
    Cancelled,
    PinRequired,
    InvalidManifest,
}

impl ErrorCode {
    /// Returns the canonical snake_case wire/SQL error code string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidSelection => "invalid_selection",
            Self::UnknownSource => "unknown_source",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::Unavailable => "unavailable",
            Self::AccessDenied => "access_denied",
            Self::SourceChanged => "source_changed",
            Self::CorruptData => "corrupt_data",
            Self::Transport => "transport",
            Self::BudgetExceeded => "budget_exceeded",
            Self::Cancelled => "cancelled",
            Self::PinRequired => "pin_required",
            Self::InvalidManifest => "invalid_manifest",
        }
    }

    /// Parses a canonical snake_case error code.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "invalid_selection" => Some(Self::InvalidSelection),
            "unknown_source" => Some(Self::UnknownSource),
            "unsupported_layout" => Some(Self::UnsupportedLayout),
            "unavailable" => Some(Self::Unavailable),
            "access_denied" => Some(Self::AccessDenied),
            "source_changed" => Some(Self::SourceChanged),
            "corrupt_data" => Some(Self::CorruptData),
            "transport" => Some(Self::Transport),
            "budget_exceeded" => Some(Self::BudgetExceeded),
            "cancelled" => Some(Self::Cancelled),
            "pin_required" => Some(Self::PinRequired),
            "invalid_manifest" => Some(Self::InvalidManifest),
            _ => None,
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sanitized domain error safe to expose across FFI, SQL, and execution reports.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZarrzuelaError {
    code: ErrorCode,
    message: String,
}

impl ZarrzuelaError {
    /// Constructs an error while sanitizing the message for credentials and control characters.
    #[must_use]
    pub fn new(code: ErrorCode, message: impl AsRef<str>) -> Self {
        Self {
            code,
            message: sanitize_message(message.as_ref()),
        }
    }

    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        self.code
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    #[must_use]
    pub fn invalid_selection(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::InvalidSelection, message)
    }

    #[must_use]
    pub fn unknown_source(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::UnknownSource, message)
    }

    #[must_use]
    pub fn unsupported_layout(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::UnsupportedLayout, message)
    }

    #[must_use]
    pub fn unavailable(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::Unavailable, message)
    }

    #[must_use]
    pub fn access_denied(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::AccessDenied, message)
    }

    #[must_use]
    pub fn source_changed(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::SourceChanged, message)
    }

    #[must_use]
    pub fn corrupt_data(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::CorruptData, message)
    }

    #[must_use]
    pub fn transport(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::Transport, message)
    }

    #[must_use]
    pub fn budget_exceeded(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::BudgetExceeded, message)
    }

    #[must_use]
    pub fn cancelled(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::Cancelled, message)
    }

    #[must_use]
    pub fn pin_required(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::PinRequired, message)
    }

    #[must_use]
    pub fn invalid_manifest(message: impl AsRef<str>) -> Self {
        Self::new(ErrorCode::InvalidManifest, message)
    }
}

impl fmt::Debug for ZarrzuelaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZarrzuelaError")
            .field("code", &self.code)
            .field("message", &self.message)
            .finish()
    }
}

impl fmt::Display for ZarrzuelaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ZarrzuelaError {}

/// Strips credentials, signed query strings, auth headers, private credential file paths,
/// and control characters from an arbitrary string, bounding its output length.
#[must_use]
pub fn sanitize_message(raw: &str) -> String {
    let mut s = redact_uri_userinfo(raw);
    s = redact_bearer_and_auth_headers(&s);
    s = redact_secret_kv_pairs(&s);
    s = redact_google_oauth_tokens(&s);
    s = redact_credential_paths(&s);

    let single_line: String = s
        .chars()
        .map(|c| {
            if c.is_control() || c == '\u{2028}' || c == '\u{2029}' {
                ' '
            } else {
                c
            }
        })
        .collect();

    let trimmed = single_line.trim();
    if trimmed.chars().count() > MAX_ERROR_MESSAGE_CHARS {
        let mut out: String = trimmed.chars().take(MAX_ERROR_MESSAGE_CHARS - 3).collect();
        out.push_str("...");
        out
    } else {
        trimmed.to_owned()
    }
}

/// Strips query strings, fragments, and URI userinfo from an object key or identifier.
#[must_use]
pub fn sanitize_object_key(raw: &str) -> String {
    let no_query = raw.split(['?', '#']).next().unwrap_or("");
    let redacted = redact_uri_userinfo(no_query);
    sanitize_message(&redacted)
}

fn redact_uri_userinfo(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(scheme_pos) = rest.find("://") {
        let after_scheme = &rest[scheme_pos + 3..];
        let authority_end = after_scheme
            .find(['/', '?', '#', ' ', '\t', '"', '\'', ')', ']'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if let Some(at_pos) = authority.rfind('@') {
            out.push_str(&rest[..scheme_pos + 3]);
            out.push_str("[REDACTED]@");
            out.push_str(&authority[at_pos + 1..]);
            rest = &after_scheme[authority_end..];
        } else {
            out.push_str(&rest[..scheme_pos + 3 + authority_end]);
            rest = &after_scheme[authority_end..];
        }
    }
    out.push_str(rest);
    out
}

fn redact_bearer_and_auth_headers(input: &str) -> String {
    let mut out = input.to_owned();
    for prefix in ["authorization:", "proxy-authorization:"] {
        out = redact_header_line(&out, prefix);
    }
    for scheme in ["bearer ", "basic "] {
        out = redact_after_token_ci(&out, scheme);
    }
    out
}

fn redact_header_line(input: &str, prefix_lower: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    while let Some(rel) = lower[cursor..].find(prefix_lower) {
        let start = cursor + rel;
        let val_start = start + prefix_lower.len();
        out.push_str(&input[cursor..val_start]);
        let after = &input[val_start..];
        let trimmed_ws = after.len() - after.trim_start_matches(' ').len();
        out.push_str(&after[..trimmed_ws]);
        let content = &after[trimmed_ws..];
        let end_rel = content
            .find(['\r', '\n', ',', ';', '"', '\'', ')', '}', ']'])
            .unwrap_or(content.len());
        out.push_str("[REDACTED]");
        cursor = val_start + trimmed_ws + end_rel;
    }
    out.push_str(&input[cursor..]);
    out
}

fn redact_after_token_ci(input: &str, prefix_lower: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    while let Some(rel) = lower[cursor..].find(prefix_lower) {
        let start = cursor + rel;
        let val_start = start + prefix_lower.len();
        let prev_ok = start == 0
            || !input[..start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if !prev_ok {
            out.push_str(&input[cursor..val_start]);
            cursor = val_start;
            continue;
        }
        out.push_str(&input[cursor..val_start]);
        let content = &input[val_start..];
        let end_rel = content
            .find(|c: char| {
                c.is_whitespace()
                    || matches!(c, '&' | ',' | ';' | '"' | '\'' | ')' | '}' | ']')
            })
            .unwrap_or(content.len());
        if end_rel > 0 {
            out.push_str("[REDACTED]");
        }
        cursor = val_start + end_rel;
    }
    out.push_str(&input[cursor..]);
    out
}

fn redact_secret_kv_pairs(input: &str) -> String {
    const SECRET_KEYS: &[&str] = &[
        "access_token",
        "refresh_token",
        "id_token",
        "client_secret",
        "private_key",
        "x-goog-signature",
        "x-goog-credential",
        "x-goog-security-token",
        "googleaccessid",
        "awsaccesskeyid",
        "signature",
        "policy",
        "expires",
        "x-amz-signature",
        "x-amz-security-token",
        "x-amz-credential",
        "token",
        "api_key",
        "apikey",
        "secret",
        "password",
        "key",
    ];

    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let bytes = lower.as_bytes();

    while i < input.len() {
        let mut matched: Option<usize> = None;
        for &key in SECRET_KEYS {
            if lower[i..].starts_with(key) {
                let prev_ok = i == 0
                    || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let mut sep_idx = i + key.len();
                if sep_idx < bytes.len()
                    && (bytes[sep_idx] == b'"' || bytes[sep_idx] == b'\'')
                {
                    sep_idx += 1;
                }
                while sep_idx < bytes.len() && bytes[sep_idx] == b' ' {
                    sep_idx += 1;
                }
                let next_ok = sep_idx < bytes.len()
                    && (bytes[sep_idx] == b'=' || bytes[sep_idx] == b':');
                if prev_ok && next_ok {
                    matched = Some(sep_idx);
                    break;
                }
            }
        }
        if let Some(sep_idx) = matched {
            let mut val_start = sep_idx + 1;
            out.push_str(&input[i..val_start]);
            while val_start < bytes.len() && bytes[val_start] == b' ' {
                out.push(' ');
                val_start += 1;
            }
            let quote = if val_start < bytes.len()
                && (bytes[val_start] == b'"' || bytes[val_start] == b'\'')
            {
                let q = bytes[val_start];
                out.push(q as char);
                val_start += 1;
                Some(q)
            } else {
                None
            };
            let rest = &input[val_start..];
            let end_rel = if let Some(q) = quote {
                rest.find(q as char).unwrap_or(rest.len())
            } else {
                rest.find(|c: char| {
                    c.is_whitespace()
                        || matches!(c, '&' | ',' | ';' | '"' | '\'' | ')' | '}' | ']' | '#')
                })
                .unwrap_or(rest.len())
            };
            out.push_str("[REDACTED]");
            i = val_start + end_rel;
            if quote.is_some() && i < input.len() {
                out.push(bytes[i] as char);
                i += 1;
            }
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_google_oauth_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    for prefix in ["ya29.", "1//0"] {
        let mut temp = String::with_capacity(input.len());
        let src = if cursor == 0 { input } else { &out };
        let mut pos = 0;
        while let Some(rel) = src[pos..].find(prefix) {
            let start = pos + rel;
            let end_rel = src[start..]
                .find(|c: char| {
                    !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
                })
                .unwrap_or(src.len() - start);
            temp.push_str(&src[pos..start]);
            temp.push_str("[REDACTED]");
            pos = start + end_rel;
        }
        temp.push_str(&src[pos..]);
        out = temp;
        cursor = 1;
    }
    out
}

fn redact_credential_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';') {
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let token_len = input[i..]
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';')
            })
            .unwrap_or(input.len() - i);
        let token = &input[i..i + token_len];
        let lower = token.to_ascii_lowercase();
        let looks_like_path = lower.contains('/') || lower.contains('\\');
        let is_cred_file = lower.ends_with("application_default_credentials.json")
            || lower.ends_with(".credentials.json")
            || (lower.ends_with(".json")
                && lower
                    .rsplit(['/', '\\'])
                    .next()
                    .is_some_and(|name| name.contains("adc") || name.contains("service-account")));
        if looks_like_path && is_cred_file {
            out.push_str("[REDACTED_PATH]");
        } else {
            out.push_str(token);
        }
        i += token_len;
    }
    out
}

/// Checks whether a string contains embedded URI credentials or signed query parameters.
#[must_use]
pub fn contains_credential_material(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if let Some(scheme_pos) = raw.find("://") {
        let after = &raw[scheme_pos + 3..];
        let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
        if after[..auth_end].contains('@') {
            return true;
        }
    }
    for marker in [
        "access_token=",
        "refresh_token=",
        "client_secret=",
        "x-goog-signature=",
        "x-goog-credential=",
        "x-goog-security-token=",
        "googleaccessid=",
        "signature=",
        "awsaccesskeyid=",
        "x-amz-signature=",
        "ya29.",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

/// Validates a relative store path or object key, rejecting absolute paths, traversal,
/// backslashes, empty segments, query strings, fragments, and control characters.
pub fn validate_relative_key(raw: &str, err_code: ErrorCode) -> Result<(), ZarrzuelaError> {
    if raw.is_empty() {
        return Err(ZarrzuelaError::new(err_code, "path must not be empty"));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(ZarrzuelaError::new(
            err_code,
            "path must be relative, not absolute",
        ));
    }
    if raw.contains('\\') {
        return Err(ZarrzuelaError::new(
            err_code,
            "path must not contain backslashes",
        ));
    }
    if raw.contains(['?', '#']) {
        return Err(ZarrzuelaError::new(
            err_code,
            "path must not contain query or fragment delimiters",
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(ZarrzuelaError::new(
            err_code,
            "path must not contain control characters",
        ));
    }
    if raw.contains("://") {
        return Err(ZarrzuelaError::new(
            err_code,
            "path must be store-relative, not a URI",
        ));
    }
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(ZarrzuelaError::new(
                err_code,
                "path must not contain empty or traversal segments",
            ));
        }
    }
    Ok(())
}

/// Validated relative path to a Zarr array (or group + array) inside a store root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ArrayPath(String);

impl ArrayPath {
    /// Parses and validates a relative array path.
    pub fn parse(raw: &str) -> Result<Self, ZarrzuelaError> {
        validate_relative_key(raw, ErrorCode::InvalidSelection)?;
        Ok(Self(raw.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ArrayPath {
    type Error = ZarrzuelaError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<ArrayPath> for String {
    fn from(value: ArrayPath) -> Self {
        value.0
    }
}

impl fmt::Display for ArrayPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Supported query source forms: local store root, GCS store root, or catalog collection ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceSpec {
    LocalPath { path: String },
    GcsUri { bucket: String, prefix: String },
    Collection { id: String },
}

impl SourceSpec {
    /// Parses and validates a SQL `source` string.
    pub fn parse(raw: &str) -> Result<Self, ZarrzuelaError> {
        if raw.is_empty() {
            return Err(ZarrzuelaError::invalid_selection("source must not be empty"));
        }
        if raw.chars().any(char::is_control) {
            return Err(ZarrzuelaError::invalid_selection(
                "source must not contain control characters",
            ));
        }
        if contains_credential_material(raw) {
            return Err(ZarrzuelaError::access_denied(
                "credential-bearing source URIs are rejected",
            ));
        }

        if let Some(id) = raw.strip_prefix("collection:") {
            if id.is_empty()
                || id.contains(['/', '\\', '?', '#', ' '])
                || id == "."
                || id == ".."
            {
                return Err(ZarrzuelaError::invalid_selection(
                    "invalid collection identifier",
                ));
            }
            return Ok(Self::Collection { id: id.to_owned() });
        }

        if let Some(rest) = raw.strip_prefix("gs://") {
            if rest.contains(['?', '#']) {
                return Err(ZarrzuelaError::invalid_selection(
                    "gs:// source must not contain query or fragment delimiters",
                ));
            }
            if rest.contains('\\') {
                return Err(ZarrzuelaError::invalid_selection(
                    "gs:// source must not contain backslashes",
                ));
            }
            let (bucket, prefix) = match rest.split_once('/') {
                Some((b, p)) => (b, p.trim_end_matches('/')),
                None => (rest, ""),
            };
            if bucket.is_empty()
                || bucket.contains('@')
                || !bucket.chars().all(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
                })
            {
                return Err(ZarrzuelaError::invalid_selection("invalid GCS bucket name"));
            }
            if !prefix.is_empty() {
                for seg in prefix.split('/') {
                    if seg.is_empty() || seg == "." || seg == ".." {
                        return Err(ZarrzuelaError::invalid_selection(
                            "gs:// prefix must not contain empty or traversal segments",
                        ));
                    }
                }
            }
            return Ok(Self::GcsUri {
                bucket: bucket.to_owned(),
                prefix: prefix.to_owned(),
            });
        }

        if let Some(scheme_pos) = raw.find("://") {
            let scheme = &raw[..scheme_pos];
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported source scheme '{scheme}'"
            )));
        }

        Ok(Self::LocalPath {
            path: raw.to_owned(),
        })
    }

    /// Returns a canonical credential-free string representation of the source.
    #[must_use]
    pub fn canonical_string(&self) -> String {
        match self {
            Self::LocalPath { path } => path.clone(),
            Self::GcsUri { bucket, prefix } => {
                if prefix.is_empty() {
                    format!("gs://{bucket}")
                } else {
                    format!("gs://{bucket}/{prefix}")
                }
            }
            Self::Collection { id } => format!("collection:{id}"),
        }
    }
}

/// Optimization objective for candidate and read strategy ranking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    #[default]
    Auto,
    Bandwidth,
}

impl Objective {
    pub fn parse(raw: &str) -> Result<Self, ZarrzuelaError> {
        match raw {
            "auto" => Ok(Self::Auto),
            "bandwidth" => Ok(Self::Bandwidth),
            other => Err(ZarrzuelaError::invalid_selection(format!(
                "unsupported objective '{other}'; expected 'auto' or 'bandwidth'"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bandwidth => "bandwidth",
        }
    }
}

impl fmt::Display for Objective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Positive per-scan working memory limit in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u64", into = "u64")]
pub struct MemoryBudget(u64);

impl MemoryBudget {
    pub const DEFAULT: Self = Self(DEFAULT_MEMORY_BUDGET_BYTES);

    pub fn new(bytes: u64) -> Result<Self, ZarrzuelaError> {
        if bytes == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "memory_bytes must be positive",
            ));
        }
        Ok(Self(bytes))
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u64> for MemoryBudget {
    type Error = ZarrzuelaError;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<MemoryBudget> for u64 {
    fn from(value: MemoryBudget) -> Self {
        value.0
    }
}

/// Zero-based half-open index interval `[start, stop)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SliceRange {
    pub start: i64,
    pub stop: i64,
}

impl SliceRange {
    pub fn new(start: i64, stop: i64) -> Result<Self, ZarrzuelaError> {
        if start < 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "slice start must be non-negative",
            ));
        }
        if stop < start {
            return Err(ZarrzuelaError::invalid_selection(
                "slice stop must be greater than or equal to start",
            ));
        }
        Ok(Self { start, stop })
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.start == self.stop
    }

    #[must_use]
    pub fn len(self) -> u64 {
        self.stop.abs_diff(self.start)
    }
}

/// Ordered point index tuples over distinct named axes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointSelection {
    pub axes: Vec<String>,
    pub points: Vec<Vec<i64>>,
}

impl PointSelection {
    pub fn new(axes: Vec<String>, points: Vec<Vec<i64>>) -> Result<Self, ZarrzuelaError> {
        if axes.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "point_axes must not be empty",
            ));
        }
        let mut seen = BTreeSet::new();
        for axis in &axes {
            if axis.is_empty() {
                return Err(ZarrzuelaError::invalid_selection(
                    "point_axes must not contain empty axis names",
                ));
            }
            if !seen.insert(axis.as_str()) {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "duplicate axis '{axis}' in point_axes"
                )));
            }
        }
        for (idx, tuple) in points.iter().enumerate() {
            if tuple.len() != axes.len() {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "point tuple {idx} has length {}, expected {}",
                    tuple.len(),
                    axes.len()
                )));
            }
            if tuple.iter().any(|&v| v < 0) {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "point tuple {idx} contains negative index"
                )));
            }
        }
        Ok(Self { axes, points })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// Longitude-first geographic coordinate pair in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LonLat {
    pub lon: f64,
    pub lat: f64,
}

impl LonLat {
    pub fn new(lon: f64, lat: f64) -> Result<Self, ZarrzuelaError> {
        if !lon.is_finite() || !lat.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "location coordinates must be finite",
            ));
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err(ZarrzuelaError::invalid_selection(
                "latitude must be within [-90, 90] degrees",
            ));
        }
        Ok(Self { lon, lat })
    }
}

/// Geographic bounding box `[west, south, east, north]`.
/// `west > east` denotes a seam-crossing box in the caller's longitude convention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

impl BBox {
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self, ZarrzuelaError> {
        if !west.is_finite() || !south.is_finite() || !east.is_finite() || !north.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "bbox coordinates must be finite",
            ));
        }
        if !(-90.0..=90.0).contains(&south) || !(-90.0..=90.0).contains(&north) {
            return Err(ZarrzuelaError::invalid_selection(
                "bbox latitudes must be within [-90, 90] degrees",
            ));
        }
        if north < south {
            return Err(ZarrzuelaError::invalid_selection(
                "bbox north must be greater than or equal to south",
            ));
        }
        Ok(Self {
            west,
            south,
            east,
            north,
        })
    }

    #[must_use]
    pub fn crosses_seam(self) -> bool {
        self.west > self.east
    }

    #[must_use]
    pub fn is_full_longitude(self) -> bool {
        self.east >= self.west && (self.east - self.west) >= 360.0
    }
}

/// Parses a UTC timestamp requiring an explicit trailing `Z` (RFC 3339).
pub fn parse_utc_z(raw: &str) -> Result<DateTime<Utc>, ZarrzuelaError> {
    if !raw.ends_with('Z') {
        return Err(ZarrzuelaError::invalid_selection(
            "UTC timestamp must end with 'Z'",
        ));
    }
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| ZarrzuelaError::invalid_selection(format!("invalid UTC timestamp: {e}")))
}

/// Formats a UTC timestamp using canonical RFC 3339 `Z` representation.
#[must_use]
pub fn format_utc_z(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

/// Half-open UTC time interval `[start, stop)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimeRange {
    pub start: DateTime<Utc>,
    pub stop: DateTime<Utc>,
}

impl TimeRange {
    pub fn new(start: DateTime<Utc>, stop: DateTime<Utc>) -> Result<Self, ZarrzuelaError> {
        if stop < start {
            return Err(ZarrzuelaError::invalid_selection(
                "time_range stop must be greater than or equal to start",
            ));
        }
        Ok(Self { start, stop })
    }

    pub fn parse_pair(start: &str, stop: &str) -> Result<Self, ZarrzuelaError> {
        Self::new(parse_utc_z(start)?, parse_utc_z(stop)?)
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.start == self.stop
    }
}

/// Half-open forecast lead-hour interval `[start, stop)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LeadRange {
    pub start: i64,
    pub stop: i64,
}

impl LeadRange {
    pub fn new(start: i64, stop: i64) -> Result<Self, ZarrzuelaError> {
        if start < 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "lead_range start must be non-negative",
            ));
        }
        if stop < start {
            return Err(ZarrzuelaError::invalid_selection(
                "lead_range stop must be greater than or equal to start",
            ));
        }
        Ok(Self { start, stop })
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.start == self.stop
    }
}

/// Requested output column projection.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "columns", rename_all = "snake_case")]
pub enum Projection {
    #[default]
    All,
    Columns(Vec<String>),
}

impl Projection {
    pub fn columns(columns: Vec<String>) -> Result<Self, ZarrzuelaError> {
        let mut seen = BTreeSet::new();
        for name in &columns {
            if name.is_empty() {
                return Err(ZarrzuelaError::invalid_selection(
                    "projection column name must not be empty",
                ));
            }
            if !seen.insert(name.as_str()) {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "duplicate projection column '{name}'"
                )));
            }
        }
        Ok(Self::Columns(columns))
    }

    #[must_use]
    pub fn is_empty_projection(&self) -> bool {
        matches!(self, Self::Columns(cols) if cols.is_empty())
    }

    #[must_use]
    pub fn includes(&self, column: &str) -> bool {
        match self {
            Self::All => true,
            Self::Columns(cols) => cols.iter().any(|c| c == column),
        }
    }
}

/// Validated scan request parameters shared by planning, preview, and execution.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanRequest {
    pub source: SourceSpec,
    pub array_path: ArrayPath,
    pub catalog: Option<String>,
    pub asset: Option<String>,
    pub slices: BTreeMap<String, SliceRange>,
    pub point_selection: Option<PointSelection>,
    pub locations: Option<Vec<LonLat>>,
    pub bbox: Option<BBox>,
    pub time_range: Option<TimeRange>,
    pub level: Option<f64>,
    pub allow_preliminary: bool,
    pub init_time: Option<DateTime<Utc>>,
    pub lead_range: Option<LeadRange>,
    pub projection: Projection,
    pub memory_budget: MemoryBudget,
    pub objective: Objective,
    pub version_manifest: Option<String>,
}

impl ScanRequest {
    /// Creates a minimal direct or collection request with default settings.
    #[must_use]
    pub fn new(source: SourceSpec, array_path: ArrayPath) -> Self {
        Self {
            source,
            array_path,
            catalog: None,
            asset: None,
            slices: BTreeMap::new(),
            point_selection: None,
            locations: None,
            bbox: None,
            time_range: None,
            level: None,
            allow_preliminary: false,
            init_time: None,
            lead_range: None,
            projection: Projection::All,
            memory_budget: MemoryBudget::DEFAULT,
            objective: Objective::Auto,
            version_manifest: None,
        }
    }

    /// Validates cross-field request invariants according to the SQL contract.
    pub fn validate(&self) -> Result<(), ZarrzuelaError> {
        let is_collection = matches!(self.source, SourceSpec::Collection { .. });
        if (self.catalog.is_some() || self.asset.is_some()) && !is_collection {
            return Err(ZarrzuelaError::invalid_selection(
                "catalog and asset arguments are only valid in collection mode",
            ));
        }
        if let Some(asset) = &self.asset
            && asset.is_empty()
        {
            return Err(ZarrzuelaError::invalid_selection(
                "asset identifier must not be empty",
            ));
        }
        if let Some(catalog) = &self.catalog
            && catalog.is_empty()
        {
            return Err(ZarrzuelaError::invalid_selection(
                "catalog path must not be empty",
            ));
        }
        if let Some(level) = self.level
            && !level.is_finite()
        {
            return Err(ZarrzuelaError::invalid_selection("level must be finite"));
        }

        if let Some(manifest) = &self.version_manifest
            && manifest.is_empty()
        {
            return Err(ZarrzuelaError::invalid_manifest(
                "version_manifest path must not be empty",
            ));
        }

        // Validate nested selectors in case fields were constructed directly.
        for (axis, range) in &self.slices {
            if axis.is_empty() {
                return Err(ZarrzuelaError::invalid_selection(
                    "slice axis name must not be empty",
                ));
            }
            SliceRange::new(range.start, range.stop)?;
        }
        if let Some(ps) = &self.point_selection {
            PointSelection::new(ps.axes.clone(), ps.points.clone())?;
            for axis in &ps.axes {
                if self.slices.contains_key(axis) {
                    return Err(ZarrzuelaError::invalid_selection(format!(
                        "axis '{axis}' assigned in both slices and point_axes"
                    )));
                }
            }
        }
        if let Some(locs) = &self.locations {
            for loc in locs {
                LonLat::new(loc.lon, loc.lat)?;
            }
        }
        if let Some(bbox) = self.bbox {
            BBox::new(bbox.west, bbox.south, bbox.east, bbox.north)?;
        }
        if let Some(tr) = self.time_range {
            TimeRange::new(tr.start, tr.stop)?;
        }
        if let Some(lr) = self.lead_range {
            LeadRange::new(lr.start, lr.stop)?;
        }
        if self.memory_budget.bytes() == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "memory_bytes must be positive",
            ));
        }
        if let Projection::Columns(cols) = &self.projection {
            Projection::columns(cols.clone())?;
        }

        let has_index_mode = !self.slices.is_empty() || self.point_selection.is_some();
        let has_coord_spatial = self.locations.is_some() || self.bbox.is_some();
        let has_era5_args = self.time_range.is_some();
        let has_wn3_args = self.init_time.is_some() || self.lead_range.is_some();
        let has_coord_mode =
            has_coord_spatial || has_era5_args || has_wn3_args || self.level.is_some();

        if has_index_mode && has_coord_mode {
            return Err(ZarrzuelaError::invalid_selection(
                "cannot mix index selectors with coordinate product selectors",
            ));
        }
        if self.locations.is_some() && self.bbox.is_some() {
            return Err(ZarrzuelaError::invalid_selection(
                "locations and bbox are mutually exclusive",
            ));
        }
        if (has_era5_args || self.allow_preliminary) && has_wn3_args {
            return Err(ZarrzuelaError::invalid_selection(
                "cannot mix time_range/allow_preliminary with init_time/lead_range",
            ));
        }
        if self.init_time.is_some() != self.lead_range.is_some() {
            return Err(ZarrzuelaError::invalid_selection(
                "init_time and lead_range must be supplied together",
            ));
        }
        if has_coord_mode && !has_coord_spatial {
            return Err(ZarrzuelaError::invalid_selection(
                "coordinate mode requires exactly one of locations or bbox",
            ));
        }
        if has_coord_spatial && self.time_range.is_none() && self.init_time.is_none() {
            return Err(ZarrzuelaError::invalid_selection(
                "coordinate mode requires time_range or init_time/lead_range",
            ));
        }

        Ok(())
    }

    #[must_use]
    pub fn is_index_mode(&self) -> bool {
        !self.slices.is_empty() || self.point_selection.is_some()
    }

    #[must_use]
    pub fn is_coordinate_mode(&self) -> bool {
        self.locations.is_some() || self.bbox.is_some()
    }
}

/// Supported Zarr storage numeric data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
}

impl DType {
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 | Self::Float16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 => 8,
        }
    }

    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Float16 | Self::Float32 | Self::Float64)
    }

    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64 | Self::Float16 | Self::Float32 | Self::Float64
        )
    }

    /// Maps the array storage dtype to its exposed DuckDB column type.
    /// Packed values (`scale_factor` / `add_offset`) always decode to `DOUBLE`.
    #[must_use]
    pub const fn column_type(self, packed: bool) -> ColumnType {
        if packed {
            return ColumnType::Double;
        }
        match self {
            Self::Bool => ColumnType::Boolean,
            Self::Int8 => ColumnType::TinyInt,
            Self::Int16 => ColumnType::SmallInt,
            Self::Int32 => ColumnType::Integer,
            Self::Int64 => ColumnType::BigInt,
            Self::UInt8 => ColumnType::UTinyInt,
            Self::UInt16 => ColumnType::USmallInt,
            Self::UInt32 => ColumnType::UInteger,
            Self::UInt64 => ColumnType::UBigInt,
            Self::Float16 | Self::Float32 => ColumnType::Float,
            Self::Float64 => ColumnType::Double,
        }
    }
}

/// DuckDB SQL column types exposed by `zarrzuela_scan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ColumnType {
    Boolean,
    TinyInt,
    SmallInt,
    Integer,
    BigInt,
    UTinyInt,
    USmallInt,
    UInteger,
    UBigInt,
    Float,
    Double,
    Varchar,
    TimestampTz,
}

impl ColumnType {
    #[must_use]
    pub const fn duckdb_name(self) -> &'static str {
        match self {
            Self::Boolean => "BOOLEAN",
            Self::TinyInt => "TINYINT",
            Self::SmallInt => "SMALLINT",
            Self::Integer => "INTEGER",
            Self::BigInt => "BIGINT",
            Self::UTinyInt => "UTINYINT",
            Self::USmallInt => "USMALLINT",
            Self::UInteger => "UINTEGER",
            Self::UBigInt => "UBIGINT",
            Self::Float => "FLOAT",
            Self::Double => "DOUBLE",
            Self::Varchar => "VARCHAR",
            Self::TimestampTz => "TIMESTAMPTZ",
        }
    }
}

/// Single output column definition.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColumnDef {
    pub name: String,
    pub col_type: ColumnType,
    pub nullable: bool,
}

impl ColumnDef {
    #[must_use]
    pub fn new(name: impl Into<String>, col_type: ColumnType, nullable: bool) -> Self {
        Self {
            name: name.into(),
            col_type,
            nullable,
        }
    }
}

/// Validated, unambiguous scan output schema with deterministic SHA-256 fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSchema {
    columns: Vec<ColumnDef>,
    fingerprint: String,
}

impl OutputSchema {
    pub fn new(columns: Vec<ColumnDef>) -> Result<Self, ZarrzuelaError> {
        let mut seen = BTreeSet::new();
        for col in &columns {
            if col.name.is_empty() {
                return Err(ZarrzuelaError::invalid_selection(
                    "output column name must not be empty",
                ));
            }
            if !seen.insert(col.name.as_str()) {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "ambiguous duplicate output column '{}'",
                    col.name
                )));
            }
        }
        let fingerprint = compute_schema_fingerprint(&columns);
        Ok(Self {
            columns,
            fingerprint,
        })
    }

    #[must_use]
    pub fn columns(&self) -> &[ColumnDef] {
        &self.columns
    }

    #[must_use]
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }
}

fn compute_schema_fingerprint(columns: &[ColumnDef]) -> String {
    let mut hasher = Sha256::new();
    for col in columns {
        let name_bytes = col.name.as_bytes();
        hasher.update((name_bytes.len() as u64).to_le_bytes());
        hasher.update(name_bytes);
        hasher.update(col.col_type.duckdb_name().as_bytes());
        hasher.update([u8::from(col.nullable)]);
        hasher.update([0xff]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Sanitized logical and physical identity of a resolved source asset.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceIdentity {
    pub collection_id: Option<String>,
    pub asset_id: Option<String>,
    pub canonical_source: String,
}

impl SourceIdentity {
    pub fn new(
        collection_id: Option<String>,
        asset_id: Option<String>,
        canonical_source: String,
    ) -> Result<Self, ZarrzuelaError> {
        if canonical_source.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "canonical_source must not be empty",
            ));
        }
        if contains_credential_material(&canonical_source) {
            return Err(ZarrzuelaError::access_denied(
                "credential-bearing canonical source rejected",
            ));
        }
        Ok(Self {
            collection_id,
            asset_id,
            canonical_source,
        })
    }
}

/// Role of an object recorded in a scan's version evidence and manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectRole {
    Metadata,
    Coordinate,
    Publication,
    Measurement,
}

/// Presence state of an object at observation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObjectState {
    Present,
    FillAbsent,
}

/// Local filesystem identity verified before and after positional reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileIdentity {
    pub device: u64,
    pub inode: u64,
    pub len: u64,
    pub mtime_secs: i64,
    pub mtime_nanos: u32,
    pub ctime_secs: i64,
    pub ctime_nanos: u32,
}

/// Version identity for either a GCS object or a local file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "backend", content = "value", rename_all = "snake_case")]
pub enum ObjectVersion {
    GcsGeneration(String),
    Local(FileIdentity),
}

impl ObjectVersion {
    /// Creates a validated decimal-string GCS object generation.
    pub fn gcs_generation(raw: impl Into<String>) -> Result<Self, ZarrzuelaError> {
        let s = raw.into();
        if !is_decimal_generation(&s) {
            return Err(ZarrzuelaError::invalid_manifest(
                "GCS generation must be a non-empty ASCII decimal string",
            ));
        }
        Ok(Self::GcsGeneration(s))
    }

    #[must_use]
    pub fn as_version_string(&self) -> String {
        match self {
            Self::GcsGeneration(g) => g.clone(),
            Self::Local(id) => format!(
                "dev={}:ino={}:len={}:mtime={}.{}:ctime={}.{}",
                id.device,
                id.inode,
                id.len,
                id.mtime_secs,
                id.mtime_nanos,
                id.ctime_secs,
                id.ctime_nanos
            ),
        }
    }
}

#[must_use]
pub fn is_decimal_generation(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit())
}

/// Terminal execution status stored in `zarrzuela_reports()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatus {
    Complete,
    Failed,
    Cancelled,
    Stopped,
}

impl ExecutionStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Stopped => "stopped",
        }
    }
}

impl fmt::Display for ExecutionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row returned by `zarrzuela_plan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanCandidateRow {
    pub asset_id: String,
    pub strategy: String,
    pub reason: String,
    pub eligible: bool,
    pub selected: bool,
    pub uncertain: bool,
    pub estimated_ms: Option<f64>,
    pub requests: Option<u64>,
    pub wire_bytes: Option<u64>,
    pub decoded_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub preview_requests: u64,
    pub preview_bytes: u64,
    pub objective: Objective,
    pub profile_json: String,
    pub decision_reason: String,
}

/// Cache telemetry for a single cache layer.
/// Invariant: when `enabled == false`, all numeric counts must be zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLayerStats {
    pub enabled: bool,
    pub hits: u64,
    pub misses: u64,
    pub resident_before: u64,
}

impl CacheLayerStats {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            hits: 0,
            misses: 0,
            resident_before: 0,
        }
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.enabled || (self.hits == 0 && self.misses == 0 && self.resident_before == 0)
    }
}

/// Per-layer cache telemetry covering all five required prefixes in `zarrzuela_reports()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub metadata: CacheLayerStats,
    pub coordinate: CacheLayerStats,
    pub index: CacheLayerStats,
    pub compressed: CacheLayerStats,
    pub decoded: CacheLayerStats,
}

impl CacheStats {
    #[must_use]
    pub const fn all_disabled() -> Self {
        Self {
            metadata: CacheLayerStats::disabled(),
            coordinate: CacheLayerStats::disabled(),
            index: CacheLayerStats::disabled(),
            compressed: CacheLayerStats::disabled(),
            decoded: CacheLayerStats::disabled(),
        }
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.metadata.is_valid()
            && self.coordinate.is_valid()
            && self.index.is_valid()
            && self.compressed.is_valid()
            && self.decoded.is_valid()
    }
}

/// Sanitized terminal execution report corresponding to one row of `zarrzuela_reports()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionReport {
    pub execution_id: u64,
    pub status: ExecutionStatus,
    pub asset_id: Option<String>,
    pub strategy: Option<String>,
    pub versions_json: String,
    pub error_code: Option<ErrorCode>,
    pub requests: u64,
    pub retries: u64,
    pub metadata_bytes: u64,
    pub index_bytes: u64,
    pub payload_bytes: u64,
    pub extra_bytes: u64,
    pub failed_bytes: u64,
    pub decoded_bytes: u64,
    pub unique_decodes: u64,
    pub peak_bytes: u64,
    pub first_batch_ms: Option<f64>,
    pub elapsed_ms: f64,
    pub objective: Objective,
    pub profile_json: String,
    pub decision_reason: String,
    pub manifest_json: Option<String>,
    pub cache: CacheStats,
    /// Overlapping subtotal summing all response bodies for measurement objects
    /// (including indices, failed attempts, gaps, and unused prefixes).
    /// Never add this to the disjoint byte categories.
    pub measurement_wire_bytes: u64,
}

impl ExecutionReport {
    /// Returns the checked sum of the five disjoint response-body byte categories.
    #[must_use]
    pub fn disjoint_wire_bytes(&self) -> Option<u64> {
        self.metadata_bytes
            .checked_add(self.index_bytes)
            .and_then(|v| v.checked_add(self.payload_bytes))
            .and_then(|v| v.checked_add(self.extra_bytes))
            .and_then(|v| v.checked_add(self.failed_bytes))
    }

    /// Verifies terminal report invariants required by the SQL contract.
    pub fn validate_invariants(&self) -> Result<(), ZarrzuelaError> {
        if self.status != ExecutionStatus::Complete && self.manifest_json.is_some() {
            return Err(ZarrzuelaError::invalid_manifest(
                "only complete scans may export a replay manifest",
            ));
        }
        if !self.cache.is_valid() {
            return Err(ZarrzuelaError::invalid_selection(
                "disabled cache layers must report zero counts",
            ));
        }
        if !self.elapsed_ms.is_finite() || self.elapsed_ms < 0.0 {
            return Err(ZarrzuelaError::invalid_selection(
                "elapsed_ms must be finite and non-negative",
            ));
        }
        if let Some(fb) = self.first_batch_ms
            && (!fb.is_finite() || fb < 0.0)
        {
            return Err(ZarrzuelaError::invalid_selection(
                "first_batch_ms must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Top-level JSON envelope written by DuckDB `COPY ... (FORMAT JSON, ARRAY false)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestEnvelope {
    pub manifest: VersionManifest,
}

/// Normalized selection recorded in a replay manifest.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestSelection {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slices: BTreeMap<String, SliceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_axes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Vec<i64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<LonLat>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<BBox>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_range: Option<[String; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
    #[serde(default)]
    pub allow_preliminary: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_range: Option<LeadRange>,
}

impl ManifestSelection {
    /// Captures normalized selection fields from a validated `ScanRequest`.
    #[must_use]
    pub fn from_request(req: &ScanRequest) -> Self {
        Self {
            slices: req.slices.clone(),
            point_axes: req.point_selection.as_ref().map(|p| p.axes.clone()),
            points: req.point_selection.as_ref().map(|p| p.points.clone()),
            locations: req.locations.clone(),
            bbox: req.bbox,
            time_range: req
                .time_range
                .map(|tr| [format_utc_z(tr.start), format_utc_z(tr.stop)]),
            level: req.level,
            allow_preliminary: req.allow_preliminary,
            init_time: req.init_time.map(format_utc_z),
            lead_range: req.lead_range,
        }
    }
}

/// One object dependency recorded inside a replay manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestObject {
    pub key: String,
    pub role: ObjectRole,
    pub state: ObjectState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_identity: Option<FileIdentity>,
}

impl ManifestObject {
    pub fn present(
        key: impl Into<String>,
        role: ObjectRole,
        size_bytes: u64,
        version: ObjectVersion,
    ) -> Result<Self, ZarrzuelaError> {
        let key = key.into();
        validate_relative_key(&key, ErrorCode::InvalidManifest)?;
        let (generation, file_identity) = match version {
            ObjectVersion::GcsGeneration(g) => {
                if !is_decimal_generation(&g) {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "GCS generation must be a decimal string",
                    ));
                }
                (Some(g), None)
            }
            ObjectVersion::Local(id) => (None, Some(id)),
        };
        Ok(Self {
            key,
            role,
            state: ObjectState::Present,
            size_bytes: Some(size_bytes),
            generation,
            file_identity,
        })
    }

    pub fn fill_absent(key: impl Into<String>, role: ObjectRole) -> Result<Self, ZarrzuelaError> {
        let key = key.into();
        validate_relative_key(&key, ErrorCode::InvalidManifest)?;
        Ok(Self {
            key,
            role,
            state: ObjectState::FillAbsent,
            size_bytes: None,
            generation: None,
            file_identity: None,
        })
    }

    pub fn validate(&self) -> Result<(), ZarrzuelaError> {
        validate_relative_key(&self.key, ErrorCode::InvalidManifest)?;
        match self.state {
            ObjectState::Present => {
                if self.size_bytes.is_none() {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "present manifest object must include size_bytes",
                    ));
                }
                match (&self.generation, &self.file_identity) {
                    (Some(g), None) => {
                        if !is_decimal_generation(g) {
                            return Err(ZarrzuelaError::invalid_manifest(
                                "GCS generation must be a non-empty decimal string",
                            ));
                        }
                    }
                    (None, Some(_)) => {}
                    (Some(_), Some(_)) => {
                        return Err(ZarrzuelaError::invalid_manifest(
                            "present manifest object cannot have both generation and file_identity",
                        ));
                    }
                    (None, None) => {
                        return Err(ZarrzuelaError::invalid_manifest(
                            "present manifest object must have generation or file_identity",
                        ));
                    }
                }
            }
            ObjectState::FillAbsent => {
                if self.size_bytes.is_some()
                    || self.generation.is_some()
                    || self.file_identity.is_some()
                {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "fill-absent manifest object must not carry size or version fields",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Replayable version manifest emitted only for complete, fully drained scans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionManifest {
    pub schema_version: u32,
    pub source: String,
    pub collection_id: Option<String>,
    pub asset_id: Option<String>,
    pub array_path: String,
    pub selection: ManifestSelection,
    pub projection: Vec<String>,
    pub objects: Vec<ManifestObject>,
}

impl VersionManifest {
    /// Validates manifest schema, path safety, uniqueness, and per-object fields.
    pub fn validate(&self) -> Result<(), ZarrzuelaError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "unsupported manifest schema_version {}",
                self.schema_version
            )));
        }
        if self.source.is_empty() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest source must not be empty",
            ));
        }
        if contains_credential_material(&self.source) {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest source must not contain credentials",
            ));
        }
        validate_relative_key(&self.array_path, ErrorCode::InvalidManifest)?;

        let mut proj_seen = BTreeSet::new();
        for col in &self.projection {
            if col.is_empty() {
                return Err(ZarrzuelaError::invalid_manifest(
                    "manifest projection contains empty column name",
                ));
            }
            if !proj_seen.insert(col.as_str()) {
                return Err(ZarrzuelaError::invalid_manifest(format!(
                    "manifest projection contains duplicate column '{col}'"
                )));
            }
        }

        for (axis, range) in &self.selection.slices {
            if axis.is_empty() {
                return Err(ZarrzuelaError::invalid_manifest(
                    "manifest slice axis name must not be empty",
                ));
            }
            SliceRange::new(range.start, range.stop)
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }
        if let (Some(axes), Some(pts)) = (&self.selection.point_axes, &self.selection.points) {
            PointSelection::new(axes.clone(), pts.clone())
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
            for axis in axes {
                if self.selection.slices.contains_key(axis) {
                    return Err(ZarrzuelaError::invalid_manifest(format!(
                        "manifest axis '{axis}' assigned in both slices and point_axes"
                    )));
                }
            }
        } else if self.selection.point_axes.is_some() != self.selection.points.is_some() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest point_axes and points must appear together",
            ));
        }
        if let Some([start, stop]) = &self.selection.time_range {
            TimeRange::parse_pair(start, stop)
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }
        if self.selection.init_time.is_some() != self.selection.lead_range.is_some() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest init_time and lead_range must appear together",
            ));
        }
        if let Some(init) = &self.selection.init_time {
            parse_utc_z(init).map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }
        if let Some(lr) = self.selection.lead_range {
            LeadRange::new(lr.start, lr.stop)
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }
        if let Some(level) = self.selection.level
            && !level.is_finite()
        {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest level must be finite",
            ));
        }
        if let Some(locs) = &self.selection.locations {
            for loc in locs {
                LonLat::new(loc.lon, loc.lat)
                    .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
            }
        }
        if let Some(bbox) = self.selection.bbox {
            BBox::new(bbox.west, bbox.south, bbox.east, bbox.north)
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }

        let mut seen_keys = BTreeSet::new();
        for obj in &self.objects {
            obj.validate()?;
            if !seen_keys.insert(obj.key.as_str()) {
                return Err(ZarrzuelaError::invalid_manifest(format!(
                    "duplicate object key '{}' in manifest",
                    obj.key
                )));
            }
        }
        Ok(())
    }

    /// Parses and validates a single JSON manifest envelope (`{"manifest": {...}}`).
    pub fn parse_envelope_json(input: &str) -> Result<Self, ZarrzuelaError> {
        if input.trim().is_empty() {
            return Err(ZarrzuelaError::invalid_manifest("manifest input is empty"));
        }
        let envelope: ManifestEnvelope = serde_json::from_str(input)
            .map_err(|e| ZarrzuelaError::invalid_manifest(format!("invalid manifest JSON: {e}")))?;
        envelope.manifest.validate()?;
        Ok(envelope.manifest)
    }

    /// Serializes the manifest wrapped in its canonical single-object envelope.
    pub fn to_envelope_json(&self) -> Result<String, ZarrzuelaError> {
        self.validate()?;
        serde_json::to_string(&ManifestEnvelope {
            manifest: self.clone(),
        })
        .map_err(|e| ZarrzuelaError::invalid_manifest(format!("failed to encode manifest: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_round_trip_all_contract_values() {
        let codes = [
            (ErrorCode::InvalidSelection, "invalid_selection"),
            (ErrorCode::UnknownSource, "unknown_source"),
            (ErrorCode::UnsupportedLayout, "unsupported_layout"),
            (ErrorCode::Unavailable, "unavailable"),
            (ErrorCode::AccessDenied, "access_denied"),
            (ErrorCode::SourceChanged, "source_changed"),
            (ErrorCode::CorruptData, "corrupt_data"),
            (ErrorCode::Transport, "transport"),
            (ErrorCode::BudgetExceeded, "budget_exceeded"),
            (ErrorCode::Cancelled, "cancelled"),
            (ErrorCode::PinRequired, "pin_required"),
            (ErrorCode::InvalidManifest, "invalid_manifest"),
        ];
        for (code, wire) in codes {
            assert_eq!(code.as_str(), wire);
            assert_eq!(ErrorCode::parse(wire), Some(code));
            assert_eq!(serde_json::to_string(&code).unwrap(), format!("\"{wire}\""));
            assert_eq!(
                serde_json::from_str::<ErrorCode>(&format!("\"{wire}\"")).unwrap(),
                code
            );
        }
        assert_eq!(ErrorCode::parse("unknown_code"), None);
    }

    #[test]
    fn sanitize_redacts_tokens_signed_urls_paths_and_controls() {
        let raw = "GET https://user:pw@storage.googleapis.com/b/o?X-Goog-Signature=deadbeef&Expires=999\n\
                   Authorization: Bearer ya29.abc-DEF_123.xyz\r\n\
                   refresh_token=\"supersecret\" file=/home/u/.config/gcloud/application_default_credentials.json";
        let err = ZarrzuelaError::access_denied(raw);
        let msg = err.message();
        assert!(!msg.contains("user:pw"));
        assert!(!msg.contains("deadbeef"));
        assert!(!msg.contains("ya29."));
        assert!(!msg.contains("supersecret"));
        assert!(!msg.contains("application_default_credentials.json"));
        assert!(!msg.contains('\n'));
        assert!(!msg.contains('\r'));
        assert!(msg.contains("[REDACTED]"));
        assert!(msg.contains("[REDACTED_PATH]"));
        assert!(format!("{err:?}").contains("[REDACTED]"));
        assert!(err.to_string().starts_with("access_denied: "));

        let json_body = r#"{"client_secret": "s3cr3t", "refresh_token": "r3fr3sh", "access_token": "tok123", 'token' : 'abc'}"#;
        let sanitized_json = sanitize_message(json_body);
        assert!(!sanitized_json.contains("s3cr3t"));
        assert!(!sanitized_json.contains("r3fr3sh"));
        assert!(!sanitized_json.contains("tok123"));
        assert!(!sanitized_json.contains("abc"));
        assert!(sanitized_json.contains("\"client_secret\": \"[REDACTED]\""));
        assert!(sanitized_json.contains("\"refresh_token\": \"[REDACTED]\""));
        assert!(sanitized_json.contains("\"access_token\": \"[REDACTED]\""));
        assert!(sanitized_json.contains("'token' : '[REDACTED]'"));
    }

    #[test]
    fn sanitize_truncates_oversized_messages() {
        let huge = "a".repeat(2500);
        let sanitized = sanitize_message(&huge);
        assert_eq!(sanitized.chars().count(), MAX_ERROR_MESSAGE_CHARS);
        assert!(sanitized.ends_with("..."));
    }

    #[test]
    fn sanitize_object_key_strips_query_and_fragment() {
        let key = sanitize_object_key("gs://u:p@bucket/path/c/0?Signature=abc#frag");
        assert!(!key.contains("Signature"));
        assert!(!key.contains("u:p"));
        assert!(!key.contains("frag"));
        assert!(key.contains("bucket/path/c/0"));
    }

    #[test]
    fn source_spec_parsing_and_credential_rejection() {
        assert_eq!(
            SourceSpec::parse("collection:era5").unwrap().canonical_string(),
            "collection:era5"
        );
        assert_eq!(
            SourceSpec::parse("gs://my-bucket/root/prefix/")
                .unwrap()
                .canonical_string(),
            "gs://my-bucket/root/prefix"
        );
        assert_eq!(
            SourceSpec::parse("/tmp/grid.zarr").unwrap(),
            SourceSpec::LocalPath {
                path: "/tmp/grid.zarr".to_owned()
            }
        );
        assert_eq!(
            SourceSpec::parse("gs://user:pass@bucket/p")
                .unwrap_err()
                .code(),
            ErrorCode::AccessDenied
        );
        assert_eq!(
            SourceSpec::parse("gs://bucket/p?access_token=abc")
                .unwrap_err()
                .code(),
            ErrorCode::AccessDenied
        );
        assert_eq!(
            SourceSpec::parse("s3://bucket/p").unwrap_err().code(),
            ErrorCode::UnsupportedLayout
        );
        assert!(SourceSpec::parse("gs://bucket/../escape").is_err());
        assert!(SourceSpec::parse("collection:").is_err());
    }

    #[test]
    fn array_path_and_objective_and_budget_validation() {
        assert!(ArrayPath::parse("2m_temperature").is_ok());
        assert!(ArrayPath::parse("0p1deg/temperature_2m").is_ok());
        assert!(ArrayPath::parse("").is_err());
        assert!(ArrayPath::parse("/abs/path").is_err());
        assert!(ArrayPath::parse("../escape").is_err());
        assert!(ArrayPath::parse("a//b").is_err());
        assert!(ArrayPath::parse("a\\b").is_err());
        assert!(ArrayPath::parse("a?token=1").is_err());

        assert_eq!(Objective::default(), Objective::Auto);
        assert_eq!(Objective::parse("auto").unwrap(), Objective::Auto);
        assert_eq!(Objective::parse("bandwidth").unwrap(), Objective::Bandwidth);
        assert_eq!(
            Objective::parse("latency").unwrap_err().code(),
            ErrorCode::InvalidSelection
        );

        assert_eq!(MemoryBudget::default().bytes(), 268_435_456);
        assert!(MemoryBudget::new(0).is_err());
        assert_eq!(MemoryBudget::new(1024).unwrap().bytes(), 1024);
    }

    #[test]
    fn selectors_and_scan_request_validation() {
        assert!(SliceRange::new(3, 5).is_ok());
        assert!(SliceRange::new(3, 3).unwrap().is_empty());
        assert!(SliceRange::new(5, 3).is_err());
        assert!(SliceRange::new(-1, 2).is_err());

        assert!(LonLat::new(108.9, 34.3).is_ok());
        assert!(LonLat::new(108.9, 91.0).is_err());
        assert!(LonLat::new(f64::NAN, 0.0).is_err());

        let seam = BBox::new(170.0, -10.0, -170.0, 10.0).unwrap();
        assert!(seam.crosses_seam());
        assert!(!seam.is_full_longitude());
        assert!(BBox::new(0.0, -90.0, 360.0, 90.0).unwrap().is_full_longitude());
        assert!(BBox::new(0.0, 10.0, 10.0, -10.0).is_err());

        assert!(parse_utc_z("2025-01-01T00:00:00Z").is_ok());
        assert!(parse_utc_z("2025-01-01T00:00:00+00:00").is_err());
        assert!(TimeRange::parse_pair("2025-01-02T00:00:00Z", "2025-01-01T00:00:00Z").is_err());

        let ps = PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![1, 2], vec![1, 2]])
            .unwrap();
        assert_eq!(ps.points.len(), 2);
        assert!(PointSelection::new(vec!["lat".into(), "lat".into()], vec![]).is_err());
        assert!(PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![1]]).is_err());

        let mut req = ScanRequest::new(
            SourceSpec::parse("gs://bucket/store").unwrap(),
            ArrayPath::parse("t2m").unwrap(),
        );
        req.asset = Some("a1".into());
        assert!(req.validate().is_err());
        req.asset = None;
        req.slices.insert("lat".into(), SliceRange::new(0, 2).unwrap());
        req.point_selection = Some(ps);
        assert!(req.validate().is_err());

        let mut coord_req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        coord_req.locations = Some(vec![LonLat::new(108.9, 34.3).unwrap()]);
        coord_req.time_range =
            Some(TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z").unwrap());
        assert!(coord_req.validate().is_ok());
        coord_req.bbox = Some(BBox::new(0.0, 0.0, 1.0, 1.0).unwrap());
        assert!(coord_req.validate().is_err());
    }

    #[test]
    fn output_schema_fingerprint_and_duplicate_rejection() {
        let s1 = OutputSchema::new(vec![
            ColumnDef::new("time_idx", ColumnType::BigInt, false),
            ColumnDef::new("value", DType::Int16.column_type(true), true),
        ])
        .unwrap();
        let s2 = OutputSchema::new(vec![
            ColumnDef::new("time_idx", ColumnType::BigInt, false),
            ColumnDef::new("value", ColumnType::Double, true),
        ])
        .unwrap();
        assert_eq!(s1.fingerprint(), s2.fingerprint());
        assert_eq!(s1.fingerprint().len(), 64);
        assert!(
            OutputSchema::new(vec![
                ColumnDef::new("value", ColumnType::Float, true),
                ColumnDef::new("value", ColumnType::Float, true),
            ])
            .is_err()
        );
    }

    #[test]
    fn execution_report_and_cache_invariants() {
        let mut report = ExecutionReport {
            execution_id: 7,
            status: ExecutionStatus::Complete,
            asset_id: Some("arco-era5".into()),
            strategy: Some("partial_blosc".into()),
            versions_json: "{}".into(),
            error_code: None,
            requests: 2,
            retries: 0,
            metadata_bytes: 100,
            index_bytes: 4096,
            payload_bytes: 294_000,
            extra_bytes: 256,
            failed_bytes: 0,
            decoded_bytes: 500_000,
            unique_decodes: 1,
            peak_bytes: 1_000_000,
            first_batch_ms: Some(12.5),
            elapsed_ms: 25.0,
            objective: Objective::Bandwidth,
            profile_json: "{}".into(),
            decision_reason: "lowest_wire_bytes".into(),
            manifest_json: Some("{}".into()),
            cache: CacheStats::all_disabled(),
            measurement_wire_bytes: 298_352,
        };
        assert_eq!(report.disjoint_wire_bytes(), Some(298_452));
        assert!(report.validate_invariants().is_ok());

        report.status = ExecutionStatus::Failed;
        assert!(report.validate_invariants().is_err());
        report.manifest_json = None;
        report.cache.index.hits = 1;
        assert!(report.validate_invariants().is_err());
    }

    #[test]
    fn version_manifest_envelope_round_trip_and_rejection() {
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        req.locations = Some(vec![LonLat::new(108.9, 34.3).unwrap()]);
        req.time_range =
            Some(TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z").unwrap());

        let manifest = VersionManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            source: "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3".into(),
            collection_id: Some("era5".into()),
            asset_id: Some("arco-era5".into()),
            array_path: "2m_temperature".into(),
            selection: ManifestSelection::from_request(&req),
            projection: vec!["point_id".into(), "value".into()],
            objects: vec![
                ManifestObject::present(
                    "2m_temperature/.zarray",
                    ObjectRole::Metadata,
                    512,
                    ObjectVersion::gcs_generation("1700000000000001").unwrap(),
                )
                .unwrap(),
                ManifestObject::fill_absent("2m_temperature/c/0/0/0", ObjectRole::Measurement)
                    .unwrap(),
                ManifestObject::present(
                    "local/c/0",
                    ObjectRole::Measurement,
                    1024,
                    ObjectVersion::Local(FileIdentity {
                        device: 1,
                        inode: 2,
                        len: 1024,
                        mtime_secs: 10,
                        mtime_nanos: 0,
                        ctime_secs: 10,
                        ctime_nanos: 0,
                    }),
                )
                .unwrap(),
            ],
        };

        let json = manifest.to_envelope_json().unwrap();
        let parsed = VersionManifest::parse_envelope_json(&json).unwrap();
        assert_eq!(parsed, manifest);

        assert_eq!(
            VersionManifest::parse_envelope_json("").unwrap_err().code(),
            ErrorCode::InvalidManifest
        );
        assert_eq!(
            VersionManifest::parse_envelope_json(r#"{"manifest":{},"extra":1}"#)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
        assert!(ObjectVersion::gcs_generation("123abc").is_err());

        let mut bad = manifest.clone();
        bad.schema_version = 2;
        assert_eq!(bad.validate().unwrap_err().code(), ErrorCode::InvalidManifest);

        let mut dup = manifest.clone();
        dup.objects.push(dup.objects[0].clone());
        assert_eq!(dup.validate().unwrap_err().code(), ErrorCode::InvalidManifest);

        let mut esc = manifest.clone();
        esc.objects[0].key = "../secret".into();
        assert_eq!(esc.validate().unwrap_err().code(), ErrorCode::InvalidManifest);

        let mut bad_slice_neg = manifest.clone();
        bad_slice_neg
            .selection
            .slices
            .insert("time".into(), SliceRange { start: -1, stop: 2 });
        assert_eq!(
            bad_slice_neg.validate().unwrap_err().code(),
            ErrorCode::InvalidManifest
        );

        let mut bad_slice_rev = manifest.clone();
        bad_slice_rev
            .selection
            .slices
            .insert("time".into(), SliceRange { start: 5, stop: 2 });
        assert_eq!(
            bad_slice_rev.validate().unwrap_err().code(),
            ErrorCode::InvalidManifest
        );

        let mut bad_slice_axis = manifest.clone();
        bad_slice_axis
            .selection
            .slices
            .insert(String::new(), SliceRange { start: 0, stop: 1 });
        assert_eq!(
            bad_slice_axis.validate().unwrap_err().code(),
            ErrorCode::InvalidManifest
        );

        let mut init_only = manifest.clone();
        init_only.selection.init_time = Some("2026-12-22T00:00:00Z".into());
        init_only.selection.lead_range = None;
        assert_eq!(
            init_only.validate().unwrap_err().code(),
            ErrorCode::InvalidManifest
        );

        let mut lead_only = manifest;
        lead_only.selection.init_time = None;
        lead_only.selection.lead_range = Some(LeadRange { start: 1, stop: 49 });
        assert_eq!(
            lead_only.validate().unwrap_err().code(),
            ErrorCode::InvalidManifest
        );
    }
}
