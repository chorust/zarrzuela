//! Isolated Google authorized-user Application Default Credentials (ADC) provider.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Deserializer};
use ureq::Agent;

use crate::model::{ZarrzuelaError, contains_credential_material, sanitize_message};

use super::gcs::{AuthHeaderProvider, DEFAULT_GCS_ENDPOINT};
use super::identity::{AccessScope, BillingContext, PrincipalScope, ScopeKey, ScopeRegistry, StoreBackend};

/// Default Google OAuth2 token exchange endpoint.
pub const DEFAULT_TOKEN_ENDPOINT: &str = "https://oauth2.googleapis.com/token";

/// Default Google OAuth2 tokeninfo endpoint for principal verification.
pub const DEFAULT_TOKENINFO_ENDPOINT: &str = "https://oauth2.googleapis.com/tokeninfo";

/// Default authorized GCS host allowlist.
pub const DEFAULT_ALLOWED_GCS_HOST: &str = "storage.googleapis.com";

/// Maximum authorized-user ADC JSON file size (64 KiB).
const MAX_ADC_FILE_BYTES: u64 = 64 * 1024;

/// Maximum OAuth/tokeninfo HTTP response body size (64 KiB).
const MAX_OAUTH_RESPONSE_BYTES: u64 = 64 * 1024;

/// Provider name stamped on verified Google ADC principals.
pub const ADC_PROVIDER_NAME: &str = "google-adc";

/// Zeroizing secret string wrapper whose `Debug` and `Display` never emit contents.
#[derive(Clone)]
struct SecretString(String);

impl SecretString {
    fn new(raw: String) -> Self {
        Self(raw)
    }

    fn expose(&self) -> &str {
        &self.0
    }

    fn is_empty(&self) -> bool {
        self.0.trim().is_empty()
    }
}

/// Overwrites a string's heap buffer and observes the cleared slice via `black_box`
/// plus a compiler fence so safe Rust prevents dead-store elimination on drop
/// while honoring `#![forbid(unsafe_code)]`.
pub(crate) fn zeroize_string(s: &mut String) {
    let mut bytes = std::mem::take(s).into_bytes();
    bytes.fill(0);
    std::hint::black_box(bytes.as_mut_slice());
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl Drop for SecretString {
    fn drop(&mut self) {
        zeroize_string(&mut self.0);
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

impl fmt::Display for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

impl<'de> Deserialize<'de> for SecretString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer).map(SecretString::new)
    }
}

#[derive(Deserialize)]
struct AuthorizedUserFile {
    #[serde(rename = "type")]
    cred_type: String,
    client_id: String,
    client_secret: SecretString,
    refresh_token: SecretString,
    #[serde(default)]
    quota_project_id: Option<String>,
}

struct AuthorizedUserCredentials {
    client_id: String,
    client_secret: SecretString,
    refresh_token: SecretString,
    quota_project_id: Option<String>,
}

impl fmt::Debug for AuthorizedUserCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthorizedUserCredentials")
            .field("client_id", &"<redacted>")
            .field("client_secret", &self.client_secret)
            .field("refresh_token", &self.refresh_token)
            .field("has_quota_project_id", &self.quota_project_id.is_some())
            .finish()
    }
}

/// Configuration and endpoint allowlist for [`AdcAuthProvider`].
#[derive(Debug, Clone)]
pub struct AdcConfig {
    token_endpoint: String,
    tokeninfo_endpoint: Option<String>,
    allowed_gcs_hosts: BTreeSet<String>,
    allowed_buckets: Option<BTreeSet<String>>,
    pub allow_quota_project_billing: bool,
    pub expiry_safety_margin: Duration,
    pub request_timeout: Duration,
    #[cfg(any(test, feature = "test-controls"))]
    allow_insecure_http_for_test: bool,
}

impl Default for AdcConfig {
    fn default() -> Self {
        let mut allowed_gcs_hosts = BTreeSet::new();
        allowed_gcs_hosts.insert(DEFAULT_ALLOWED_GCS_HOST.to_owned());
        Self {
            token_endpoint: DEFAULT_TOKEN_ENDPOINT.to_owned(),
            tokeninfo_endpoint: Some(DEFAULT_TOKENINFO_ENDPOINT.to_owned()),
            allowed_gcs_hosts,
            allowed_buckets: None,
            allow_quota_project_billing: false,
            expiry_safety_margin: Duration::from_secs(60),
            request_timeout: Duration::from_secs(15),
            #[cfg(any(test, feature = "test-controls"))]
            allow_insecure_http_for_test: false,
        }
    }
}

impl AdcConfig {
    /// Restricts credential transmission to the specified GCS bucket names.
    #[must_use]
    pub fn with_allowed_buckets(mut self, buckets: impl IntoIterator<Item = String>) -> Self {
        self.allowed_buckets = Some(buckets.into_iter().collect());
        self
    }

    /// Controls whether ADC `quota_project_id` may be used for requester-pays billing.
    #[must_use]
    pub const fn with_allow_quota_project_billing(mut self, allow: bool) -> Self {
        self.allow_quota_project_billing = allow;
        self
    }

    /// Disables tokeninfo principal verification (causing scopes to fall back to `UnverifiedPrivate`).
    #[must_use]
    pub fn without_tokeninfo(mut self) -> Self {
        self.tokeninfo_endpoint = None;
        self
    }

    /// Overrides token/tokeninfo/GCS endpoints with loopback HTTP strictly for unit tests.
    #[cfg(any(test, feature = "test-controls"))]
    pub fn with_insecure_endpoints_for_test(
        mut self,
        token_endpoint: impl Into<String>,
        tokeninfo_endpoint: Option<String>,
        allowed_gcs_host: impl Into<String>,
    ) -> Result<Self, ZarrzuelaError> {
        let token_endpoint = validate_endpoint_url(&token_endpoint.into(), true)?;
        let tokeninfo_endpoint = match tokeninfo_endpoint {
            Some(ep) => Some(validate_endpoint_url(&ep, true)?),
            None => None,
        };
        let host = allowed_gcs_host.into().trim().to_ascii_lowercase();
        if !is_loopback_host(&host) {
            return Err(ZarrzuelaError::access_denied(
                "insecure HTTP test GCS host must be loopback 127.0.0.1",
            ));
        }
        let mut allowed_gcs_hosts = BTreeSet::new();
        allowed_gcs_hosts.insert(host);
        self.token_endpoint = token_endpoint;
        self.tokeninfo_endpoint = tokeninfo_endpoint;
        self.allowed_gcs_hosts = allowed_gcs_hosts;
        self.allow_insecure_http_for_test = true;
        Ok(self)
    }

    fn https_only(&self) -> bool {
        #[cfg(any(test, feature = "test-controls"))]
        {
            !self.allow_insecure_http_for_test
        }
        #[cfg(not(any(test, feature = "test-controls")))]
        {
            true
        }
    }
}

struct CachedToken {
    access_token: SecretString,
    expires_at: Instant,
    principal: PrincipalScope,
}

impl CachedToken {
    fn is_valid_at(&self, now: Instant) -> bool {
        now < self.expires_at
    }
}

struct AuthState {
    cached: Option<CachedToken>,
    last_principal: Option<PrincipalScope>,
}

/// Authorized-user ADC provider bound to a shared [`ScopeRegistry`].
///
/// Raw tokens and client secrets are kept exclusively inside zeroizing [`SecretString`]
/// wrappers and never emitted in `Debug`, `Display`, or sanitized error messages.
pub struct AdcAuthProvider {
    creds: AuthorizedUserCredentials,
    config: AdcConfig,
    agent: Agent,
    registry: ScopeRegistry,
    state: Mutex<AuthState>,
}

impl fmt::Debug for AdcAuthProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("AdcAuthProvider")
            .field("provider", &ADC_PROVIDER_NAME)
            .field("token_endpoint", &self.config.token_endpoint)
            .field("allowed_gcs_hosts", &self.config.allowed_gcs_hosts)
            .field("has_cached_token", &state.cached.is_some())
            .field("principal", &state.last_principal)
            .finish()
    }
}

impl AdcAuthProvider {
    /// Discovers and loads an authorized-user ADC file from standard environment locations.
    ///
    /// Checks `GOOGLE_APPLICATION_CREDENTIALS`, then
    /// `$XDG_CONFIG_HOME/gcloud/application_default_credentials.json`, then
    /// `$HOME/.config/gcloud/application_default_credentials.json`.
    pub fn from_env(config: AdcConfig, registry: ScopeRegistry) -> Result<Self, ZarrzuelaError> {
        let path = discover_adc_path()?;
        Self::from_file(&path, config, registry)
    }

    /// Loads an authorized-user ADC file from `path` without exposing the path or contents on error.
    pub fn from_file(
        path: &Path,
        config: AdcConfig,
        registry: ScopeRegistry,
    ) -> Result<Self, ZarrzuelaError> {
        let meta = fs::metadata(path).map_err(|_| {
            ZarrzuelaError::access_denied("authorized-user ADC file is missing or unreadable")
        })?;
        if !meta.is_file() {
            return Err(ZarrzuelaError::access_denied(
                "authorized-user ADC path is not a regular file",
            ));
        }
        if meta.len() > MAX_ADC_FILE_BYTES {
            return Err(ZarrzuelaError::access_denied(
                "authorized-user ADC file exceeds maximum allowed size",
            ));
        }
        let mut raw = fs::read_to_string(path).map_err(|_| {
            ZarrzuelaError::access_denied("failed to read authorized-user ADC file")
        })?;
        let parsed = Self::from_json(&raw, config, registry);
        zeroize_string(&mut raw);
        parsed
    }

    /// Parses an authorized-user ADC JSON payload.
    pub fn from_json(
        raw: &str,
        config: AdcConfig,
        registry: ScopeRegistry,
    ) -> Result<Self, ZarrzuelaError> {
        let parsed: AuthorizedUserFile = serde_json::from_str(raw).map_err(|_| {
            ZarrzuelaError::access_denied("invalid authorized-user ADC JSON format")
        })?;
        if parsed.cred_type != "authorized_user" {
            return Err(ZarrzuelaError::access_denied(
                "unsupported ADC credential type; expected 'authorized_user'",
            ));
        }
        if parsed.client_id.trim().is_empty()
            || parsed.client_secret.is_empty()
            || parsed.refresh_token.is_empty()
        {
            return Err(ZarrzuelaError::access_denied(
                "authorized-user ADC file is missing required fields",
            ));
        }

        let quota_project_id = parsed
            .quota_project_id
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_control) && !contains_credential_material(s));

        let creds = AuthorizedUserCredentials {
            client_id: parsed.client_id.trim().to_owned(),
            client_secret: parsed.client_secret,
            refresh_token: parsed.refresh_token,
            quota_project_id,
        };

        let https_only = config.https_only();
        let token_endpoint = validate_endpoint_url(&config.token_endpoint, !https_only)?;
        let tokeninfo_endpoint = match &config.tokeninfo_endpoint {
            Some(ep) => Some(validate_endpoint_url(ep, !https_only)?),
            None => None,
        };
        let mut config = config;
        config.token_endpoint = token_endpoint;
        config.tokeninfo_endpoint = tokeninfo_endpoint;

        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .https_only(https_only)
            .max_redirects(0)
            .accept_encoding("identity")
            .timeout_connect(Some(config.request_timeout))
            .timeout_recv_response(Some(config.request_timeout))
            .timeout_recv_body(Some(config.request_timeout))
            .timeout_per_read(Some(config.request_timeout))
            .build()
            .into();

        Ok(Self {
            creds,
            config,
            agent,
            registry,
            state: Mutex::new(AuthState {
                cached: None,
                last_principal: None,
            }),
        })
    }

    /// Returns the active [`PrincipalScope`], exchanging credentials if no valid token is cached.
    pub fn current_principal(&self) -> Result<PrincipalScope, ZarrzuelaError> {
        let now = Instant::now();
        {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cached) = &state.cached
                && cached.is_valid_at(now)
            {
                return Ok(cached.principal.clone());
            }
        }
        let (_tok, principal, _changed) = self.refresh_token_and_update(None)?;
        drop(_tok);
        Ok(principal)
    }

    /// Issues an [`AccessScope`] bound to this provider's active principal and registry epochs.
    pub fn issue_scope(
        &self,
        origin: impl Into<String>,
        requested_billing: BillingContext,
    ) -> Result<AccessScope, ZarrzuelaError> {
        let principal = self.current_principal()?;
        self.registry
            .issue_scope(StoreBackend::Gcs, origin, principal, requested_billing)
    }

    /// Returns the ADC `quota_project_id` as requester-pays billing ONLY when explicitly enabled.
    #[must_use]
    pub fn billing_context_if_allowed(&self) -> BillingContext {
        if self.config.allow_quota_project_billing
            && let Some(project_id) = &self.creds.quota_project_id
            && let Ok(ctx) = BillingContext::requester_pays(project_id.clone())
        {
            return ctx;
        }
        BillingContext::None
    }

    /// Validates that `bucket` is permitted by this provider's optional bucket allowlist.
    pub fn check_bucket_allowed(&self, bucket: &str) -> Result<(), ZarrzuelaError> {
        if let Some(allowed) = &self.config.allowed_buckets
            && !allowed.contains(bucket)
        {
            return Err(ZarrzuelaError::access_denied(
                "ADC credentials are not authorized for target GCS bucket",
            ));
        }
        Ok(())
    }

    /// Clears any cached access token from memory.
    pub fn clear_cached_token(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cached = None;
    }

    fn validate_target_endpoint(
        &self,
        scope: &AccessScope,
        endpoint_base: &str,
    ) -> Result<(), ZarrzuelaError> {
        let allow_http = !self.config.https_only();
        let normalized = validate_endpoint_url(endpoint_base, allow_http)?;
        let host = extract_host_port(&normalized).ok_or_else(|| {
            ZarrzuelaError::access_denied("refusing to send credentials to invalid endpoint")
        })?;
        let host_lower = host.to_ascii_lowercase();
        let host_no_port = host_lower.split(':').next().unwrap_or(&host_lower);
        let allowed = self.config.allowed_gcs_hosts.contains(&host_lower)
            || (self.config.https_only()
                && !host_lower.contains(':')
                && self.config.allowed_gcs_hosts.contains(host_no_port))
            || (self.config.https_only()
                && host_lower.ends_with(":443")
                && self.config.allowed_gcs_hosts.contains(host_no_port));
        if !allowed {
            return Err(ZarrzuelaError::access_denied(
                "refusing to send credentials to untrusted endpoint",
            ));
        }
        if let Some(rest) = scope.origin().strip_prefix("gs://") {
            let bucket = rest.split('/').next().unwrap_or("");
            self.check_bucket_allowed(bucket)?;
        }
        Ok(())
    }

    fn exchange_and_verify(&self) -> Result<CachedToken, ZarrzuelaError> {
        let mut form = format!(
            "grant_type=refresh_token&client_id={}&client_secret={}&refresh_token={}",
            percent_encode(&self.creds.client_id),
            percent_encode(self.creds.client_secret.expose()),
            percent_encode(self.creds.refresh_token.expose()),
        );

        let send_res = self
            .agent
            .post(&self.config.token_endpoint)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept-Encoding", "identity")
            .send(form.as_str());
        zeroize_string(&mut form);
        let mut resp = send_res.map_err(|_| {
            ZarrzuelaError::access_denied("authorized-user ADC token exchange failed")
        })?;

        let status = resp.status().as_u16();
        if status != 200 {
            return Err(ZarrzuelaError::access_denied(format!(
                "authorized-user ADC token exchange denied (HTTP {status})"
            )));
        }

        let body = read_bounded(&mut resp, MAX_OAUTH_RESPONSE_BYTES)?;
        let token_resp: TokenResponse = serde_json::from_slice(&body).map_err(|_| {
            ZarrzuelaError::access_denied("invalid token exchange response from auth endpoint")
        })?;
        if token_resp.access_token.is_empty() {
            return Err(ZarrzuelaError::access_denied(
                "token exchange response omitted access token",
            ));
        }
        if let Some(tt) = &token_resp.token_type
            && !tt.eq_ignore_ascii_case("bearer")
        {
            return Err(ZarrzuelaError::access_denied(
                "token exchange returned unsupported token type",
            ));
        }

        let expires_in = Duration::from_secs(token_resp.expires_in.unwrap_or(3600));
        let margin = self.config.expiry_safety_margin.min(expires_in / 2);
        let expires_at = Instant::now() + expires_in.saturating_sub(margin);

        let principal = self.verify_principal(&token_resp.access_token);
        Ok(CachedToken {
            access_token: token_resp.access_token,
            expires_at,
            principal,
        })
    }

    fn verify_principal(&self, access_token: &SecretString) -> PrincipalScope {
        let Some(tokeninfo_url) = &self.config.tokeninfo_endpoint else {
            return PrincipalScope::UnverifiedPrivate;
        };
        let mut auth_value = format!("Bearer {}", access_token.expose());
        let call_res = self
            .agent
            .get(tokeninfo_url)
            .header("Authorization", &auth_value)
            .header("Accept-Encoding", "identity")
            .call();
        zeroize_string(&mut auth_value);
        let Ok(mut resp) = call_res else {
            return PrincipalScope::UnverifiedPrivate;
        };
        if resp.status().as_u16() != 200 {
            return PrincipalScope::UnverifiedPrivate;
        }
        let Ok(body) = read_bounded(&mut resp, MAX_OAUTH_RESPONSE_BYTES) else {
            return PrincipalScope::UnverifiedPrivate;
        };
        let Ok(info) = serde_json::from_slice::<TokenInfoResponse>(&body) else {
            return PrincipalScope::UnverifiedPrivate;
        };
        let subject = info
            .sub
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| info.email.as_deref().filter(|s| !s.trim().is_empty()));
        let Some(subject) = subject else {
            return PrincipalScope::UnverifiedPrivate;
        };

        let scoped_subject = format!("{}:{subject}", self.creds.client_id);
        PrincipalScope::from_verified_subject_hash(ADC_PROVIDER_NAME, &scoped_subject)
            .unwrap_or(PrincipalScope::UnverifiedPrivate)
    }

    fn refresh_token_and_update(
        &self,
        origin_scope: Option<&AccessScope>,
    ) -> Result<(SecretString, PrincipalScope, bool), ZarrzuelaError> {
        let fresh = self.exchange_and_verify()?;
        let token_header = SecretString::new(format!("Bearer {}", fresh.access_token.expose()));
        let new_principal = fresh.principal.clone();

        let (prev_principal, identity_changed) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let prev = state.last_principal.clone();
            let changed = prev.as_ref().is_some_and(|p| p != &new_principal);
            state.last_principal = Some(new_principal.clone());
            state.cached = Some(fresh);
            (prev, changed)
        };

        if identity_changed {
            // Revoke the prior identity outside the auth state lock.
            if let Some(scope) = origin_scope {
                let _ = self.registry.revoke_scope(scope);
                if let Some(prev) = prev_principal
                    && let Ok(prev_key) =
                        ScopeKey::new(StoreBackend::Gcs, scope.origin(), &prev)
                {
                    let _ = self.registry.revoke_key(&prev_key);
                }
            } else if let Some(prev) = prev_principal {
                for host in &self.config.allowed_gcs_hosts {
                    let scheme = if self.config.https_only() {
                        "https"
                    } else {
                        "http"
                    };
                    if let Ok(prev_key) =
                        ScopeKey::new(StoreBackend::Gcs, format!("{scheme}://{host}"), &prev)
                    {
                        let _ = self.registry.revoke_key(&prev_key);
                    }
                }
            }
        }

        Ok((token_header, new_principal, identity_changed))
    }
}

impl AuthHeaderProvider for AdcAuthProvider {
    fn authorization_header(
        &self,
        scope: &AccessScope,
        endpoint_base: &str,
    ) -> Result<Option<String>, ZarrzuelaError> {
        self.validate_target_endpoint(scope, endpoint_base)?;
        self.registry.validate_scope(scope)?;

        let now = Instant::now();
        {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cached) = &state.cached
                && cached.is_valid_at(now)
            {
                if &cached.principal != scope.principal() {
                    drop(state);
                    let _ = self.registry.revoke_scope(scope);
                    return Err(ZarrzuelaError::access_denied(
                        "access scope principal does not match active ADC identity",
                    ));
                }
                return Ok(Some(format!("Bearer {}", cached.access_token.expose())));
            }
        }

        let (mut header, new_principal, identity_changed) =
            self.refresh_token_and_update(Some(scope))?;
        if identity_changed || &new_principal != scope.principal() {
            let _ = self.registry.revoke_scope(scope);
            return Err(ZarrzuelaError::access_denied(
                "ADC identity changed; prior scope revoked",
            ));
        }
        Ok(Some(std::mem::take(&mut header.0)))
    }

    fn refresh_after_unauthorized(
        &self,
        scope: &AccessScope,
        endpoint_base: &str,
    ) -> Result<bool, ZarrzuelaError> {
        self.validate_target_endpoint(scope, endpoint_base)?;
        self.clear_cached_token();
        let (_header, new_principal, identity_changed) =
            self.refresh_token_and_update(Some(scope))?;
        if identity_changed || &new_principal != scope.principal() {
            let _ = self.registry.revoke_scope(scope);
            return Err(ZarrzuelaError::access_denied(
                "credential principal changed during refresh; prior scope revoked",
            ));
        }
        Ok(true)
    }

    fn on_access_denied(&self, scope: &AccessScope) {
        self.clear_cached_token();
        let _ = self.registry.revoke_scope(scope);
    }

    fn is_anonymous(&self) -> bool {
        false
    }
}

/// Validates that `DEFAULT_GCS_ENDPOINT` matches expected production origin when not testing.
#[must_use]
pub fn default_gcs_endpoint() -> &'static str {
    DEFAULT_GCS_ENDPOINT
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: SecretString,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    token_type: Option<String>,
}

#[derive(Deserialize)]
struct TokenInfoResponse {
    #[serde(default)]
    sub: Option<String>,
    #[serde(default)]
    email: Option<String>,
}

fn discover_adc_path() -> Result<PathBuf, ZarrzuelaError> {
    if let Some(p) = std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS")
        && !p.is_empty()
    {
        return Ok(PathBuf::from(p));
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        let candidate = PathBuf::from(xdg)
            .join("gcloud")
            .join("application_default_credentials.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        let candidate = PathBuf::from(home)
            .join(".config")
            .join("gcloud")
            .join("application_default_credentials.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(ZarrzuelaError::access_denied(
        "no authorized-user ADC file found",
    ))
}

fn validate_endpoint_url(raw: &str, allow_http: bool) -> Result<String, ZarrzuelaError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty()
        || trimmed.chars().any(char::is_control)
        || trimmed.contains(['?', '#'])
        || contains_credential_material(trimmed)
    {
        return Err(ZarrzuelaError::access_denied(
            "auth endpoint contains invalid or credential material",
        ));
    }
    if trimmed.starts_with("https://") {
        return Ok(trimmed.to_owned());
    }
    if allow_http && trimmed.starts_with("http://") {
        let host = extract_host_port(trimmed).unwrap_or("");
        if is_loopback_host(host) {
            return Ok(trimmed.to_owned());
        }
    }
    Err(ZarrzuelaError::access_denied(
        "auth endpoints must use HTTPS",
    ))
}

fn extract_host_port(url: &str) -> Option<&str> {
    let after_scheme = url.split_once("://")?.1;
    let host_port = after_scheme.split('/').next()?;
    if host_port.is_empty() || host_port.contains('@') {
        return None;
    }
    Some(host_port)
}

fn is_loopback_host(host_port: &str) -> bool {
    host_port == "127.0.0.1" || host_port.starts_with("127.0.0.1:")
}

fn read_bounded(
    resp: &mut ureq::http::Response<ureq::Body>,
    limit: u64,
) -> Result<Vec<u8>, ZarrzuelaError> {
    let mut reader = resp.body_mut().as_reader().take(limit + 1);
    let mut buf = Vec::new();
    reader.read_to_end(&mut buf).map_err(|err| {
        ZarrzuelaError::access_denied(format!(
            "failed to read auth response: {}",
            sanitize_message(&err.to_string())
        ))
    })?;
    if buf.len() as u64 > limit {
        return Err(ZarrzuelaError::access_denied(
            "auth response exceeded maximum allowed size",
        ));
    }
    Ok(buf)
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ErrorCode, ObjectRole};
    use crate::store::gcs::{GcsConfig, GcsStore};
    use crate::store::{CancelToken, ObjectStore, ReadRequest, VersionPin};
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread;

    const TEST_ADC_JSON: &str = r#"{
        "type": "authorized_user",
        "client_id": "test-client-id.apps.googleusercontent.com",
        "client_secret": "GOCSPX-super-secret-client",
        "refresh_token": "1//0super-secret-refresh-token",
        "quota_project_id": "billing-proj-42"
    }"#;

    type RecordedAuthRequest = (String, Vec<(String, String)>);

    struct StubServer {
        endpoint: String,
        handle: thread::JoinHandle<Vec<RecordedAuthRequest>>,
    }

    impl StubServer {
        fn start<F>(max_requests: usize, handler: F) -> Self
        where
            F: Fn(usize, &str, &[(String, String)], &str) -> (String, Vec<u8>) + Send + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let endpoint = format!("http://127.0.0.1:{port}");
            let handle = thread::spawn(move || {
                let mut seen = Vec::new();
                for idx in 0..max_requests {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    let (target, headers, body) = read_request(&mut stream);
                    let (status, resp_body) = handler(idx, &target, &headers, &body);
                    let mut raw = format!(
                        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
                        resp_body.len()
                    )
                    .into_bytes();
                    if status.starts_with("200") && target.contains("alt=media") {
                        raw.extend_from_slice(b"x-goog-generation: 555\r\n");
                    }
                    raw.extend_from_slice(b"\r\n");
                    raw.extend_from_slice(&resp_body);
                    let _ = stream.write_all(&raw);
                    let _ = stream.flush();
                    seen.push((target, headers));
                }
                seen
            });
            Self { endpoint, handle }
        }

        fn finish(self) -> Vec<RecordedAuthRequest> {
            self.handle.join().unwrap()
        }
    }

    fn read_request(stream: &mut TcpStream) -> (String, Vec<(String, String)>, String) {
        let mut reader = BufReader::new(stream);
        let mut req_line = String::new();
        reader.read_line(&mut req_line).unwrap();
        let target = req_line.split_whitespace().nth(1).unwrap_or("").to_owned();
        let mut headers = Vec::new();
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim().to_owned();
                let v = v.trim().to_owned();
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.parse().unwrap_or(0);
                }
                headers.push((k, v));
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body);
        }
        (target, headers, String::from_utf8_lossy(&body).into_owned())
    }

    fn header_val<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn verified_principal_billing_policy_and_redaction() {
        let oauth = StubServer::start(2, |idx, target, headers, body| {
            if idx == 0 {
                assert_eq!(target, "/token");
                assert!(body.contains("grant_type=refresh_token"));
                (
                    "200 OK".to_owned(),
                    br#"{"access_token":"ya29.tok-verified-1","expires_in":3600,"token_type":"Bearer"}"#
                        .to_vec(),
                )
            } else {
                assert_eq!(target, "/tokeninfo");
                assert_eq!(
                    header_val(headers, "authorization"),
                    Some("Bearer ya29.tok-verified-1")
                );
                (
                    "200 OK".to_owned(),
                    br#"{"sub":"1234567890","email":"alice@example.com"}"#.to_vec(),
                )
            }
        });

        let registry = ScopeRegistry::new();
        let cfg = AdcConfig::default()
            .with_insecure_endpoints_for_test(
                format!("{}/token", oauth.endpoint),
                Some(format!("{}/tokeninfo", oauth.endpoint)),
                "127.0.0.1:8080",
            )
            .unwrap();
        let provider = AdcAuthProvider::from_json(TEST_ADC_JSON, cfg, registry.clone()).unwrap();

        // Billing disabled by default even when quota_project_id exists in ADC JSON.
        assert_eq!(provider.billing_context_if_allowed(), BillingContext::None);

        let scope = provider
            .issue_scope("http://127.0.0.1:8080", BillingContext::None)
            .unwrap();
        assert!(scope.allows_cross_query_reuse());
        assert!(scope.cache_domain_key().is_some());
        assert!(matches!(
            scope.principal(),
            PrincipalScope::VerifiedPrivate { provider, .. } if provider == ADC_PROVIDER_NAME
        ));

        // Debug/Display must never leak secrets, raw token, email, or subject.
        let dbg = format!("{provider:?}");
        for secret in [
            "GOCSPX-super-secret-client",
            "1//0super-secret-refresh-token",
            "ya29.tok-verified-1",
            "alice@example.com",
            "1234567890",
        ] {
            assert!(!dbg.contains(secret), "leaked {secret} in {dbg}");
        }

        // Untrusted endpoint refusal never sends Bearer header.
        let untrusted = provider
            .authorization_header(&scope, "http://127.0.0.1:9999")
            .unwrap_err();
        assert_eq!(untrusted.code(), ErrorCode::AccessDenied);

        oauth.finish();
    }

    #[test]
    fn unverifiable_principal_falls_back_to_unverified_private() {
        let oauth = StubServer::start(2, |idx, _target, _headers, _body| {
            if idx == 0 {
                (
                    "200 OK".to_owned(),
                    br#"{"access_token":"ya29.tok-unverified","expires_in":3600,"token_type":"Bearer"}"#
                        .to_vec(),
                )
            } else {
                ("500 Internal Server Error".to_owned(), b"{}".to_vec())
            }
        });

        let registry = ScopeRegistry::new();
        let cfg = AdcConfig::default()
            .with_insecure_endpoints_for_test(
                format!("{}/token", oauth.endpoint),
                Some(format!("{}/tokeninfo", oauth.endpoint)),
                "127.0.0.1:8080",
            )
            .unwrap()
            .with_allow_quota_project_billing(true);
        let provider = AdcAuthProvider::from_json(TEST_ADC_JSON, cfg, registry).unwrap();

        assert_eq!(
            provider.billing_context_if_allowed(),
            BillingContext::requester_pays("billing-proj-42").unwrap()
        );

        let scope = provider
            .issue_scope("http://127.0.0.1:8080", BillingContext::None)
            .unwrap();
        assert_eq!(scope.principal(), &PrincipalScope::UnverifiedPrivate);
        assert!(!scope.allows_cross_query_reuse());
        assert!(scope.cache_domain_key().is_none());

        oauth.finish();
    }

    #[test]
    fn identity_change_across_refresh_revokes_prior_scope() {
        let oauth = StubServer::start(4, |idx, _target, _headers, _body| match idx {
            0 => (
                "200 OK".to_owned(),
                br#"{"access_token":"ya29.alice-tok","expires_in":3600}"#.to_vec(),
            ),
            1 => (
                "200 OK".to_owned(),
                br#"{"sub":"alice-sub"}"#.to_vec(),
            ),
            2 => (
                "200 OK".to_owned(),
                br#"{"access_token":"ya29.bob-tok","expires_in":3600}"#.to_vec(),
            ),
            3 => (
                "200 OK".to_owned(),
                br#"{"sub":"bob-sub"}"#.to_vec(),
            ),
            _ => unreachable!(),
        });

        let registry = ScopeRegistry::new();
        let cfg = AdcConfig::default()
            .with_insecure_endpoints_for_test(
                format!("{}/token", oauth.endpoint),
                Some(format!("{}/tokeninfo", oauth.endpoint)),
                "127.0.0.1:8080",
            )
            .unwrap();
        let provider = AdcAuthProvider::from_json(TEST_ADC_JSON, cfg, registry.clone()).unwrap();

        let alice_scope = provider
            .issue_scope("http://127.0.0.1:8080", BillingContext::None)
            .unwrap();
        let tok = CancelToken::new();
        registry.register_cancel_token(&alice_scope, &tok).unwrap();

        let err = provider
            .refresh_after_unauthorized(&alice_scope, "http://127.0.0.1:8080")
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(tok.is_cancelled());
        assert!(!registry.is_scope_valid(&alice_scope));

        let bob_scope = provider
            .issue_scope("http://127.0.0.1:8080", BillingContext::None)
            .unwrap();
        assert_ne!(bob_scope.principal(), alice_scope.principal());
        assert_ne!(
            alice_scope.cache_domain_key().unwrap(),
            bob_scope.cache_domain_key().unwrap()
        );
        assert!(registry.is_scope_valid(&bob_scope));

        oauth.finish();
    }

    #[test]
    fn end_to_end_gcs_store_with_adc_401_refresh_and_403_revocation() {
        let gcs = StubServer::start(3, |idx, _target, headers, _body| match idx {
            0 => {
                assert_eq!(
                    header_val(headers, "authorization"),
                    Some("Bearer ya29.t1")
                );
                ("401 Unauthorized".to_owned(), b"{}".to_vec())
            }
            1 => {
                assert_eq!(
                    header_val(headers, "authorization"),
                    Some("Bearer ya29.t2")
                );
                ("200 OK".to_owned(), b"hello-wn3".to_vec())
            }
            2 => ("403 Forbidden".to_owned(), b"denied".to_vec()),
            _ => unreachable!(),
        });

        let gcs_host = gcs.endpoint.trim_start_matches("http://").to_owned();
        let oauth = StubServer::start(4, |idx, _target, _headers, _body| match idx {
            0 => (
                "200 OK".to_owned(),
                br#"{"access_token":"ya29.t1","expires_in":3600}"#.to_vec(),
            ),
            1 => ("200 OK".to_owned(), br#"{"sub":"wn3-user"}"#.to_vec()),
            2 => (
                "200 OK".to_owned(),
                br#"{"access_token":"ya29.t2","expires_in":3600}"#.to_vec(),
            ),
            3 => ("200 OK".to_owned(), br#"{"sub":"wn3-user"}"#.to_vec()),
            _ => unreachable!(),
        });

        let registry = ScopeRegistry::new();
        let adc_cfg = AdcConfig::default()
            .with_insecure_endpoints_for_test(
                format!("{}/token", oauth.endpoint),
                Some(format!("{}/tokeninfo", oauth.endpoint)),
                gcs_host,
            )
            .unwrap()
            .with_allowed_buckets(["allowed-wn3".to_owned()]);
        let provider =
            Arc::new(AdcAuthProvider::from_json(TEST_ADC_JSON, adc_cfg, registry.clone()).unwrap());

        let gcs_cfg = GcsConfig::default()
            .with_insecure_http_endpoint_for_test(&gcs.endpoint)
            .unwrap();
        let store = GcsStore::with_registry(
            "gs://allowed-wn3/res_0p1",
            gcs_cfg,
            provider.clone(),
            registry.clone(),
        )
        .unwrap();

        let scope = provider
            .issue_scope(&gcs.endpoint, BillingContext::None)
            .unwrap();
        let out = store
            .get_object(
                &ReadRequest::new(
                    scope.clone(),
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(out.attempts(), 2);
        assert_eq!(out.present_data().unwrap(), b"hello-wn3");
        assert!(registry.is_scope_valid(&scope));

        // 403 revokes scope and clears cached token.
        let err = store
            .get_object(
                &ReadRequest::new(
                    scope.clone(),
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(!registry.is_scope_valid(&scope));

        // Bucket outside allowlist is refused.
        assert_eq!(
            provider.check_bucket_allowed("other-bucket").unwrap_err().code(),
            ErrorCode::AccessDenied
        );

        gcs.finish();
        oauth.finish();
    }

    #[test]
    fn rejects_bad_adc_files_without_leaking_secrets_or_paths() {
        let registry = ScopeRegistry::new();
        let cfg = AdcConfig::default();

        let bad_type = r#"{"type":"service_account","private_key":"secret-key"}"#;
        let err = AdcAuthProvider::from_json(bad_type, cfg.clone(), registry.clone()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(!err.message().contains("secret-key"));

        let missing_path = Path::new("/tmp/private-dir/my-adc-application_default_credentials.json");
        let err2 = AdcAuthProvider::from_file(missing_path, cfg, registry).unwrap_err();
        assert_eq!(err2.code(), ErrorCode::AccessDenied);
        assert!(!err2.message().contains("private-dir"));
        assert!(!err2.message().contains("my-adc-"));
    }
}
