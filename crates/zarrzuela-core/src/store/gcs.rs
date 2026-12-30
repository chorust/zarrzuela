//! Version-pinned Google Cloud Storage (`gs://`) object store built on `ureq` + `rustls`.

use std::fmt;
use std::io::Read;
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use ureq::Agent;
use ureq::http::Response;

use crate::model::{
    ErrorCode, ObjectVersion, SourceSpec, ZarrzuelaError, contains_credential_material,
    is_decimal_generation, sanitize_message,
};

use super::auth::{AdcAuthProvider, AdcConfig};
use super::identity::{AccessScope, BillingContext, ScopeRegistry, StoreBackend};
use super::{
    ByteRange, CancelToken, ObjectMeta, ObjectStore, ReadOutcome, ReadRequest, VersionPin,
    ensure_absent_allowed, validate_store_relative_key, validate_version_pin,
};

/// Default production GCS JSON API endpoint origin.
pub const DEFAULT_GCS_ENDPOINT: &str = "https://storage.googleapis.com";

/// Default maximum full-object response body size buffered by `GcsStore` (256 MiB).
pub const DEFAULT_MAX_OBJECT_BYTES: u64 = 256 * 1024 * 1024;

thread_local! {
    static FAILED_WIRE_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static LAST_TTFB_NANOS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

fn record_failed_wire_bytes(bytes: u64) {
    if bytes > 0 {
        FAILED_WIRE_BYTES.with(|c| c.set(c.get().saturating_add(bytes)));
    }
}

/// Clears any accumulated failed/error HTTP response-body bytes on the current thread.
pub fn clear_last_failed_wire_bytes() {
    FAILED_WIRE_BYTES.with(|c| c.set(0));
}

/// Returns and resets the failed/error HTTP response-body bytes observed on the current thread.
#[must_use]
pub fn take_last_failed_wire_bytes() -> u64 {
    FAILED_WIRE_BYTES.with(|c| {
        let v = c.get();
        c.set(0);
        v
    })
}

/// Clears any recorded HTTP TTFB sample on the current thread.
pub fn clear_last_ttfb_nanos() {
    LAST_TTFB_NANOS.with(|c| c.set(None));
}

/// Returns and resets the most recent successful HTTP TTFB sample (nanoseconds) on the current thread.
#[must_use]
pub fn take_last_ttfb_nanos() -> Option<u64> {
    LAST_TTFB_NANOS.with(|c| c.replace(None))
}

/// Maximum metadata JSON payload accepted from `objects.get` (64 KiB).
const MAX_METADATA_JSON_BYTES: u64 = 64 * 1024;

/// Maximum error body sampled when checking for requester-pays hints (8 KiB).
const MAX_ERROR_BODY_SAMPLE_BYTES: u64 = 8 * 1024;

/// Streaming read chunk size used to poll cooperative cancellation (64 KiB).
const READ_CHUNK_BYTES: usize = 64 * 1024;

/// Pluggable authorization header provider for [`GcsStore`].
///
/// Implementations (such as authorized-user ADC in `store/auth.rs`) must never log
/// or return raw credentials in error messages.
pub trait AuthHeaderProvider: Send + Sync {
    /// Returns the `Authorization` header value (e.g. `Bearer <token>`) for an approved
    /// request, or `Ok(None)` for anonymous/public access.
    fn authorization_header(
        &self,
        scope: &AccessScope,
        endpoint_base: &str,
    ) -> Result<Option<String>, ZarrzuelaError>;

    /// Invoked once after an HTTP 401 response.
    ///
    /// Return `Ok(true)` if credentials were refreshed and the request should be retried once.
    fn refresh_after_unauthorized(
        &self,
        _scope: &AccessScope,
        _endpoint_base: &str,
    ) -> Result<bool, ZarrzuelaError> {
        Ok(false)
    }

    /// Invoked on a non-recoverable HTTP 401/403 so the provider can revoke cached credentials.
    fn on_access_denied(&self, _scope: &AccessScope) {}

    /// Returns `true` for anonymous/public providers that carry no credentials.
    fn is_anonymous(&self) -> bool {
        false
    }
}

/// Anonymous/public authorization provider sending no `Authorization` header.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnonymousAuth;

impl AuthHeaderProvider for AnonymousAuth {
    fn authorization_header(
        &self,
        _scope: &AccessScope,
        _endpoint_base: &str,
    ) -> Result<Option<String>, ZarrzuelaError> {
        Ok(None)
    }

    fn is_anonymous(&self) -> bool {
        true
    }
}

/// Transport and consistency configuration for [`GcsStore`].
#[derive(Debug, Clone)]
pub struct GcsConfig {
    endpoint_base: String,
    pub connect_timeout: Duration,
    pub recv_response_timeout: Duration,
    pub recv_body_timeout: Duration,
    pub per_read_timeout: Duration,
    pub max_object_bytes: u64,
    /// When `true`, sends `ifGenerationMatch=<gen>` instead of `generation=<gen>` for
    /// conditional live reads. Defaults to `false` so retained historical generations
    /// can be fetched via `generation=<gen>`.
    pub use_if_generation_match: bool,
    #[cfg(any(test, feature = "test-controls"))]
    allow_insecure_http_for_test: bool,
}

impl Default for GcsConfig {
    fn default() -> Self {
        Self {
            endpoint_base: DEFAULT_GCS_ENDPOINT.to_owned(),
            connect_timeout: Duration::from_secs(10),
            recv_response_timeout: Duration::from_secs(30),
            recv_body_timeout: Duration::from_secs(60),
            per_read_timeout: Duration::from_secs(15),
            max_object_bytes: DEFAULT_MAX_OBJECT_BYTES,
            use_if_generation_match: false,
            #[cfg(any(test, feature = "test-controls"))]
            allow_insecure_http_for_test: false,
        }
    }
}

impl GcsConfig {
    #[must_use]
    pub fn endpoint_base(&self) -> &str {
        &self.endpoint_base
    }

    /// Sets an HTTPS endpoint base (rejecting insecure schemes, credentials, and query strings).
    pub fn with_https_endpoint(mut self, endpoint: impl Into<String>) -> Result<Self, ZarrzuelaError> {
        let normalized = validate_endpoint_base(&endpoint.into(), false)?;
        self.endpoint_base = normalized;
        #[cfg(any(test, feature = "test-controls"))]
        {
            self.allow_insecure_http_for_test = false;
        }
        Ok(self)
    }

    /// Configures a loopback HTTP endpoint strictly for deterministic fault tests.
    #[cfg(any(test, feature = "test-controls"))]
    pub fn with_insecure_http_endpoint_for_test(
        mut self,
        endpoint: impl Into<String>,
    ) -> Result<Self, ZarrzuelaError> {
        let normalized = validate_endpoint_base(&endpoint.into(), true)?;
        self.endpoint_base = normalized;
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

/// Validated `gs://<bucket>[/<prefix>]` store root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcsUri {
    bucket: String,
    prefix: String,
}

impl GcsUri {
    pub fn parse(raw: &str) -> Result<Self, ZarrzuelaError> {
        if !raw.starts_with("gs://") {
            return Err(ZarrzuelaError::invalid_selection(
                "GCS store URI must start with 'gs://'",
            ));
        }
        match SourceSpec::parse(raw)? {
            SourceSpec::GcsUri { bucket, prefix } => Ok(Self { bucket, prefix }),
            _ => Err(ZarrzuelaError::invalid_selection("invalid gs:// URI")),
        }
    }

    #[must_use]
    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    #[must_use]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    #[must_use]
    pub fn canonical_root(&self) -> String {
        if self.prefix.is_empty() {
            format!("gs://{}", self.bucket)
        } else {
            format!("gs://{}/{}", self.bucket, self.prefix)
        }
    }

    /// Joins a validated store-relative object key onto this URI's prefix.
    pub fn full_object_name(&self, key: &str) -> Result<String, ZarrzuelaError> {
        validate_store_relative_key(key)?;
        if self.prefix.is_empty() {
            Ok(key.to_owned())
        } else {
            Ok(format!("{}/{key}", self.prefix))
        }
    }
}

/// Version-pinned, TLS-enforced, redirect-disabled GCS [`ObjectStore`].
pub struct GcsStore {
    uri: GcsUri,
    canonical_root: String,
    config: GcsConfig,
    agent: Agent,
    auth: Arc<dyn AuthHeaderProvider>,
    scope_registry: Option<ScopeRegistry>,
}

impl fmt::Debug for GcsStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcsStore")
            .field("canonical_root", &self.canonical_root)
            .field("endpoint_base", &self.config.endpoint_base)
            .field("anonymous", &self.auth.is_anonymous())
            .field("use_if_generation_match", &self.config.use_if_generation_match)
            .finish()
    }
}

impl GcsStore {
    /// Creates an anonymous/public GCS store.
    pub fn new(gs_uri: &str, config: GcsConfig) -> Result<Self, ZarrzuelaError> {
        Self::build(gs_uri, config, Arc::new(AnonymousAuth), None)
    }

    /// Creates a GCS store using a pluggable [`AuthHeaderProvider`].
    pub fn with_auth(
        gs_uri: &str,
        config: GcsConfig,
        auth: Arc<dyn AuthHeaderProvider>,
    ) -> Result<Self, ZarrzuelaError> {
        Self::build(gs_uri, config, auth, None)
    }

    /// Creates a GCS store bound to both an auth provider and a [`ScopeRegistry`].
    pub fn with_registry(
        gs_uri: &str,
        config: GcsConfig,
        auth: Arc<dyn AuthHeaderProvider>,
        registry: ScopeRegistry,
    ) -> Result<Self, ZarrzuelaError> {
        Self::build(gs_uri, config, auth, Some(registry))
    }

    /// Creates a GCS store wired to an authorized-user [`AdcAuthProvider`] and shared
    /// [`ScopeRegistry`], validating bucket allowlist restrictions before issuing I/O.
    pub fn with_adc(
        gs_uri: &str,
        config: GcsConfig,
        adc: Arc<AdcAuthProvider>,
        registry: ScopeRegistry,
    ) -> Result<Self, ZarrzuelaError> {
        let uri = GcsUri::parse(gs_uri)?;
        adc.check_bucket_allowed(uri.bucket())?;
        Self::build(gs_uri, config, adc, Some(registry))
    }

    /// Discovers authorized-user ADC from standard environment locations and constructs
    /// both the [`GcsStore`] and its bound [`AdcAuthProvider`].
    pub fn from_env_adc(
        gs_uri: &str,
        config: GcsConfig,
        adc_config: AdcConfig,
        registry: ScopeRegistry,
    ) -> Result<(Self, Arc<AdcAuthProvider>), ZarrzuelaError> {
        let adc = Arc::new(AdcAuthProvider::from_env(adc_config, registry.clone())?);
        let store = Self::with_adc(gs_uri, config, Arc::clone(&adc), registry)?;
        Ok((store, adc))
    }

    /// Returns `true` if this store uses anonymous/public access with no credentials.
    #[must_use]
    pub fn is_anonymous(&self) -> bool {
        self.auth.is_anonymous()
    }

    fn build(
        gs_uri: &str,
        config: GcsConfig,
        auth: Arc<dyn AuthHeaderProvider>,
        scope_registry: Option<ScopeRegistry>,
    ) -> Result<Self, ZarrzuelaError> {
        let uri = GcsUri::parse(gs_uri)?;
        let https_only = config.https_only();
        let validated_endpoint = validate_endpoint_base(&config.endpoint_base, !https_only)?;
        let mut config = config;
        config.endpoint_base = validated_endpoint;

        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .https_only(https_only)
            .max_redirects(0)
            .max_idle_connections_per_host(16)
            .max_idle_connections(32)
            .accept_encoding("identity")
            .timeout_connect(Some(config.connect_timeout))
            .timeout_recv_response(Some(config.recv_response_timeout))
            .timeout_recv_body(Some(config.recv_body_timeout))
            .timeout_per_read(Some(config.per_read_timeout))
            .build()
            .into();

        let canonical_root = uri.canonical_root();
        Ok(Self {
            uri,
            canonical_root,
            config,
            agent,
            auth,
            scope_registry,
        })
    }

    #[must_use]
    pub fn bucket(&self) -> &str {
        self.uri.bucket()
    }

    #[must_use]
    pub fn prefix(&self) -> &str {
        self.uri.prefix()
    }

    #[must_use]
    pub fn endpoint_base(&self) -> &str {
        &self.config.endpoint_base
    }

    #[must_use]
    pub fn scope_registry(&self) -> Option<&ScopeRegistry> {
        self.scope_registry.as_ref()
    }

    fn authorize_request(&self, req: &ReadRequest) -> Result<(), ZarrzuelaError> {
        req.validate()?;
        if req.scope.backend() != StoreBackend::Gcs {
            return Err(ZarrzuelaError::access_denied(
                "GCS store requires a Gcs access scope",
            ));
        }
        let origin = req.scope.origin().trim_end_matches('/');
        let expected_endpoint = self.config.endpoint_base.trim_end_matches('/');
        let expected_root = self.canonical_root.trim_end_matches('/');
        let bucket_root = format!("gs://{}", self.uri.bucket());
        if origin != expected_endpoint && origin != expected_root && origin != bucket_root {
            return Err(ZarrzuelaError::access_denied(
                "access scope origin does not match GCS store",
            ));
        }
        if let Some(registry) = &self.scope_registry {
            registry.validate_scope(&req.scope)?;
        }
        Ok(())
    }

    fn build_object_url(
        &self,
        object_name: &str,
        req: &ReadRequest,
        is_media: bool,
    ) -> Result<String, ZarrzuelaError> {
        let mut url = format!(
            "{}/storage/v1/b/{}/o/{}",
            self.config.endpoint_base.trim_end_matches('/'),
            percent_encode(self.uri.bucket()),
            percent_encode(object_name),
        );

        let mut query_parts: Vec<String> = Vec::with_capacity(4);
        if is_media {
            query_parts.push("alt=media".to_owned());
        } else {
            query_parts.push("fields=name,size,generation".to_owned());
        }

        if let Some(gen_str) = extract_gcs_pin(&req.pin, &req.key)? {
            if self.config.use_if_generation_match {
                query_parts.push(format!("ifGenerationMatch={}", percent_encode(gen_str)));
            } else {
                query_parts.push(format!("generation={}", percent_encode(gen_str)));
            }
        }

        if let BillingContext::RequesterPays { project_id } = req.scope.billing() {
            query_parts.push(format!("userProject={}", percent_encode(project_id)));
        }

        url.push('?');
        url.push_str(&query_parts.join("&"));
        Ok(url)
    }

    fn send_with_auth_retry(
        &self,
        req: &ReadRequest,
        url: &str,
        range: Option<ByteRange>,
    ) -> Result<(Response<ureq::Body>, u32), ZarrzuelaError> {
        let mut refreshed = false;
        let mut attempts: u32 = 0;

        loop {
            req.cancel.check()?;
            if let Some(registry) = &self.scope_registry {
                registry.validate_scope(&req.scope)?;
            }

            let auth_header = self
                .auth
                .authorization_header(&req.scope, &self.config.endpoint_base)
                .map_err(|err| sanitize_auth_error(err, "authorization header rejected"))?;

            let mut builder = self
                .agent
                .get(url)
                .header("Accept-Encoding", "identity");

            if let Some(r) = range {
                builder = builder.header("Range", r.to_http_range_header());
            }
            if let Some(mut val) = auth_header {
                if val.contains(['\r', '\n', '\0']) {
                    super::auth::zeroize_string(&mut val);
                    self.handle_denial(&req.scope);
                    return Err(ZarrzuelaError::access_denied(
                        "authorization header contains invalid control characters",
                    ));
                }
                builder = builder.header("Authorization", &val);
                super::auth::zeroize_string(&mut val);
            }

            attempts = attempts.saturating_add(1);
            let ttfb_start = std::time::Instant::now();
            let mut resp = builder.call().map_err(|err| {
                if req.cancel.is_cancelled() {
                    ZarrzuelaError::cancelled("operation cancelled")
                } else {
                    ZarrzuelaError::transport(format!(
                        "{}: GCS request failed: {}",
                        req.key,
                        sanitize_message(&err.to_string())
                    ))
                }
            })?;
            let ttfb_ns = u64::try_from(ttfb_start.elapsed().as_nanos()).unwrap_or(u64::MAX);

            req.cancel.check()?;
            let status = resp.status().as_u16();
            if status == 200 || status == 206 {
                LAST_TTFB_NANOS.with(|c| c.set(Some(ttfb_ns)));
            }

            if (300..=399).contains(&status) {
                // Never follow redirects or forward credentials.
                return Err(ZarrzuelaError::access_denied(format!(
                    "{}: HTTP redirect ({status}) rejected without following",
                    req.key
                )));
            }

            if status == 401 {
                if !self.auth.is_anonymous() && !refreshed {
                    refreshed = true;
                    match self
                        .auth
                        .refresh_after_unauthorized(&req.scope, &self.config.endpoint_base)
                    {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            if err.code() == ErrorCode::AccessDenied {
                                self.handle_denial(&req.scope);
                            }
                            return Err(sanitize_auth_error(err, "credential refresh denied"));
                        }
                    }
                }
                self.handle_denial(&req.scope);
                return Err(ZarrzuelaError::access_denied(format!(
                    "{}: access denied (HTTP 401)",
                    req.key
                )));
            }

            if status == 403 {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                self.handle_denial(&req.scope);
                if matches!(req.scope.billing(), BillingContext::None)
                    && is_requester_pays_hint(&sample)
                {
                    return Err(ZarrzuelaError::access_denied(format!(
                        "{}: requester-pays bucket requires configured billing context (HTTP 403)",
                        req.key
                    )));
                }
                return Err(ZarrzuelaError::access_denied(format!(
                    "{}: access denied (HTTP 403)",
                    req.key
                )));
            }

            if status == 400 && matches!(req.scope.billing(), BillingContext::None) {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                if is_requester_pays_hint(&sample) {
                    return Err(ZarrzuelaError::access_denied(format!(
                        "{}: requester-pays bucket requires configured billing context (HTTP 400)",
                        req.key
                    )));
                }
                return Err(ZarrzuelaError::transport(format!(
                    "{}: HTTP 400 bad request",
                    req.key
                )));
            }

            return Ok((resp, attempts));
        }
    }

    fn handle_denial(&self, scope: &AccessScope) {
        self.auth.on_access_denied(scope);
        if let Some(registry) = &self.scope_registry {
            let _ = registry.revoke_scope(scope);
        }
    }
}

impl ObjectStore for GcsStore {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.authorize_request(req)?;
        let object_name = self.uri.full_object_name(&req.key)?;
        let url = self.build_object_url(&object_name, req, false)?;
        let (mut resp, _attempts) = self.send_with_auth_retry(req, &url, None)?;
        let status = resp.status().as_u16();

        match status {
            200 => {}
            404 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(None);
            }
            412 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::source_changed(format!(
                    "{}: object version precondition failed (HTTP 412)",
                    req.key
                )));
            }
            408 | 429 | 500 | 502 | 503 | 504 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: transient HTTP {status}",
                    req.key
                )));
            }
            other => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: unexpected HTTP {other}",
                    req.key
                )));
            }
        }

        validate_identity_encoding(&resp, &req.key)?;
        let declared_len = parse_content_length(&resp, &req.key)?;
        let body = read_body_exact_or_bounded(
            &mut resp,
            declared_len,
            MAX_METADATA_JSON_BYTES,
            &req.cancel,
            &req.key,
        )?;
        let meta: GcsObjectMetadataJson = serde_json::from_slice(&body).map_err(|err| {
            ZarrzuelaError::corrupt_data(format!(
                "{}: invalid GCS metadata JSON: {}",
                req.key,
                sanitize_message(&err.to_string())
            ))
        })?;

        let size_bytes = meta.size.parse::<u64>().map_err(|_| {
            ZarrzuelaError::corrupt_data(format!("{}: invalid GCS object size metadata", req.key))
        })?;
        let version = ObjectVersion::gcs_generation(meta.generation)?;
        validate_version_pin(&req.pin, &version, &req.key)?;

        Ok(Some(ObjectMeta {
            key: req.key.clone(),
            size_bytes,
            version,
        }))
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.authorize_request(req)?;
        let object_name = self.uri.full_object_name(&req.key)?;
        let url = self.build_object_url(&object_name, req, true)?;
        let (mut resp, attempts) = self.send_with_auth_retry(req, &url, None)?;
        let status = resp.status().as_u16();

        match status {
            200 => {}
            404 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            412 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::source_changed(format!(
                    "{}: object version precondition failed (HTTP 412)",
                    req.key
                )));
            }
            408 | 429 | 500 | 502 | 503 | 504 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: transient HTTP {status}",
                    req.key
                )));
            }
            other => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: unexpected HTTP {other}",
                    req.key
                )));
            }
        }

        validate_identity_encoding(&resp, &req.key)?;
        let version = extract_generation_header(&resp, &req.key)?;
        validate_version_pin(&req.pin, &version, &req.key)?;

        let declared_len = parse_content_length(&resp, &req.key)?;
        if let Some(len) = declared_len
            && len > self.config.max_object_bytes
        {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "{}: object length {len} exceeds limit {}",
                req.key, self.config.max_object_bytes
            )));
        }

        let data = read_body_exact_or_bounded(
            &mut resp,
            declared_len,
            self.config.max_object_bytes,
            &req.cancel,
            &req.key,
        )?;
        let size_bytes = data.len() as u64;
        Ok(ReadOutcome::Present {
            data,
            version,
            size_bytes,
            wire_bytes: size_bytes,
            attempts,
        })
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.authorize_request(req)?;
        let object_name = self.uri.full_object_name(&req.key)?;
        let url = self.build_object_url(&object_name, req, true)?;
        let (mut resp, attempts) = self.send_with_auth_retry(req, &url, Some(range))?;
        let status = resp.status().as_u16();

        match status {
            206 => {}
            200 => {
                // Abort immediately before buffering an ignored-Range full-object response!
                drop(resp);
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "{}: server ignored byte-range request (HTTP 200 instead of 206)",
                    req.key
                )));
            }
            404 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            412 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::source_changed(format!(
                    "{}: object version precondition failed (HTTP 412)",
                    req.key
                )));
            }
            416 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "{}: byte range {range} not satisfiable (HTTP 416)",
                    req.key
                )));
            }
            408 | 429 | 500 | 502 | 503 | 504 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: transient HTTP {status}",
                    req.key
                )));
            }
            other => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: unexpected HTTP {other}",
                    req.key
                )));
            }
        }

        validate_identity_encoding(&resp, &req.key)?;
        let version = extract_generation_header(&resp, &req.key)?;
        validate_version_pin(&req.pin, &version, &req.key)?;

        let total_size = validate_content_range(&resp, range, &req.key)?;
        let expected_len = range.len();
        if let Some(declared_len) = parse_content_length(&resp, &req.key)?
            && declared_len != expected_len
        {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "{}: Content-Length {declared_len} disagrees with requested range {range} ({expected_len} bytes)",
                req.key
            )));
        }

        let data = read_body_exact_or_bounded(
            &mut resp,
            Some(expected_len),
            expected_len,
            &req.cancel,
            &req.key,
        )?;
        let wire_bytes = data.len() as u64;
        Ok(ReadOutcome::Present {
            data,
            version,
            size_bytes: total_size,
            wire_bytes,
            attempts,
        })
    }

    fn get_prefix(
        &self,
        req: &ReadRequest,
        max_bytes: u64,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        if max_bytes == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "prefix read length must be positive",
            ));
        }
        self.authorize_request(req)?;
        let object_name = self.uri.full_object_name(&req.key)?;
        let url = self.build_object_url(&object_name, req, true)?;
        let requested = ByteRange::new(0, max_bytes)?;
        let (mut resp, attempts) = self.send_with_auth_retry(req, &url, Some(requested))?;
        let status = resp.status().as_u16();

        match status {
            206 => {}
            200 => {
                drop(resp);
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "{}: server ignored byte-range request (HTTP 200 instead of 206)",
                    req.key
                )));
            }
            404 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            412 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::source_changed(format!(
                    "{}: object version precondition failed (HTTP 412)",
                    req.key
                )));
            }
            416 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "{}: prefix byte range {requested} not satisfiable (HTTP 416)",
                    req.key
                )));
            }
            408 | 429 | 500 | 502 | 503 | 504 => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: transient HTTP {status}",
                    req.key
                )));
            }
            other => {
                let sample = read_bounded_sample(&mut resp, MAX_ERROR_BODY_SAMPLE_BYTES);
                record_failed_wire_bytes(sample.len() as u64);
                return Err(ZarrzuelaError::transport(format!(
                    "{}: unexpected HTTP {other}",
                    req.key
                )));
            }
        }

        validate_identity_encoding(&resp, &req.key)?;
        let version = extract_generation_header(&resp, &req.key)?;
        validate_version_pin(&req.pin, &version, &req.key)?;

        let (actual_len, total_size) = validate_prefix_content_range(&resp, max_bytes, &req.key)?;
        if let Some(declared_len) = parse_content_length(&resp, &req.key)?
            && declared_len != actual_len
        {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "{}: Content-Length {declared_len} disagrees with prefix Content-Range ({actual_len} bytes)",
                req.key
            )));
        }

        let data = read_body_exact_or_bounded(
            &mut resp,
            Some(actual_len),
            actual_len,
            &req.cancel,
            &req.key,
        )?;
        let wire_bytes = data.len() as u64;
        Ok(ReadOutcome::Present {
            data,
            version,
            size_bytes: total_size,
            wire_bytes,
            attempts,
        })
    }

    fn backend(&self) -> StoreBackend {
        StoreBackend::Gcs
    }

    fn canonical_root(&self) -> &str {
        &self.canonical_root
    }

    fn supports_range_reads(&self) -> bool {
        true
    }
}

/// Returns `true` if `err` represents an HTTP 429 throttling response suitable for backoff.
#[must_use]
pub fn is_throttle_error(err: &ZarrzuelaError) -> bool {
    err.code() == ErrorCode::Transport && err.message().contains("HTTP 429")
}

fn sanitize_auth_error(err: ZarrzuelaError, fallback: &str) -> ZarrzuelaError {
    let msg = sanitize_message(err.message());
    let clean = if msg.is_empty() || contains_credential_material(&msg) {
        fallback.to_owned()
    } else {
        msg
    };
    ZarrzuelaError::new(err.code(), clean)
}

#[derive(Deserialize)]
struct GcsObjectMetadataJson {
    size: String,
    generation: String,
}

fn extract_gcs_pin<'a>(
    pin: &'a VersionPin,
    context: &str,
) -> Result<Option<&'a str>, ZarrzuelaError> {
    match pin {
        VersionPin::Any => Ok(None),
        VersionPin::Exact(ObjectVersion::GcsGeneration(gen_str)) => {
            if !is_decimal_generation(gen_str) {
                return Err(ZarrzuelaError::invalid_manifest(format!(
                    "{context}: invalid GCS generation pin"
                )));
            }
            Ok(Some(gen_str.as_str()))
        }
        VersionPin::Exact(ObjectVersion::Local(_)) => Err(ZarrzuelaError::invalid_manifest(
            format!("{context}: local file identity pin cannot be used with GCS store"),
        )),
    }
}

fn validate_endpoint_base(raw: &str, allow_http: bool) -> Result<String, ZarrzuelaError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(ZarrzuelaError::invalid_selection(
            "GCS endpoint base must not be empty",
        ));
    }
    if trimmed.chars().any(char::is_control)
        || trimmed.contains(['?', '#'])
        || contains_credential_material(trimmed)
    {
        return Err(ZarrzuelaError::access_denied(
            "GCS endpoint base contains invalid or credential material",
        ));
    }
    let valid_scheme = if allow_http {
        trimmed.starts_with("https://") || trimmed.starts_with("http://")
    } else {
        trimmed.starts_with("https://")
    };
    if !valid_scheme {
        return Err(ZarrzuelaError::access_denied(
            "GCS endpoint base must use HTTPS",
        ));
    }
    if allow_http && trimmed.starts_with("http://") {
        let rest = &trimmed["http://".len()..];
        let host_port = rest.split('/').next().unwrap_or("");
        if !host_port.starts_with("127.0.0.1:") && host_port != "127.0.0.1" {
            return Err(ZarrzuelaError::access_denied(
                "insecure HTTP test endpoint is restricted to 127.0.0.1",
            ));
        }
    }
    Ok(trimmed.to_owned())
}

fn validate_identity_encoding(
    resp: &Response<ureq::Body>,
    context: &str,
) -> Result<(), ZarrzuelaError> {
    if let Some(val) = resp.headers().get("content-encoding") {
        let raw = val.to_str().map_err(|_| {
            ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Encoding header"))
        })?;
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("identity") {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "{context}: unexpected Content-Encoding '{trimmed}'; identity required"
            )));
        }
    }
    Ok(())
}

fn extract_generation_header(
    resp: &Response<ureq::Body>,
    context: &str,
) -> Result<ObjectVersion, ZarrzuelaError> {
    let val = resp
        .headers()
        .get("x-goog-generation")
        .ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "{context}: missing x-goog-generation response header"
            ))
        })?;
    let raw = val.to_str().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid x-goog-generation header"))
    })?;
    ObjectVersion::gcs_generation(raw.trim()).map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: non-decimal x-goog-generation header"))
    })
}

fn parse_content_length(
    resp: &Response<ureq::Body>,
    context: &str,
) -> Result<Option<u64>, ZarrzuelaError> {
    let Some(val) = resp.headers().get("content-length") else {
        return Ok(None);
    };
    let raw = val.to_str().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Length header"))
    })?;
    let parsed = raw.trim().parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: non-numeric Content-Length header"))
    })?;
    Ok(Some(parsed))
}

fn validate_content_range(
    resp: &Response<ureq::Body>,
    requested: ByteRange,
    context: &str,
) -> Result<u64, ZarrzuelaError> {
    let val = resp
        .headers()
        .get("content-range")
        .ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "{context}: missing Content-Range header on HTTP 206 response"
            ))
        })?;
    let raw = val
        .to_str()
        .map_err(|_| {
            ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range header"))
        })?
        .trim();

    let (unit, spec) = raw.split_once(' ').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range header"))
    })?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: unsupported Content-Range unit"
        )));
    }
    let (span, total_str) = spec.split_once('/').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range header"))
    })?;
    if span == "*" || total_str == "*" {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: unsatisfied or unknown-total Content-Range"
        )));
    }
    let (start_str, end_str) = span.split_once('-').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range span"))
    })?;
    let start = start_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range start"))
    })?;
    let end_inclusive = end_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range end"))
    })?;
    let total = total_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range total"))
    })?;

    if start != requested.start || end_inclusive != requested.last_inclusive() || total < requested.end {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: Content-Range '{raw}' does not match requested {requested}"
        )));
    }
    Ok(total)
}

fn validate_prefix_content_range(
    resp: &Response<ureq::Body>,
    max_bytes: u64,
    context: &str,
) -> Result<(u64, u64), ZarrzuelaError> {
    let val = resp
        .headers()
        .get("content-range")
        .ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "{context}: missing Content-Range header on HTTP 206 response"
            ))
        })?;
    let raw = val
        .to_str()
        .map_err(|_| {
            ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range header"))
        })?
        .trim();

    let (unit, spec) = raw.split_once(' ').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range header"))
    })?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: unsupported Content-Range unit"
        )));
    }
    let (span, total_str) = spec.split_once('/').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range header"))
    })?;
    if span == "*" || total_str == "*" {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: unsatisfied or unknown-total Content-Range"
        )));
    }
    let (start_str, end_str) = span.split_once('-').ok_or_else(|| {
        ZarrzuelaError::corrupt_data(format!("{context}: malformed Content-Range span"))
    })?;
    let start = start_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range start"))
    })?;
    let end_inclusive = end_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range end"))
    })?;
    let total = total_str.parse::<u64>().map_err(|_| {
        ZarrzuelaError::corrupt_data(format!("{context}: invalid Content-Range total"))
    })?;

    if total == 0 || start != 0 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: prefix Content-Range '{raw}' must start at 0 with positive total"
        )));
    }
    let expected_end_inclusive = max_bytes.min(total) - 1;
    if end_inclusive != expected_end_inclusive {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: prefix Content-Range '{raw}' does not match expected 0-{expected_end_inclusive}/{total}"
        )));
    }
    Ok((end_inclusive + 1, total))
}

fn read_body_exact_or_bounded(
    resp: &mut Response<ureq::Body>,
    expected_len: Option<u64>,
    max_len: u64,
    cancel: &CancelToken,
    context: &str,
) -> Result<Vec<u8>, ZarrzuelaError> {
    let mut reader = resp.body_mut().as_reader();
    let initial_cap = expected_len
        .unwrap_or(0)
        .min(max_len)
        .min(4 * 1024 * 1024) as usize;
    let mut out = Vec::new();
    out.try_reserve(initial_cap).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "{context}: unable to reserve {initial_cap} bytes for GCS response"
        ))
    })?;

    let mut scratch = [0u8; READ_CHUNK_BYTES];
    loop {
        cancel.check()?;
        let n = match reader.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {
                cancel.check()?;
                continue;
            }
            Err(err) => {
                if cancel.is_cancelled() {
                    return Err(ZarrzuelaError::cancelled("operation cancelled"));
                }
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "{context}: truncated or failed body read: {}",
                    sanitize_message(&err.to_string())
                )));
            }
        };

        let next_len = (out.len() as u64).checked_add(n as u64).ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!("{context}: response length overflow"))
        })?;
        if let Some(expected) = expected_len
            && next_len > expected
        {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "{context}: response body exceeded expected length {expected}"
            )));
        }
        if next_len > max_len {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "{context}: response body exceeded limit {max_len}"
            )));
        }
        out.extend_from_slice(&scratch[..n]);
    }

    if let Some(expected) = expected_len
        && out.len() as u64 != expected
    {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: short response body ({} bytes, expected {expected})",
            out.len()
        )));
    }
    Ok(out)
}

fn read_bounded_sample(resp: &mut Response<ureq::Body>, limit: u64) -> String {
    let mut reader = resp.body_mut().as_reader().take(limit);
    let mut buf = Vec::new();
    let _ = reader.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

fn is_requester_pays_hint(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    lower.contains("requester pays")
        || lower.contains("userproject")
        || lower.contains("user project")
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
    use crate::model::ObjectRole;
    use crate::store::identity::PrincipalScope;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[derive(Debug)]
    struct RecordedRequest {
        target: String,
        headers: Vec<(String, String)>,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    struct StubServer {
        endpoint: String,
        handle: thread::JoinHandle<Vec<RecordedRequest>>,
    }

    impl StubServer {
        fn start<F>(max_requests: usize, handler: F) -> Self
        where
            F: Fn(usize, &RecordedRequest) -> Vec<u8> + Send + 'static,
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
                    let req = read_http_request(&mut stream);
                    let resp_bytes = handler(idx, &req);
                    seen.push(req);
                    let _ = stream.write_all(&resp_bytes);
                    let _ = stream.flush();
                }
                seen
            });
            Self { endpoint, handle }
        }

        fn finish(self) -> Vec<RecordedRequest> {
            self.handle.join().unwrap()
        }
    }

    fn read_http_request(stream: &mut TcpStream) -> RecordedRequest {
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        reader.read_line(&mut request_line).unwrap();
        let target = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or("")
            .to_owned();
        let mut headers = Vec::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        RecordedRequest { target, headers }
    }

    fn http_response(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("HTTP/1.1 {status}\r\nConnection: close\r\n").into_bytes();
        for (k, v) in headers {
            out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(body);
        out
    }

    fn test_config(endpoint: &str) -> GcsConfig {
        GcsConfig::default()
            .with_insecure_http_endpoint_for_test(endpoint)
            .unwrap()
    }

    fn public_scope(store: &GcsStore) -> AccessScope {
        AccessScope::public(
            StoreBackend::Gcs,
            store.endpoint_base(),
            BillingContext::None,
        )
        .unwrap()
    }

    struct RefreshingAuth {
        calls: AtomicUsize,
        refreshes: AtomicUsize,
        denied: AtomicUsize,
        succeed_after_refresh: bool,
    }

    impl AuthHeaderProvider for RefreshingAuth {
        fn authorization_header(
            &self,
            _scope: &AccessScope,
            _endpoint_base: &str,
        ) -> Result<Option<String>, ZarrzuelaError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                Ok(Some("Bearer ya29.old-secret-token".to_owned()))
            } else {
                Ok(Some("Bearer ya29.new-secret-token".to_owned()))
            }
        }

        fn refresh_after_unauthorized(
            &self,
            _scope: &AccessScope,
            _endpoint_base: &str,
        ) -> Result<bool, ZarrzuelaError> {
            self.refreshes.fetch_add(1, Ordering::SeqCst);
            Ok(self.succeed_after_refresh)
        }

        fn on_access_denied(&self, _scope: &AccessScope) {
            self.denied.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn head_full_and_range_reads_with_retained_generation_and_billing() {
        let server = StubServer::start(3, |idx, _req| match idx {
            0 => {
                let body = br#"{"name":"prefix/a/0","size":"16","generation":"1700000001"}"#;
                let len = body.len().to_string();
                http_response(
                    "200 OK",
                    &[
                        ("Content-Type", "application/json"),
                        ("Content-Length", &len),
                    ],
                    body,
                )
            }
            1 => http_response(
                "200 OK",
                &[
                    ("Content-Length", "16"),
                    ("x-goog-generation", "1700000001"),
                    ("Content-Encoding", "identity"),
                ],
                b"0123456789abcdef",
            ),
            2 => http_response(
                "206 Partial Content",
                &[
                    ("Content-Length", "6"),
                    ("Content-Range", "bytes 4-9/16"),
                    ("x-goog-generation", "1700000001"),
                ],
                b"456789",
            ),
            _ => unreachable!(),
        });

        let store = GcsStore::new("gs://test-bucket/prefix", test_config(&server.endpoint)).unwrap();
        let billed_scope = AccessScope::public(
            StoreBackend::Gcs,
            store.endpoint_base(),
            BillingContext::requester_pays("my-bill-proj").unwrap(),
        )
        .unwrap();

        let head = store
            .head_object(
                &ReadRequest::new(
                    billed_scope.clone(),
                    "a/0",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(head.size_bytes, 16);
        assert_eq!(head.version, ObjectVersion::gcs_generation("1700000001").unwrap());

        let full = store
            .get_object(
                &ReadRequest::new(
                    billed_scope.clone(),
                    "a/0",
                    ObjectRole::Measurement,
                    VersionPin::Exact(head.version.clone()),
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(full.present_data().unwrap(), b"0123456789abcdef");

        let partial = store
            .get_range(
                &ReadRequest::new(
                    billed_scope,
                    "a/0",
                    ObjectRole::Measurement,
                    VersionPin::Exact(head.version.clone()),
                    CancelToken::new(),
                )
                .unwrap(),
                ByteRange::new(4, 10).unwrap(),
            )
            .unwrap();
        match partial {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                attempts,
            } => {
                assert_eq!(data, b"456789");
                assert_eq!(version, head.version);
                assert_eq!(size_bytes, 16);
                assert_eq!(wire_bytes, 6);
                assert_eq!(attempts, 1);
            }
            ReadOutcome::Absent => panic!("expected present"),
        }

        let recorded = server.finish();
        assert_eq!(recorded.len(), 3);
        assert!(recorded[0].target.contains("/b/test-bucket/o/prefix%2Fa%2F0?"));
        assert!(recorded[0].target.contains("userProject=my-bill-proj"));
        assert_eq!(recorded[0].header("accept-encoding"), Some("identity"));
        assert!(recorded[1].target.contains("alt=media"));
        assert!(recorded[1].target.contains("generation=1700000001"));
        assert_eq!(recorded[2].header("range"), Some("bytes=4-9"));
    }

    #[test]
    fn handles_404_412_generation_mismatch_and_429_throttle() {
        let server = StubServer::start(5, |idx, _req| match idx {
            0 | 1 => http_response("404 Not Found", &[("Content-Length", "0")], b""),
            2 => http_response("412 Precondition Failed", &[("Content-Length", "0")], b""),
            3 => http_response(
                "200 OK",
                &[("Content-Length", "4"), ("x-goog-generation", "999")],
                b"data",
            ),
            4 => http_response("429 Too Many Requests", &[("Content-Length", "0")], b""),
            _ => unreachable!(),
        });

        let store = GcsStore::new("gs://b", test_config(&server.endpoint)).unwrap();
        let scope = public_scope(&store);

        // Unpinned 404 -> Absent
        assert!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "missing",
                        ObjectRole::Measurement,
                        VersionPin::Any,
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap()
                .is_absent()
        );

        // Pinned 404 -> SourceChanged
        let pin = VersionPin::Exact(ObjectVersion::gcs_generation("123").unwrap());
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "missing",
                        ObjectRole::Measurement,
                        pin.clone(),
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );

        // 412 -> SourceChanged
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "obj",
                        ObjectRole::Measurement,
                        pin.clone(),
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );

        // Mismatched x-goog-generation -> SourceChanged
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "obj",
                        ObjectRole::Measurement,
                        pin,
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );

        // 429 -> retryable throttle Transport error
        let err429 = store
            .get_object(
                &ReadRequest::new(
                    scope,
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err429.code(), ErrorCode::Transport);
        assert!(is_throttle_error(&err429));

        server.finish();
    }

    #[test]
    fn auth_refresh_once_and_revocation_on_double_401_or_403() {
        let server = StubServer::start(5, |idx, _req| match idx {
            // Case 1: 401 then 200
            0 => http_response("401 Unauthorized", &[("Content-Length", "0")], b""),
            1 => http_response(
                "200 OK",
                &[("Content-Length", "2"), ("x-goog-generation", "1")],
                b"ok",
            ),
            // Case 2: 401 then 401
            2 | 3 => http_response("401 Unauthorized", &[("Content-Length", "0")], b""),
            // Case 3: 403
            4 => http_response(
                "403 Forbidden",
                &[("Content-Length", "19")],
                b"denied ya29.leaked!",
            ),
            _ => unreachable!(),
        });

        let registry = ScopeRegistry::new();
        let auth1 = Arc::new(RefreshingAuth {
            calls: AtomicUsize::new(0),
            refreshes: AtomicUsize::new(0),
            denied: AtomicUsize::new(0),
            succeed_after_refresh: true,
        });
        let store1 = GcsStore::with_registry(
            "gs://priv-bucket",
            test_config(&server.endpoint),
            auth1.clone(),
            registry.clone(),
        )
        .unwrap();
        let scope1 = registry
            .issue_scope(
                StoreBackend::Gcs,
                store1.endpoint_base(),
                PrincipalScope::verified_private("google-adc", "alice").unwrap(),
                BillingContext::None,
            )
            .unwrap();

        let res = store1
            .get_object(
                &ReadRequest::new(
                    scope1.clone(),
                    "x",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(res.attempts(), 2);
        assert_eq!(res.present_data().unwrap(), b"ok");
        assert_eq!(auth1.refreshes.load(Ordering::SeqCst), 1);
        assert!(registry.is_scope_valid(&scope1));

        // Double 401 revokes scope and never refreshes more than once.
        let auth2 = Arc::new(RefreshingAuth {
            calls: AtomicUsize::new(0),
            refreshes: AtomicUsize::new(0),
            denied: AtomicUsize::new(0),
            succeed_after_refresh: true,
        });
        let store2 = GcsStore::with_registry(
            "gs://priv-bucket",
            test_config(&server.endpoint),
            auth2.clone(),
            registry.clone(),
        )
        .unwrap();
        let err = store2
            .get_object(
                &ReadRequest::new(
                    scope1.clone(),
                    "x",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(!err.message().contains("ya29."));
        assert_eq!(auth2.refreshes.load(Ordering::SeqCst), 1);
        assert_eq!(auth2.denied.load(Ordering::SeqCst), 1);
        assert!(!registry.is_scope_valid(&scope1));

        // 403 revokes fresh scope and never leaks tokens/body.
        let scope3 = registry
            .issue_scope(
                StoreBackend::Gcs,
                store2.endpoint_base(),
                PrincipalScope::verified_private("google-adc", "bob").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        let err403 = store2
            .get_object(
                &ReadRequest::new(
                    scope3.clone(),
                    "x",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err403.code(), ErrorCode::AccessDenied);
        assert!(!err403.message().contains("ya29."));
        assert!(!registry.is_scope_valid(&scope3));

        let recorded = server.finish();
        assert_eq!(recorded.len(), 5);
        assert_eq!(
            recorded[0].header("authorization"),
            Some("Bearer ya29.old-secret-token")
        );
        assert_eq!(
            recorded[1].header("authorization"),
            Some("Bearer ya29.new-secret-token")
        );
    }

    #[test]
    fn rejects_ignored_range_redirect_short_body_and_precancel() {
        let huge = vec![b'X'; 512 * 1024];
        let server = StubServer::start(3, move |idx, _req| match idx {
            // Ignored Range (returns 200 instead of 206 with huge body)
            0 => {
                let len = huge.len().to_string();
                http_response(
                    "200 OK",
                    &[("Content-Length", &len), ("x-goog-generation", "1")],
                    &huge,
                )
            }
            // Redirect (must NOT be followed)
            1 => http_response(
                "302 Found",
                &[
                    ("Location", "https://evil.example.com/steal"),
                    ("Content-Length", "0"),
                ],
                b"",
            ),
            // Short/truncated body (claims 10 bytes, sends 3)
            2 => http_response(
                "200 OK",
                &[("Content-Length", "10"), ("x-goog-generation", "1")],
                b"abc",
            ),
            _ => unreachable!(),
        });

        let store = GcsStore::new("gs://b", test_config(&server.endpoint)).unwrap();
        let scope = public_scope(&store);

        // Pre-cancelled token makes zero network requests.
        let cancelled = CancelToken::new();
        cancelled.cancel();
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "obj",
                        ObjectRole::Measurement,
                        VersionPin::Any,
                        cancelled,
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::Cancelled
        );

        let ignored = store
            .get_range(
                &ReadRequest::new(
                    scope.clone(),
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
                ByteRange::new(0, 4).unwrap(),
            )
            .unwrap_err();
        assert_eq!(ignored.code(), ErrorCode::CorruptData);

        let redir = store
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
        assert_eq!(redir.code(), ErrorCode::AccessDenied);

        let short = store
            .get_object(
                &ReadRequest::new(
                    scope,
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(short.code(), ErrorCode::CorruptData);

        let recorded = server.finish();
        assert_eq!(recorded.len(), 3);
    }

    #[test]
    fn enforces_https_only_and_requester_pays_hint() {
        assert!(GcsConfig::default().with_https_endpoint("http://storage.googleapis.com").is_err());
        assert!(GcsUri::parse("gs://user:pass@bucket/prefix").is_err());
        assert!(GcsUri::parse("gs://bucket/a/../b").is_err());
        assert!(GcsUri::parse("https://storage.googleapis.com/bucket").is_err());

        let server = StubServer::start(1, |_idx, _req| {
            let body = b"Bucket is a requester pays bucket but no user project provided.";
            let len = body.len().to_string();
            http_response("400 Bad Request", &[("Content-Length", &len)], body)
        });
        let store = GcsStore::new("gs://rp-bucket", test_config(&server.endpoint)).unwrap();
        let err = store
            .get_object(
                &ReadRequest::new(
                    public_scope(&store),
                    "obj",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(err.message().contains("requester-pays"));
        server.finish();
    }

    #[test]
    fn with_adc_enforces_bucket_allowlist_and_sanitizes_header_injection() {
        let registry = ScopeRegistry::new();
        let adc_json = r#"{
            "type": "authorized_user",
            "client_id": "test-client",
            "client_secret": "GOCSPX-secret-value-123",
            "refresh_token": "1//0refresh-secret-456"
        }"#;
        let adc_cfg = AdcConfig::default()
            .with_allowed_buckets(["weathernext_3_0_0_statistics".to_owned()]);
        let adc = Arc::new(AdcAuthProvider::from_json(adc_json, adc_cfg, registry.clone()).unwrap());

        // Allowed bucket succeeds.
        let allowed = GcsStore::with_adc(
            "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr",
            GcsConfig::default(),
            Arc::clone(&adc),
            registry.clone(),
        )
        .unwrap();
        assert!(!allowed.is_anonymous());

        // Disallowed bucket rejected before any request is issued.
        let denied = GcsStore::with_adc(
            "gs://other-private-bucket/zarr",
            GcsConfig::default(),
            adc,
            registry.clone(),
        )
        .unwrap_err();
        assert_eq!(denied.code(), ErrorCode::AccessDenied);
        assert!(!denied.message().contains("GOCSPX-secret-value-123"));
        assert!(!denied.message().contains("1//0refresh-secret-456"));

        // CR/LF header injection in auth provider is rejected and revokes scope.
        struct BadHeaderAuth;
        impl AuthHeaderProvider for BadHeaderAuth {
            fn authorization_header(
                &self,
                _scope: &AccessScope,
                _endpoint_base: &str,
            ) -> Result<Option<String>, ZarrzuelaError> {
                Ok(Some("Bearer tok\r\nX-Evil: 1".to_owned()))
            }
        }
        let server = StubServer::start(0, |_idx, _req| unreachable!());
        let bad_store = GcsStore::with_registry(
            "gs://b",
            test_config(&server.endpoint),
            Arc::new(BadHeaderAuth),
            registry.clone(),
        )
        .unwrap();
        let scope = registry
            .issue_scope(
                StoreBackend::Gcs,
                bad_store.canonical_root(),
                super::super::identity::PrincipalScope::from_verified_subject_hash("google-adc", "alice").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        let err = bad_store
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
        assert!(registry.validate_scope(&scope).is_err());
        server.finish();
    }
}
