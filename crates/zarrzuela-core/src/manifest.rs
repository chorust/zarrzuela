//! Version manifest validation, generation/file-identity pinning, and replay enforcement (T048).
//!
//! Enforces the replay contract in `specs/001-query-zarr-catalog/contracts/sql.md` and
//! `data-model.md`:
//! - Strict pre-bind parsing and validation (`parse_and_validate*`) rejecting malformed JSON,
//!   duplicate object keys at any nesting level, unsupported schema versions, traversal or
//!   credential-bearing paths/URIs, backend mismatches, conflicting duplicates, and unbounded
//!   inputs with typed [`ErrorCode::InvalidManifest`] errors before any metadata read occurs.
//! - Complete-scan-only export helpers (`ManifestBuilder`, `export_for_terminal_status`,
//!   `export_complete_manifest`, `export_manifest_from_registry`) omitting or rejecting manifests
//!   for failed, cancelled, LIMIT-truncated (`Stopped`), or preview scans.
//! - Replay pin enforcement (`ManifestPinSet` / `PinnedVersionOracle` and `PinnedObjectStore`)
//!   covering every dependency role (metadata, coordinate, publication, measurement/shard index),
//!   including cache hits and expected `fill-absent` records, and forbidding silent fallback to
//!   latest versions.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::OpenOptions;
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Arc;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::Deserializer;

use crate::model::{
    ArrayPath, BBox, ErrorCode, ExecutionStatus, FileIdentity, LeadRange, LonLat,
    MANIFEST_SCHEMA_VERSION, ManifestEnvelope, ManifestObject, ManifestSelection, ObjectRole,
    ObjectState, ObjectVersion, PointSelection, Projection, ScanRequest, SliceRange, SourceIdentity,
    SourceSpec, TimeRange, VersionManifest, ZarrzuelaError, contains_credential_material,
    is_decimal_generation, parse_utc_z, sanitize_message, sanitize_object_key,
    validate_relative_key,
};
use crate::runtime::{DEFAULT_MAX_VERSION_RECORDS, ObservedObjectVersion, VersionRegistry};
use crate::store::identity::StoreBackend;
use crate::store::{
    ByteRange, ObjectMeta, ObjectStore, ReadOutcome, ReadRequest, VersionPin,
};

/// Default maximum raw manifest JSON file/input size (16 MiB).
pub const DEFAULT_MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum number of object version records permitted in a replay manifest.
pub const DEFAULT_MAX_MANIFEST_OBJECTS: usize = DEFAULT_MAX_VERSION_RECORDS;

/// Default maximum JSON nesting depth accepted while pre-validating untrusted manifests.
pub const DEFAULT_MAX_JSON_DEPTH: usize = 64;

/// Default maximum byte length of `array_path` or any store-relative object key.
pub const DEFAULT_MAX_KEY_LEN: usize = 4096;

/// Default maximum number of column names permitted in a manifest projection list.
pub const DEFAULT_MAX_PROJECTION_COLUMNS: usize = 1024;

/// Alias reflecting the replay-oracle role of [`ManifestPinSet`].
pub type PinnedVersionOracle = ManifestPinSet;

/// Resource and safety bounds applied when parsing, validating, and exporting manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManifestLimits {
    pub max_bytes: usize,
    pub max_objects: usize,
    pub max_depth: usize,
    pub max_key_len: usize,
    pub max_projection_columns: usize,
}

impl Default for ManifestLimits {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_objects: DEFAULT_MAX_MANIFEST_OBJECTS,
            max_depth: DEFAULT_MAX_JSON_DEPTH,
            max_key_len: DEFAULT_MAX_KEY_LEN,
            max_projection_columns: DEFAULT_MAX_PROJECTION_COLUMNS,
        }
    }
}

/// Parses and strictly validates a single JSON manifest envelope (`{"manifest": {...}}`)
/// using [`ManifestLimits::default`].
///
/// Must be called before binding or reading any referenced store metadata.
pub fn parse_and_validate(input: &str) -> Result<VersionManifest, ZarrzuelaError> {
    parse_and_validate_with_limits(input, ManifestLimits::default())
}

/// Parses and strictly validates a single JSON manifest envelope under explicit `limits`.
pub fn parse_and_validate_with_limits(
    input: &str,
    limits: ManifestLimits,
) -> Result<VersionManifest, ZarrzuelaError> {
    if input.len() > limits.max_bytes {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest exceeds maximum size of {} bytes",
            limits.max_bytes
        )));
    }
    if input.trim().is_empty() {
        return Err(ZarrzuelaError::invalid_manifest("manifest input is empty"));
    }

    // Pass 1: reject non-object roots, duplicate keys at ANY nesting level (including maps
    // like `selection.slices` and Unicode-escaped key collisions), excessive nesting depth,
    // and trailing tokens after the single root JSON object.
    validate_json_structure_no_dup_keys(input, limits.max_depth)?;

    // Pass 2: deserialize strictly (`deny_unknown_fields` on envelope, manifest, selection,
    // object, and local file_identity structs).
    let envelope: ManifestEnvelope = serde_json::from_str(input)
        .map_err(|e| ZarrzuelaError::invalid_manifest(format!("invalid manifest JSON: {e}")))?;

    validate_manifest(&envelope.manifest, limits)?;
    Ok(envelope.manifest)
}

/// Reads a local manifest file safely (non-blocking, regular file only, bounded read) and
/// validates it before any store metadata read occurs.
pub fn parse_and_validate_file(
    path: impl AsRef<Path>,
    limits: ManifestLimits,
) -> Result<VersionManifest, ZarrzuelaError> {
    let path = path.as_ref();
    let raw_path = path.to_str().ok_or_else(|| {
        ZarrzuelaError::invalid_manifest("version_manifest path must be valid UTF-8")
    })?;
    if raw_path.is_empty() {
        return Err(ZarrzuelaError::invalid_manifest(
            "version_manifest path must not be empty",
        ));
    }
    if raw_path.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_manifest(
            "version_manifest path must not contain control characters",
        ));
    }
    if contains_credential_material(raw_path) {
        return Err(ZarrzuelaError::access_denied(
            "credential-bearing version_manifest path rejected",
        ));
    }

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(|err| match err.kind() {
            io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied("permission denied reading version manifest")
            }
            io::ErrorKind::NotFound => {
                ZarrzuelaError::invalid_manifest("version manifest file not found")
            }
            _ => ZarrzuelaError::invalid_manifest(format!(
                "failed to open version manifest file: {err}"
            )),
        })?;

    let meta = file.metadata().map_err(|err| match err.kind() {
        io::ErrorKind::PermissionDenied => {
            ZarrzuelaError::access_denied("permission denied inspecting version manifest")
        }
        _ => ZarrzuelaError::invalid_manifest(format!(
            "failed to inspect version manifest file: {err}"
        )),
    })?;
    if !meta.is_file() {
        return Err(ZarrzuelaError::invalid_manifest(
            "version manifest path must refer to a regular file",
        ));
    }
    if meta.len() > limits.max_bytes as u64 {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest exceeds maximum size of {} bytes",
            limits.max_bytes
        )));
    }

    // Read at most max_bytes + 1 so concurrent growth cannot cause unbounded allocation.
    let cap = limits.max_bytes.saturating_add(1) as u64;
    let mut buf = Vec::new();
    file.take(cap)
        .read_to_end(&mut buf)
        .map_err(|err| match err.kind() {
            io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied("permission denied reading version manifest")
            }
            _ => ZarrzuelaError::invalid_manifest(format!(
                "failed to read version manifest file: {err}"
            )),
        })?;
    if buf.len() > limits.max_bytes {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest exceeds maximum size of {} bytes",
            limits.max_bytes
        )));
    }
    let text = String::from_utf8(buf).map_err(|_| {
        ZarrzuelaError::invalid_manifest("version manifest file must be valid UTF-8")
    })?;
    parse_and_validate_with_limits(&text, limits)
}

/// Validates an in-memory [`VersionManifest`] against all contract, safety, backend-homogeneity,
/// and bounding rules.
pub fn validate_manifest(
    manifest: &VersionManifest,
    limits: ManifestLimits,
) -> Result<StoreBackend, ZarrzuelaError> {
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "unsupported manifest schema_version {}",
            manifest.schema_version
        )));
    }

    let source_backend = validate_canonical_source(&manifest.source)?;

    if let Some(cid) = &manifest.collection_id {
        validate_identifier("collection_id", cid)?;
    }
    if let Some(aid) = &manifest.asset_id {
        validate_identifier("asset_id", aid)?;
    }

    validate_safe_object_key(&manifest.array_path, limits.max_key_len)?;

    validate_projection_columns(&manifest.projection, limits.max_projection_columns)?;

    validate_selection(&manifest.selection)?;

    if manifest.objects.len() > limits.max_objects {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest contains {} objects, exceeding limit {}",
            manifest.objects.len(),
            limits.max_objects
        )));
    }

    let mut seen_keys = BTreeSet::new();
    for obj in &manifest.objects {
        validate_safe_object_key(&obj.key, limits.max_key_len)?;
        obj.validate()?;
        if !seen_keys.insert(obj.key.as_str()) {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "duplicate object key '{}' in manifest",
                sanitize_object_key(&obj.key)
            )));
        }
        validate_object_backend_match(obj, source_backend)?;
    }

    Ok(source_backend)
}

/// Returns the canonical sorted, deduplicated output column list for a scan projection.
///
/// Using a sorted set guarantees that reordered SQL select lists with identical columns match
/// while any added or missing column is detected as a projection mismatch.
pub fn canonicalize_projection(
    projection: &Projection,
    schema_columns: &[String],
) -> Result<Vec<String>, ZarrzuelaError> {
    let raw: &[String] = match projection {
        Projection::All => schema_columns,
        Projection::Columns(cols) => cols,
    };
    let mut set = BTreeSet::new();
    for col in raw {
        if col.is_empty() {
            return Err(ZarrzuelaError::invalid_manifest(
                "projection contains empty column name",
            ));
        }
        if col.chars().any(char::is_control) || contains_credential_material(col) {
            return Err(ZarrzuelaError::invalid_manifest(
                "projection contains unsafe column name",
            ));
        }
        set.insert(col.clone());
    }
    Ok(set.into_iter().collect())
}

/// Validates that a manifest matches the caller's request, resolved authorized source, and
/// effective projection BEFORE reading any referenced store metadata.
///
/// Intentionally permits different `objective` and `memory_bytes` values per the SQL contract.
pub fn validate_against_request(
    manifest: &VersionManifest,
    request: &ScanRequest,
    resolved_source: &SourceIdentity,
    effective_projection: &[String],
) -> Result<(), ZarrzuelaError> {
    request.validate()?;
    validate_manifest(manifest, ManifestLimits::default())?;

    // Never redirect reads away from the caller's authorized source.
    let manifest_src = normalize_source_string(&manifest.source)?;
    let caller_src = normalize_source_string(&resolved_source.canonical_source)?;
    if manifest_src != caller_src {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest source does not match authorized caller source",
        ));
    }

    // Collection and explicit asset pin checks.
    if let SourceSpec::Collection { id } = &request.source {
        if manifest.collection_id.as_deref() != Some(id.as_str()) {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest collection_id does not match requested collection",
            ));
        }
    } else if let Some(resolved_cid) = &resolved_source.collection_id
        && let Some(manifest_cid) = &manifest.collection_id
        && manifest_cid != resolved_cid
    {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest collection_id conflicts with resolved source",
        ));
    }

    if let Some(explicit_asset) = &request.asset
        && manifest.asset_id.as_deref() != Some(explicit_asset.as_str())
    {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest asset_id is incompatible with explicit asset pin",
        ));
    }
    if let Some(resolved_asset) = &resolved_source.asset_id
        && let Some(manifest_asset) = &manifest.asset_id
        && manifest_asset != resolved_asset
    {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest asset_id does not match resolved asset",
        ));
    }

    if manifest.array_path != request.array_path.as_str() {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest array_path does not match requested array_path",
        ));
    }

    let req_sel = ManifestSelection::from_request(request);
    verify_selection_equal(&manifest.selection, &req_sel)?;

    verify_projection_equal(&manifest.projection, effective_projection)?;

    Ok(())
}

/// Serializes the versioned JSON envelope ONLY for [`ExecutionStatus::Complete`] scans.
///
/// Returns `Ok(None)` for `Failed`, `Cancelled`, and `Stopped` (e.g. early `LIMIT` or consumer
/// close). Validates the manifest and rejects credential-bearing entries before exporting.
pub fn export_for_terminal_status(
    status: ExecutionStatus,
    manifest: &VersionManifest,
) -> Result<Option<String>, ZarrzuelaError> {
    if status != ExecutionStatus::Complete {
        return Ok(None);
    }
    export_complete_manifest(status, manifest).map(Some)
}

/// Serializes the versioned JSON envelope for a [`ExecutionStatus::Complete`] scan, returning
/// `Err(ErrorCode::InvalidManifest)` for any non-complete status.
pub fn export_complete_manifest(
    status: ExecutionStatus,
    manifest: &VersionManifest,
) -> Result<String, ZarrzuelaError> {
    export_complete_manifest_with_limits(status, manifest, ManifestLimits::default())
}

/// Like [`export_complete_manifest`], enforcing explicit [`ManifestLimits`].
pub fn export_complete_manifest_with_limits(
    status: ExecutionStatus,
    manifest: &VersionManifest,
    limits: ManifestLimits,
) -> Result<String, ZarrzuelaError> {
    if status != ExecutionStatus::Complete {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "cannot export replay manifest for non-complete scan status '{}'",
            status.as_str()
        )));
    }
    validate_manifest(manifest, limits)?;

    let mut normalized = manifest.clone();
    let mut proj_set: BTreeSet<String> = normalized.projection.into_iter().collect();
    normalized.projection = std::mem::take(&mut proj_set).into_iter().collect();
    normalized.objects.sort_by(|a, b| a.key.cmp(&b.key));

    let json = serde_json::to_string(&ManifestEnvelope {
        manifest: normalized,
    })
    .map_err(|e| ZarrzuelaError::invalid_manifest(format!("failed to encode manifest: {e}")))?;

    if json.len() > limits.max_bytes {
        return Err(ZarrzuelaError::budget_exceeded(format!(
            "exported manifest exceeds maximum size of {} bytes",
            limits.max_bytes
        )));
    }
    Ok(json)
}

/// Serializes ONLY the inner `VersionManifest` JSON object (without the outer
/// `{"manifest": ...}` envelope) for `zarrzuela_reports().manifest_json`.
///
/// DuckDB's `COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports() ...) TO ...`
/// wraps the column under `"manifest"`, producing the exact single-envelope format accepted by
/// [`parse_and_validate`]. Called only for a drained scan, with sorted registry keys
/// and canonical projection. Reserve output capacity before allocating it.
pub(crate) fn export_report_manifest_json(
    manifest: &VersionManifest,
    ctx: &crate::runtime::ExecutionContext,
) -> Result<String, ZarrzuelaError> {
    let limits = ManifestLimits::default();
    validate_manifest(manifest, limits)?;
    struct Size(usize);
    impl io::Write for Size {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0 = self.0.saturating_add(buf.len());
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let encode_error = |e| ZarrzuelaError::invalid_manifest(format!("failed to encode manifest: {e}"));
    let mut size = Size(0);
    serde_json::to_writer(&mut size, manifest).map_err(encode_error)?;
    if size.0 > limits.max_bytes {
        return Err(ZarrzuelaError::budget_exceeded("exported manifest exceeds size limit"));
    }
    let _output = ctx.try_reserve(size.0 as u64, crate::runtime::MemoryCategory::Report)?;
    let mut bytes = Vec::with_capacity(size.0);
    serde_json::to_writer(&mut bytes, manifest).map_err(encode_error)?;
    String::from_utf8(bytes).map_err(|_| ZarrzuelaError::invalid_manifest("invalid manifest encoding"))
}

/// Preview scans never export a replay manifest.
#[must_use]
pub const fn export_for_preview() -> Option<String> {
    None
}

/// Builds and exports a replay manifest envelope from an execution's [`VersionRegistry`].
///
/// Returns `Ok(None)` for failed, cancelled, or LIMIT-truncated (`Stopped`) scans.
pub fn export_manifest_from_registry(
    status: ExecutionStatus,
    source: &SourceIdentity,
    array_path: &ArrayPath,
    selection: &ManifestSelection,
    projection_columns: &[String],
    registry: &VersionRegistry,
    limits: ManifestLimits,
) -> Result<Option<String>, ZarrzuelaError> {
    if status != ExecutionStatus::Complete {
        return Ok(None);
    }
    let mut builder = ManifestBuilder::new(
        source.clone(),
        array_path.clone(),
        selection.clone(),
        projection_columns.to_vec(),
        limits,
    )?;
    builder.record_from_registry(registry)?;
    builder.export_if_complete(status)
}

/// Bounded accumulator converting observed object versions (including cache hits and
/// legitimate `fill-absent` records) into a canonical [`VersionManifest`].
#[derive(Debug, Clone)]
pub struct ManifestBuilder {
    source: SourceIdentity,
    array_path: ArrayPath,
    selection: ManifestSelection,
    projection: Vec<String>,
    objects: BTreeMap<String, ManifestObject>,
    backend: StoreBackend,
    limits: ManifestLimits,
}

impl ManifestBuilder {
    /// Creates a new builder after validating source identity, array path, selection, and
    /// projection columns.
    pub fn new(
        source: SourceIdentity,
        array_path: ArrayPath,
        selection: ManifestSelection,
        projection_columns: Vec<String>,
        limits: ManifestLimits,
    ) -> Result<Self, ZarrzuelaError> {
        let backend = validate_canonical_source(&source.canonical_source)?;
        if let Some(cid) = &source.collection_id {
            validate_identifier("collection_id", cid)?;
        }
        if let Some(aid) = &source.asset_id {
            validate_identifier("asset_id", aid)?;
        }
        validate_safe_object_key(array_path.as_str(), limits.max_key_len)?;
        validate_selection(&selection)?;
        validate_projection_columns(&projection_columns, limits.max_projection_columns)?;
        let projection = canonicalize_projection(&Projection::Columns(projection_columns), &[])?;

        Ok(Self {
            source,
            array_path,
            selection,
            projection,
            objects: BTreeMap::new(),
            backend,
            limits,
        })
    }

    /// Records a present object dependency (including cache hits).
    ///
    /// Deduplicates identical observations; rejects conflicting role, size, or version with
    /// [`ErrorCode::SourceChanged`].
    pub fn record_present(
        &mut self,
        key: impl Into<String>,
        role: ObjectRole,
        size_bytes: u64,
        version: ObjectVersion,
    ) -> Result<(), ZarrzuelaError> {
        let obj = ManifestObject::present(key, role, size_bytes, version)?;
        self.insert_object(obj)
    }

    /// Records a legitimate `fill-absent` object dependency.
    pub fn record_fill_absent(
        &mut self,
        key: impl Into<String>,
        role: ObjectRole,
    ) -> Result<(), ZarrzuelaError> {
        let obj = ManifestObject::fill_absent(key, role)?;
        self.insert_object(obj)
    }

    /// Records an entry directly from [`runtime::ObservedObjectVersion`](ObservedObjectVersion).
    pub fn record_observed(
        &mut self,
        key: impl Into<String>,
        observed: &ObservedObjectVersion,
    ) -> Result<(), ZarrzuelaError> {
        match observed.state {
            ObjectState::Present => {
                let version = observed.version.clone().ok_or_else(|| {
                    ZarrzuelaError::invalid_manifest(
                        "present observed object is missing version identity",
                    )
                })?;
                let size_bytes = observed.size_bytes.ok_or_else(|| {
                    ZarrzuelaError::invalid_manifest(
                        "present observed object is missing size_bytes",
                    )
                })?;
                self.record_present(key, observed.role, size_bytes, version)
            }
            ObjectState::FillAbsent => self.record_fill_absent(key, observed.role),
        }
    }

    /// Ingests every object dependency recorded in an execution's [`VersionRegistry`].
    pub fn record_from_registry(&mut self, registry: &VersionRegistry) -> Result<(), ZarrzuelaError> {
        for (key, observed) in registry.iter() {
            self.record_observed(key, observed)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Finalizes and validates the canonical [`VersionManifest`].
    pub fn build(self) -> Result<VersionManifest, ZarrzuelaError> {
        let manifest = VersionManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            source: self.source.canonical_source,
            collection_id: self.source.collection_id,
            asset_id: self.source.asset_id,
            array_path: self.array_path.as_str().to_owned(),
            selection: self.selection,
            projection: self.projection,
            objects: self.objects.into_values().collect(),
        };
        validate_manifest(&manifest, self.limits)?;
        Ok(manifest)
    }

    /// Exports the JSON envelope only when `status == ExecutionStatus::Complete`, otherwise `Ok(None)`.
    pub fn export_if_complete(
        self,
        status: ExecutionStatus,
    ) -> Result<Option<String>, ZarrzuelaError> {
        if status != ExecutionStatus::Complete {
            return Ok(None);
        }
        let limits = self.limits;
        let manifest = self.build()?;
        export_complete_manifest_with_limits(status, &manifest, limits).map(Some)
    }

    /// Exports the JSON envelope when `status == ExecutionStatus::Complete`, or returns
    /// `Err(ErrorCode::InvalidManifest)` for any other status.
    pub fn export_complete(self, status: ExecutionStatus) -> Result<String, ZarrzuelaError> {
        if status != ExecutionStatus::Complete {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "cannot export replay manifest for non-complete scan status '{}'",
                status.as_str()
            )));
        }
        let limits = self.limits;
        let manifest = self.build()?;
        export_complete_manifest_with_limits(status, &manifest, limits)
    }

    fn insert_object(&mut self, obj: ManifestObject) -> Result<(), ZarrzuelaError> {
        validate_safe_object_key(&obj.key, self.limits.max_key_len)?;
        obj.validate()?;
        validate_object_backend_match(&obj, self.backend)?;

        if let Some(existing) = self.objects.get(&obj.key) {
            if existing == &obj {
                return Ok(());
            }
            return Err(ZarrzuelaError::source_changed(format!(
                "conflicting version observation for object '{}'",
                sanitize_object_key(&obj.key)
            )));
        }

        if self.objects.len() >= self.limits.max_objects {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "manifest object record limit exceeded (max {})",
                self.limits.max_objects
            )));
        }
        self.objects.insert(obj.key.clone(), obj);
        Ok(())
    }
}

/// Expected pinned state of one object recorded in a [`ManifestPinSet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinExpectation {
    Present {
        role: ObjectRole,
        size_bytes: u64,
        version: ObjectVersion,
    },
    FillAbsent {
        role: ObjectRole,
    },
}

impl PinExpectation {
    #[must_use]
    pub const fn role(&self) -> ObjectRole {
        match self {
            Self::Present { role, .. } | Self::FillAbsent { role } => *role,
        }
    }

    #[must_use]
    pub const fn is_present(&self) -> bool {
        matches!(self, Self::Present { .. })
    }

    #[must_use]
    pub const fn is_fill_absent(&self) -> bool {
        matches!(self, Self::FillAbsent { .. })
    }
}

/// Immutable replay pin oracle built from a validated [`VersionManifest`].
///
/// Enforces exact version pins on every object read (including metadata, coordinates,
/// publication, shard indices, measurements, and cache hits), verifies expected absence records,
/// and forbids any fallback to latest object versions.
#[derive(Debug, Clone)]
pub struct ManifestPinSet {
    backend: StoreBackend,
    canonical_source: String,
    collection_id: Option<String>,
    asset_id: Option<String>,
    array_path: String,
    selection: ManifestSelection,
    projection: BTreeSet<String>,
    pins: BTreeMap<String, PinExpectation>,
    max_key_len: usize,
}

impl ManifestPinSet {
    /// Builds a validated pin oracle using [`ManifestLimits::default`].
    pub fn from_manifest(manifest: &VersionManifest) -> Result<Self, ZarrzuelaError> {
        Self::from_manifest_with_limits(manifest, ManifestLimits::default())
    }

    /// Builds a validated pin oracle under explicit `limits`.
    pub fn from_manifest_with_limits(
        manifest: &VersionManifest,
        limits: ManifestLimits,
    ) -> Result<Self, ZarrzuelaError> {
        let backend = validate_manifest(manifest, limits)?;
        let canonical_source = normalize_source_string(&manifest.source)?;
        let projection: BTreeSet<String> = manifest.projection.iter().cloned().collect();

        let mut pins = BTreeMap::new();
        for obj in &manifest.objects {
            let expectation = match obj.state {
                ObjectState::Present => {
                    let size_bytes = obj.size_bytes.ok_or_else(|| {
                        ZarrzuelaError::invalid_manifest(
                            "present manifest object must include size_bytes",
                        )
                    })?;
                    let version = match (&obj.generation, &obj.file_identity) {
                        (Some(g), None) => ObjectVersion::gcs_generation(g.clone())?,
                        (None, Some(id)) => ObjectVersion::Local(*id),
                        _ => {
                            return Err(ZarrzuelaError::invalid_manifest(
                                "present manifest object must carry exactly one version identity",
                            ));
                        }
                    };
                    PinExpectation::Present {
                        role: obj.role,
                        size_bytes,
                        version,
                    }
                }
                ObjectState::FillAbsent => PinExpectation::FillAbsent { role: obj.role },
            };
            if pins.insert(obj.key.clone(), expectation).is_some() {
                return Err(ZarrzuelaError::invalid_manifest(format!(
                    "duplicate object key '{}' in manifest",
                    sanitize_object_key(&obj.key)
                )));
            }
        }

        Ok(Self {
            backend,
            canonical_source,
            collection_id: manifest.collection_id.clone(),
            asset_id: manifest.asset_id.clone(),
            array_path: manifest.array_path.clone(),
            selection: manifest.selection.clone(),
            projection,
            pins,
            max_key_len: limits.max_key_len,
        })
    }

    #[must_use]
    pub const fn backend(&self) -> StoreBackend {
        self.backend
    }

    #[must_use]
    pub fn canonical_source(&self) -> &str {
        &self.canonical_source
    }

    #[must_use]
    pub fn collection_id(&self) -> Option<&str> {
        self.collection_id.as_deref()
    }

    #[must_use]
    pub fn asset_id(&self) -> Option<&str> {
        self.asset_id.as_deref()
    }

    #[must_use]
    pub fn array_path(&self) -> &str {
        &self.array_path
    }

    #[must_use]
    pub fn selection(&self) -> &ManifestSelection {
        &self.selection
    }

    #[must_use]
    pub fn projection(&self) -> &BTreeSet<String> {
        &self.projection
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pins.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }

    #[must_use]
    pub fn is_pinned(&self, key: &str) -> bool {
        self.pins.contains_key(key)
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&PinExpectation> {
        self.pins.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &PinExpectation)> {
        self.pins.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Re-verifies projection equality right before payload I/O.
    pub fn verify_projection_match(&self, columns: &[String]) -> Result<(), ZarrzuelaError> {
        let actual: BTreeSet<&str> = columns.iter().map(String::as_str).collect();
        let expected: BTreeSet<&str> = self.projection.iter().map(String::as_str).collect();
        if actual != expected {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest projection mismatch",
            ));
        }
        Ok(())
    }

    /// Re-verifies logical selection equality against a caller request's normalized selection.
    pub fn verify_selection_match(
        &self,
        selection: &ManifestSelection,
    ) -> Result<(), ZarrzuelaError> {
        verify_selection_equal(&self.selection, selection)
    }

    /// Ensures the manifest pins at least one metadata dependency before binding.
    pub fn verify_metadata_present(&self) -> Result<(), ZarrzuelaError> {
        self.verify_dependency_roles(false, false, false)
    }

    /// Ensures the manifest contains pins for metadata and any required scan dependency roles.
    pub fn verify_dependency_roles(
        &self,
        require_coordinate: bool,
        require_publication: bool,
        require_measurement: bool,
    ) -> Result<(), ZarrzuelaError> {
        let mut has_meta = false;
        let mut has_coord = false;
        let mut has_pub = false;
        let mut has_meas = false;
        for pin in self.pins.values() {
            match pin.role() {
                ObjectRole::Metadata => has_meta = true,
                ObjectRole::Coordinate => has_coord = true,
                ObjectRole::Publication => has_pub = true,
                ObjectRole::Measurement => has_meas = true,
            }
        }
        if !has_meta {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest is missing required metadata dependency records",
            ));
        }
        if require_coordinate && !has_coord {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest is missing required coordinate dependency records",
            ));
        }
        if require_publication && !has_pub {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest is missing required publication dependency records",
            ));
        }
        if require_measurement && !has_meas {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest is missing required measurement dependency records",
            ));
        }
        Ok(())
    }

    /// Looks up the exact pin expectation for `(key, expected_role)`.
    ///
    /// Rejects unpinned objects with [`ErrorCode::InvalidManifest`] so no read can fall back
    /// to latest.
    pub fn require_pin(
        &self,
        key: &str,
        expected_role: ObjectRole,
    ) -> Result<&PinExpectation, ZarrzuelaError> {
        validate_safe_object_key(key, self.max_key_len)?;
        let Some(expectation) = self.pins.get(key) else {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "object '{}' is not pinned by manifest; latest fallback is forbidden",
                sanitize_object_key(key)
            )));
        };
        if expectation.role() != expected_role {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "manifest role mismatch for object '{}'",
                sanitize_object_key(key)
            )));
        }
        Ok(expectation)
    }

    /// Convenience lookup for a shard index range read, which inherits its measurement
    /// object's pinned version identity per the SQL contract.
    pub fn require_shard_index_pin(&self, key: &str) -> Result<&PinExpectation, ZarrzuelaError> {
        self.require_pin(key, ObjectRole::Measurement)
    }

    /// Returns the exact [`VersionPin`] to supply to [`ObjectStore`] for a present object.
    ///
    /// Returns [`ErrorCode::InvalidManifest`] if unpinned or role mismatched, and
    /// [`ErrorCode::SourceChanged`] if the object is pinned as `fill-absent`.
    pub fn version_pin_for(
        &self,
        key: &str,
        expected_role: ObjectRole,
    ) -> Result<VersionPin, ZarrzuelaError> {
        match self.require_pin(key, expected_role)? {
            PinExpectation::Present { version, .. } => Ok(VersionPin::Exact(version.clone())),
            PinExpectation::FillAbsent { .. } => Err(ZarrzuelaError::source_changed(format!(
                "object '{}' is pinned as fill-absent in manifest",
                sanitize_object_key(key)
            ))),
        }
    }

    /// Verifies that an observed present object (including a cache hit) matches its pinned
    /// role, size, and version identity (GCS generation or full local `FileIdentity`).
    pub fn verify_observed_present(
        &self,
        key: &str,
        expected_role: ObjectRole,
        observed_size: u64,
        observed_version: &ObjectVersion,
    ) -> Result<(), ZarrzuelaError> {
        let expectation = self.require_pin(key, expected_role)?;
        let safe_key = sanitize_object_key(key);
        match expectation {
            PinExpectation::FillAbsent { .. } => Err(ZarrzuelaError::source_changed(format!(
                "object '{safe_key}' was expected fill-absent but now exists"
            ))),
            PinExpectation::Present {
                size_bytes,
                version,
                ..
            } => {
                if !versions_same_backend(version, observed_version) {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "object '{safe_key}' backend version kind changed"
                    )));
                }
                if observed_version != version {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "object '{safe_key}' version changed from pinned manifest value"
                    )));
                }
                if observed_size != *size_bytes {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "object '{safe_key}' size changed from {size_bytes} to {observed_size} bytes"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Verifies that an observed absence matches a `fill-absent` record in the manifest.
    ///
    /// Fails with [`ErrorCode::SourceChanged`] if a previously present object is now missing
    /// (for example, a removed old GCS generation or deleted local file).
    pub fn verify_observed_absent(
        &self,
        key: &str,
        expected_role: ObjectRole,
    ) -> Result<(), ZarrzuelaError> {
        let expectation = self.require_pin(key, expected_role)?;
        match expectation {
            PinExpectation::FillAbsent { .. } => Ok(()),
            PinExpectation::Present { .. } => Err(ZarrzuelaError::source_changed(format!(
                "pinned object '{}' is missing or no longer retained",
                sanitize_object_key(key)
            ))),
        }
    }

    /// Enforces manifest pinning on cache hits so cached bytes from an unpinned or different
    /// version can never satisfy a replay scan.
    pub fn verify_cache_hit(
        &self,
        key: &str,
        expected_role: ObjectRole,
        cached_size: u64,
        cached_version: &ObjectVersion,
    ) -> Result<(), ZarrzuelaError> {
        self.verify_observed_present(key, expected_role, cached_size, cached_version)
    }

    /// Ensures the caller's optional [`VersionPin`] does not conflict with the manifest pin.
    fn merge_request_pin(
        &self,
        key: &str,
        expected_role: ObjectRole,
        caller_pin: &VersionPin,
    ) -> Result<(PinExpectation, VersionPin), ZarrzuelaError> {
        let expectation = self.require_pin(key, expected_role)?.clone();
        match &expectation {
            PinExpectation::Present { version, .. } => {
                if let VersionPin::Exact(caller_ver) = caller_pin
                    && caller_ver != version
                {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "caller pin conflicts with manifest pin for object '{}'",
                        sanitize_object_key(key)
                    )));
                }
                Ok((expectation.clone(), VersionPin::Exact(version.clone())))
            }
            PinExpectation::FillAbsent { .. } => {
                if caller_pin.exact().is_some() {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "caller requires present version for fill-absent object '{}'",
                        sanitize_object_key(key)
                    )));
                }
                Ok((expectation, VersionPin::Any))
            }
        }
    }
}

/// [`ObjectStore`] adapter that enforces a [`ManifestPinSet`] on every `head_object`,
/// `get_object`, and `get_range` call.
///
/// Guarantees:
/// - Unpinned keys fail immediately with [`ErrorCode::InvalidManifest`] before any inner call.
/// - Present objects are always read with `VersionPin::Exact(pinned_version)` (no latest fallback).
/// - `fill-absent` objects are checked with `head_object` only; if they now exist, fails with
///   [`ErrorCode::SourceChanged`] without reading payload bytes.
/// - Access denials (`AccessDenied`) propagate unchanged.
#[derive(Debug, Clone)]
pub struct PinnedObjectStore<S> {
    inner: S,
    pins: Arc<ManifestPinSet>,
}

impl<S: ObjectStore> PinnedObjectStore<S> {
    /// Wraps `inner` with `pins` after verifying matching backend and canonical store root.
    pub fn new(inner: S, pins: Arc<ManifestPinSet>) -> Result<Self, ZarrzuelaError> {
        if inner.backend() != pins.backend() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest backend does not match authorized store backend",
            ));
        }
        let store_root = normalize_source_string(inner.canonical_root())?;
        if store_root != pins.canonical_source() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest source does not match authorized store root",
            ));
        }
        Ok(Self { inner, pins })
    }

    #[must_use]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    #[must_use]
    pub fn pins(&self) -> &Arc<ManifestPinSet> {
        &self.pins
    }

    fn verify_still_absent(&self, req: &ReadRequest) -> Result<(), ZarrzuelaError> {
        let probe = ReadRequest::new(
            req.scope.clone(),
            req.key.clone(),
            req.role,
            VersionPin::Any,
            req.cancel.clone(),
        )?;
        match self.inner.head_object(&probe)? {
            None => self.pins.verify_observed_absent(&req.key, req.role),
            Some(meta) => {
                self.pins
                    .verify_observed_present(&req.key, req.role, meta.size_bytes, &meta.version)
            }
        }
    }
}

impl<S: ObjectStore> ObjectStore for PinnedObjectStore<S> {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        req.cancel.check()?;
        let (_expectation, effective_pin) =
            self.pins.merge_request_pin(&req.key, req.role, &req.pin)?;
        let pinned_req = ReadRequest::new(
            req.scope.clone(),
            req.key.clone(),
            req.role,
            effective_pin,
            req.cancel.clone(),
        )?;
        match self.inner.head_object(&pinned_req)? {
            None => {
                self.pins.verify_observed_absent(&req.key, req.role)?;
                Ok(None)
            }
            Some(meta) => {
                self.pins
                    .verify_observed_present(&req.key, req.role, meta.size_bytes, &meta.version)?;
                Ok(Some(meta))
            }
        }
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        req.cancel.check()?;
        let (expectation, effective_pin) =
            self.pins.merge_request_pin(&req.key, req.role, &req.pin)?;
        if expectation.is_fill_absent() {
            self.verify_still_absent(req)?;
            return Ok(ReadOutcome::Absent);
        }
        let pinned_req = ReadRequest::new(
            req.scope.clone(),
            req.key.clone(),
            req.role,
            effective_pin,
            req.cancel.clone(),
        )?;
        match self.inner.get_object(&pinned_req)? {
            ReadOutcome::Absent => {
                self.pins.verify_observed_absent(&req.key, req.role)?;
                Ok(ReadOutcome::Absent)
            }
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                attempts,
            } => {
                self.pins
                    .verify_observed_present(&req.key, req.role, size_bytes, &version)?;
                Ok(ReadOutcome::Present {
                    data,
                    version,
                    size_bytes,
                    wire_bytes,
                    attempts,
                })
            }
        }
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        req.cancel.check()?;
        let (expectation, effective_pin) =
            self.pins.merge_request_pin(&req.key, req.role, &req.pin)?;
        match expectation {
            PinExpectation::FillAbsent { .. } => {
                self.verify_still_absent(req)?;
                Ok(ReadOutcome::Absent)
            }
            PinExpectation::Present { size_bytes, .. } => {
                range.validate_within(size_bytes)?;
                let pinned_req = ReadRequest::new(
                    req.scope.clone(),
                    req.key.clone(),
                    req.role,
                    effective_pin,
                    req.cancel.clone(),
                )?;
                match self.inner.get_range(&pinned_req, range)? {
                    ReadOutcome::Absent => {
                        self.pins.verify_observed_absent(&req.key, req.role)?;
                        Ok(ReadOutcome::Absent)
                    }
                    ReadOutcome::Present {
                        data,
                        version,
                        size_bytes: observed_size,
                        wire_bytes,
                        attempts,
                    } => {
                        self.pins.verify_observed_present(
                            &req.key,
                            req.role,
                            observed_size,
                            &version,
                        )?;
                        Ok(ReadOutcome::Present {
                            data,
                            version,
                            size_bytes: observed_size,
                            wire_bytes,
                            attempts,
                        })
                    }
                }
            }
        }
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
        req.cancel.check()?;
        let (expectation, effective_pin) =
            self.pins.merge_request_pin(&req.key, req.role, &req.pin)?;
        match expectation {
            PinExpectation::FillAbsent { .. } => {
                self.verify_still_absent(req)?;
                Ok(ReadOutcome::Absent)
            }
            PinExpectation::Present { size_bytes, .. } => {
                let clamped = max_bytes.min(size_bytes);
                let pinned_req = ReadRequest::new(
                    req.scope.clone(),
                    req.key.clone(),
                    req.role,
                    effective_pin,
                    req.cancel.clone(),
                )?;
                match self.inner.get_prefix(&pinned_req, clamped)? {
                    ReadOutcome::Absent => {
                        self.pins.verify_observed_absent(&req.key, req.role)?;
                        Ok(ReadOutcome::Absent)
                    }
                    ReadOutcome::Present {
                        data,
                        version,
                        size_bytes: observed_size,
                        wire_bytes,
                        attempts,
                    } => {
                        self.pins.verify_observed_present(
                            &req.key,
                            req.role,
                            observed_size,
                            &version,
                        )?;
                        Ok(ReadOutcome::Present {
                            data,
                            version,
                            size_bytes: observed_size,
                            wire_bytes,
                            attempts,
                        })
                    }
                }
            }
        }
    }

    fn backend(&self) -> StoreBackend {
        self.inner.backend()
    }

    fn canonical_root(&self) -> &str {
        self.inner.canonical_root()
    }

    fn supports_range_reads(&self) -> bool {
        self.inner.supports_range_reads()
    }
}

// ---------------------------------------------------------------------------
// Internal validation & duplicate-key JSON checker
// ---------------------------------------------------------------------------

fn validate_safe_object_key(key: &str, max_len: usize) -> Result<(), ZarrzuelaError> {
    if key.len() > max_len {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "object key exceeds maximum length of {max_len} bytes"
        )));
    }
    validate_relative_key(key, ErrorCode::InvalidManifest)?;
    if contains_credential_material(key) {
        return Err(ZarrzuelaError::invalid_manifest(
            "object key must not contain credential material",
        ));
    }
    if contains_encoded_traversal(key) {
        return Err(ZarrzuelaError::invalid_manifest(
            "object key must not contain percent-encoded traversal or null sequences",
        ));
    }
    Ok(())
}

fn contains_encoded_traversal(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("%2e%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn validate_identifier(field: &str, value: &str) -> Result<(), ZarrzuelaError> {
    if value.is_empty() {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest {field} must not be empty"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest {field} must not contain control characters"
        )));
    }
    if contains_credential_material(value) {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest {field} must not contain credential material"
        )));
    }
    if value.contains(['/', '\\', '?', '#']) || value == "." || value == ".." {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest {field} contains invalid path characters"
        )));
    }
    Ok(())
}

fn validate_canonical_source(raw: &str) -> Result<StoreBackend, ZarrzuelaError> {
    if raw.is_empty() {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest source must not be empty",
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest source must not contain control characters",
        ));
    }
    if contains_credential_material(raw) {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest source must not contain credentials",
        ));
    }
    let parsed = SourceSpec::parse(raw)
        .map_err(|e| ZarrzuelaError::invalid_manifest(sanitize_message(e.message())))?;
    match parsed {
        SourceSpec::GcsUri { .. } => Ok(StoreBackend::Gcs),
        SourceSpec::LocalPath { path } => {
            if !path.starts_with('/') {
                return Err(ZarrzuelaError::invalid_manifest(
                    "local manifest source must be an absolute canonical path",
                ));
            }
            if path.contains('\\') || path.contains(['?', '#']) {
                return Err(ZarrzuelaError::invalid_manifest(
                    "local manifest source contains invalid characters",
                ));
            }
            for seg in path.split('/').skip(1) {
                if seg == "." || seg == ".." {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "local manifest source must not contain traversal segments",
                    ));
                }
            }
            if contains_encoded_traversal(&path) {
                return Err(ZarrzuelaError::invalid_manifest(
                    "local manifest source must not contain percent-encoded traversal",
                ));
            }
            Ok(StoreBackend::Local)
        }
        SourceSpec::Collection { .. } => Err(ZarrzuelaError::invalid_manifest(
            "manifest source must be a canonical store root, not a collection reference",
        )),
    }
}

fn normalize_source_string(raw: &str) -> Result<String, ZarrzuelaError> {
    let parsed = SourceSpec::parse(raw)
        .map_err(|e| ZarrzuelaError::invalid_manifest(sanitize_message(e.message())))?;
    match parsed {
        SourceSpec::GcsUri { .. } => Ok(parsed.canonical_string()),
        SourceSpec::LocalPath { path } => {
            let trimmed = path.trim_end_matches('/');
            if trimmed.is_empty() {
                Ok("/".to_owned())
            } else {
                Ok(trimmed.to_owned())
            }
        }
        SourceSpec::Collection { .. } => Err(ZarrzuelaError::invalid_manifest(
            "manifest source must be a canonical store root",
        )),
    }
}

fn validate_object_backend_match(
    obj: &ManifestObject,
    source_backend: StoreBackend,
) -> Result<(), ZarrzuelaError> {
    if obj.state != ObjectState::Present {
        return Ok(());
    }
    match (source_backend, &obj.generation, &obj.file_identity) {
        (StoreBackend::Gcs, Some(g), None) => {
            if !is_decimal_generation(g) {
                return Err(ZarrzuelaError::invalid_manifest(
                    "GCS generation must be a non-empty decimal string",
                ));
            }
            Ok(())
        }
        (StoreBackend::Local, None, Some(id)) => {
            if obj.size_bytes != Some(id.len) {
                return Err(ZarrzuelaError::invalid_manifest(format!(
                    "manifest object '{}' size_bytes does not match local file_identity.len",
                    sanitize_object_key(&obj.key)
                )));
            }
            Ok(())
        }
        _ => Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest object '{}' version kind does not match source backend",
            sanitize_object_key(&obj.key)
        ))),
    }
}

fn versions_same_backend(a: &ObjectVersion, b: &ObjectVersion) -> bool {
    matches!(
        (a, b),
        (ObjectVersion::GcsGeneration(_), ObjectVersion::GcsGeneration(_))
            | (ObjectVersion::Local(_), ObjectVersion::Local(_))
    )
}

fn validate_projection_columns(columns: &[String], max_cols: usize) -> Result<(), ZarrzuelaError> {
    if columns.len() > max_cols {
        return Err(ZarrzuelaError::invalid_manifest(format!(
            "manifest projection contains {} columns, exceeding limit {max_cols}",
            columns.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for col in columns {
        if col.is_empty() {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest projection contains empty column name",
            ));
        }
        if col.chars().any(char::is_control) || contains_credential_material(col) {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest projection contains unsafe column name",
            ));
        }
        if !seen.insert(col.as_str()) {
            return Err(ZarrzuelaError::invalid_manifest(format!(
                "manifest projection contains duplicate column '{col}'"
            )));
        }
    }
    Ok(())
}

fn validate_selection(sel: &ManifestSelection) -> Result<(), ZarrzuelaError> {
    for (axis, range) in &sel.slices {
        if axis.is_empty() || axis.chars().any(char::is_control) {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest slice axis name is invalid",
            ));
        }
        SliceRange::new(range.start, range.stop)
            .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
    }

    match (&sel.point_axes, &sel.points) {
        (Some(axes), Some(pts)) => {
            PointSelection::new(axes.clone(), pts.clone())
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
            for axis in axes {
                if sel.slices.contains_key(axis) {
                    return Err(ZarrzuelaError::invalid_manifest(format!(
                        "manifest axis '{axis}' assigned in both slices and point_axes"
                    )));
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest point_axes and points must appear together",
            ));
        }
    }

    if let Some(locs) = &sel.locations {
        for loc in locs {
            LonLat::new(loc.lon, loc.lat)
                .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
        }
    }
    if let Some(bbox) = sel.bbox {
        BBox::new(bbox.west, bbox.south, bbox.east, bbox.north)
            .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
    }
    if let Some([start, stop]) = &sel.time_range {
        TimeRange::parse_pair(start, stop)
            .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
    }
    if let Some(level) = sel.level
        && !level.is_finite()
    {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest level must be finite",
        ));
    }
    if sel.init_time.is_some() != sel.lead_range.is_some() {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest init_time and lead_range must appear together",
        ));
    }
    if let Some(init) = &sel.init_time {
        parse_utc_z(init).map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
    }
    if let Some(lr) = sel.lead_range {
        LeadRange::new(lr.start, lr.stop)
            .map_err(|e| ZarrzuelaError::invalid_manifest(e.message()))?;
    }

    // Cross-selector mode exclusivity matching ScanRequest::validate.
    let has_index_mode = !sel.slices.is_empty() || sel.point_axes.is_some();
    let has_coord_spatial = sel.locations.is_some() || sel.bbox.is_some();
    let has_era5_args = sel.time_range.is_some();
    let has_wn3_args = sel.init_time.is_some() || sel.lead_range.is_some();
    let has_coord_mode = has_coord_spatial || has_era5_args || has_wn3_args || sel.level.is_some();

    if has_index_mode && has_coord_mode {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest cannot mix index selectors with coordinate product selectors",
        ));
    }
    if sel.locations.is_some() && sel.bbox.is_some() {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest locations and bbox are mutually exclusive",
        ));
    }
    if (has_era5_args || sel.allow_preliminary) && has_wn3_args {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest cannot mix ERA5 and WN3 selectors",
        ));
    }
    if has_coord_mode && !has_coord_spatial {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest coordinate mode requires exactly one of locations or bbox",
        ));
    }
    if has_coord_spatial && sel.time_range.is_none() && sel.init_time.is_none() {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest coordinate mode requires time_range or init_time/lead_range",
        ));
    }

    Ok(())
}

fn verify_selection_equal(
    expected: &ManifestSelection,
    actual: &ManifestSelection,
) -> Result<(), ZarrzuelaError> {
    if expected.slices != actual.slices
        || expected.point_axes != actual.point_axes
        || expected.points != actual.points
        || expected.allow_preliminary != actual.allow_preliminary
        || expected.lead_range != actual.lead_range
        || expected.level != actual.level
        || expected.locations != actual.locations
        || expected.bbox != actual.bbox
    {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest selection does not match requested selection",
        ));
    }

    match (&expected.time_range, &actual.time_range) {
        (Some([es, ee]), Some([as_, ae])) => {
            if parse_utc_z(es)? != parse_utc_z(as_)? || parse_utc_z(ee)? != parse_utc_z(ae)? {
                return Err(ZarrzuelaError::invalid_manifest(
                    "manifest time_range does not match requested time_range",
                ));
            }
        }
        (None, None) => {}
        _ => {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest time_range does not match requested time_range",
            ));
        }
    }

    match (&expected.init_time, &actual.init_time) {
        (Some(ei), Some(ai)) => {
            if parse_utc_z(ei)? != parse_utc_z(ai)? {
                return Err(ZarrzuelaError::invalid_manifest(
                    "manifest init_time does not match requested init_time",
                ));
            }
        }
        (None, None) => {}
        _ => {
            return Err(ZarrzuelaError::invalid_manifest(
                "manifest init_time does not match requested init_time",
            ));
        }
    }

    Ok(())
}

fn verify_projection_equal(expected: &[String], actual: &[String]) -> Result<(), ZarrzuelaError> {
    let exp_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let act_set: BTreeSet<&str> = actual.iter().map(String::as_str).collect();
    if exp_set != act_set {
        return Err(ZarrzuelaError::invalid_manifest(
            "manifest projection mismatch",
        ));
    }
    Ok(())
}

fn validate_json_structure_no_dup_keys(
    input: &str,
    max_depth: usize,
) -> Result<(), ZarrzuelaError> {
    let mut de = Deserializer::from_str(input);
    let seed = JsonCheckSeed {
        depth: 0,
        max_depth,
        require_object: true,
    };
    seed.deserialize(&mut de).map_err(|e| {
        ZarrzuelaError::invalid_manifest(format!("invalid manifest JSON: {e}"))
    })?;
    de.end().map_err(|e| {
        ZarrzuelaError::invalid_manifest(format!("unexpected trailing content in manifest JSON: {e}"))
    })?;
    Ok(())
}

struct JsonCheckSeed {
    depth: usize,
    max_depth: usize,
    require_object: bool,
}

impl<'de> DeserializeSeed<'de> for JsonCheckSeed {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        if self.require_object {
            deserializer.deserialize_map(JsonCheckVisitor {
                depth: self.depth,
                max_depth: self.max_depth,
            })
        } else {
            deserializer.deserialize_any(JsonCheckVisitor {
                depth: self.depth,
                max_depth: self.max_depth,
            })
        }
    }
}

struct JsonCheckVisitor {
    depth: usize,
    max_depth: usize,
}

impl<'de> Visitor<'de> for JsonCheckVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if !v.is_finite() {
            return Err(E::custom("non-finite JSON number is forbidden"));
        }
        Ok(())
    }

    fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_string<E>(self, _v: String) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        JsonCheckSeed {
            depth: self.depth,
            max_depth: self.max_depth,
            require_object: false,
        }
        .deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let next_depth = self.depth.saturating_add(1);
        if next_depth > self.max_depth {
            return Err(de::Error::custom(format!(
                "manifest JSON nesting depth exceeds maximum of {}",
                self.max_depth
            )));
        }
        while seq
            .next_element_seed(JsonCheckSeed {
                depth: next_depth,
                max_depth: self.max_depth,
                require_object: false,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let next_depth = self.depth.saturating_add(1);
        if next_depth > self.max_depth {
            return Err(de::Error::custom(format!(
                "manifest JSON nesting depth exceeds maximum of {}",
                self.max_depth
            )));
        }
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!(
                    "duplicate JSON key '{}'",
                    sanitize_object_key(&key)
                )));
            }
            map.next_value_seed(JsonCheckSeed {
                depth: next_depth,
                max_depth: self.max_depth,
                require_object: false,
            })?;
        }
        Ok(())
    }
}

/// Helper validating a [`FileIdentity`] against a raw size byte count.
#[must_use]
pub const fn file_identity_matches_size(id: &FileIdentity, size_bytes: u64) -> bool {
    id.len == size_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MemoryBudget, Objective};
    use crate::store::CancelToken;
    use crate::store::identity::{AccessScope, BillingContext};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_gcs_source() -> SourceIdentity {
        SourceIdentity::new(
            Some("era5".into()),
            Some("arco-era5".into()),
            "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3".into(),
        )
        .unwrap()
    }

    fn sample_local_source() -> SourceIdentity {
        SourceIdentity::new(None, None, "/tmp/grid.zarr".into()).unwrap()
    }

    fn sample_era5_request() -> ScanRequest {
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        req.locations = Some(vec![
            LonLat::new(108.9, 34.3).unwrap(),
            LonLat::new(108.9, 34.3).unwrap(), // duplicate preserved
        ]);
        req.time_range =
            Some(TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z").unwrap());
        req
    }

    fn sample_local_identity(len: u64, mtime_secs: i64, inode: u64) -> FileIdentity {
        FileIdentity {
            device: 2049,
            inode,
            len,
            mtime_secs,
            mtime_nanos: 123_456,
            ctime_secs: mtime_secs,
            ctime_nanos: 123_456,
        }
    }

    fn sample_gcs_manifest_all_roles() -> VersionManifest {
        let req = sample_era5_request();
        let mut builder = ManifestBuilder::new(
            sample_gcs_source(),
            req.array_path.clone(),
            ManifestSelection::from_request(&req),
            vec!["point_id".into(), "value".into(), "units".into()],
            ManifestLimits::default(),
        )
        .unwrap();
        builder
            .record_present(
                "2m_temperature/.zarray",
                ObjectRole::Metadata,
                512,
                ObjectVersion::gcs_generation("1700000000000001").unwrap(),
            )
            .unwrap();
        builder
            .record_present(
                "latitude/0",
                ObjectRole::Coordinate,
                2048,
                ObjectVersion::gcs_generation("1700000000000002").unwrap(),
            )
            .unwrap();
        builder
            .record_present(
                "forecast_meta/.zattrs",
                ObjectRole::Publication,
                256,
                ObjectVersion::gcs_generation("1700000000000003").unwrap(),
            )
            .unwrap();
        builder
            .record_present(
                "2m_temperature/c/0/0/0",
                ObjectRole::Measurement,
                16384,
                ObjectVersion::gcs_generation("1700000000000004").unwrap(),
            )
            .unwrap();
        builder
            .record_fill_absent("2m_temperature/c/0/0/1", ObjectRole::Measurement)
            .unwrap();
        builder.build().unwrap()
    }

    #[derive(Clone)]
    enum MockEntry {
        Present {
            data: Vec<u8>,
            version: ObjectVersion,
        },
        Denied,
    }

    struct MockStore {
        backend: StoreBackend,
        root: String,
        entries: Mutex<HashMap<String, MockEntry>>,
        head_calls: AtomicUsize,
        get_calls: AtomicUsize,
        range_calls: AtomicUsize,
        last_pins: Mutex<Vec<(String, VersionPin)>>,
    }

    impl MockStore {
        fn new(backend: StoreBackend, root: &str) -> Self {
            Self {
                backend,
                root: root.to_owned(),
                entries: Mutex::new(HashMap::new()),
                head_calls: AtomicUsize::new(0),
                get_calls: AtomicUsize::new(0),
                range_calls: AtomicUsize::new(0),
                last_pins: Mutex::new(Vec::new()),
            }
        }

        fn insert_present(&self, key: &str, data: Vec<u8>, version: ObjectVersion) {
            self.entries
                .lock()
                .unwrap()
                .insert(key.to_owned(), MockEntry::Present { data, version });
        }

        fn insert_denied(&self, key: &str) {
            self.entries
                .lock()
                .unwrap()
                .insert(key.to_owned(), MockEntry::Denied);
        }

        fn remove(&self, key: &str) {
            self.entries.lock().unwrap().remove(key);
        }

        fn total_calls(&self) -> usize {
            self.head_calls.load(Ordering::SeqCst)
                + self.get_calls.load(Ordering::SeqCst)
                + self.range_calls.load(Ordering::SeqCst)
        }
    }

    impl ObjectStore for MockStore {
        fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
            self.head_calls.fetch_add(1, Ordering::SeqCst);
            self.last_pins
                .lock()
                .unwrap()
                .push((req.key.clone(), req.pin.clone()));
            match self.entries.lock().unwrap().get(&req.key).cloned() {
                None => Ok(None),
                Some(MockEntry::Denied) => {
                    Err(ZarrzuelaError::access_denied("HTTP 403 denied"))
                }
                Some(MockEntry::Present { data, version }) => {
                    if let VersionPin::Exact(ref exp) = req.pin
                        && exp != &version
                    {
                        return Err(ZarrzuelaError::source_changed("generation missing"));
                    }
                    Ok(Some(ObjectMeta {
                        key: req.key.clone(),
                        size_bytes: data.len() as u64,
                        version,
                    }))
                }
            }
        }

        fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            self.get_calls.fetch_add(1, Ordering::SeqCst);
            self.last_pins
                .lock()
                .unwrap()
                .push((req.key.clone(), req.pin.clone()));
            match self.entries.lock().unwrap().get(&req.key).cloned() {
                None => Ok(ReadOutcome::Absent),
                Some(MockEntry::Denied) => {
                    Err(ZarrzuelaError::access_denied("HTTP 403 denied"))
                }
                Some(MockEntry::Present { data, version }) => {
                    if let VersionPin::Exact(ref exp) = req.pin
                        && exp != &version
                    {
                        return Err(ZarrzuelaError::source_changed("generation missing"));
                    }
                    let size = data.len() as u64;
                    Ok(ReadOutcome::Present {
                        data,
                        version,
                        size_bytes: size,
                        wire_bytes: size,
                        attempts: 1,
                    })
                }
            }
        }

        fn get_range(
            &self,
            req: &ReadRequest,
            range: ByteRange,
        ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            self.range_calls.fetch_add(1, Ordering::SeqCst);
            self.last_pins
                .lock()
                .unwrap()
                .push((req.key.clone(), req.pin.clone()));
            match self.entries.lock().unwrap().get(&req.key).cloned() {
                None => Ok(ReadOutcome::Absent),
                Some(MockEntry::Denied) => {
                    Err(ZarrzuelaError::access_denied("HTTP 403 denied"))
                }
                Some(MockEntry::Present { data, version }) => {
                    if let VersionPin::Exact(ref exp) = req.pin
                        && exp != &version
                    {
                        return Err(ZarrzuelaError::source_changed("generation missing"));
                    }
                    let size = data.len() as u64;
                    range.validate_within(size)?;
                    let slice = data[range.start as usize..range.end as usize].to_vec();
                    let w = slice.len() as u64;
                    Ok(ReadOutcome::Present {
                        data: slice,
                        version,
                        size_bytes: size,
                        wire_bytes: w,
                        attempts: 1,
                    })
                }
            }
        }

        fn backend(&self) -> StoreBackend {
            self.backend
        }

        fn canonical_root(&self) -> &str {
            &self.root
        }

        fn supports_range_reads(&self) -> bool {
            true
        }
    }

    fn gcs_scope() -> AccessScope {
        AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap()
    }

    #[test]
    fn round_trip_export_and_parse_covers_all_dependency_roles() {
        let manifest = sample_gcs_manifest_all_roles();
        let json = export_complete_manifest(ExecutionStatus::Complete, &manifest).unwrap();
        let parsed = parse_and_validate(&json).unwrap();
        assert_eq!(parsed, manifest);

        let pins = ManifestPinSet::from_manifest(&parsed).unwrap();
        assert_eq!(pins.len(), 5);
        pins.verify_dependency_roles(true, true, true).unwrap();
        assert_eq!(
            pins.require_pin("2m_temperature/.zarray", ObjectRole::Metadata)
                .unwrap()
                .role(),
            ObjectRole::Metadata
        );
        assert_eq!(
            pins.require_pin("latitude/0", ObjectRole::Coordinate)
                .unwrap()
                .role(),
            ObjectRole::Coordinate
        );
        assert_eq!(
            pins.require_pin("forecast_meta/.zattrs", ObjectRole::Publication)
                .unwrap()
                .role(),
            ObjectRole::Publication
        );
        assert_eq!(
            pins.require_shard_index_pin("2m_temperature/c/0/0/0")
                .unwrap()
                .role(),
            ObjectRole::Measurement
        );
        assert!(
            pins.require_pin("2m_temperature/c/0/0/1", ObjectRole::Measurement)
                .unwrap()
                .is_fill_absent()
        );
    }

    #[test]
    fn export_rejects_or_omits_ineligible_scans_and_previews() {
        let manifest = sample_gcs_manifest_all_roles();
        assert!(export_for_preview().is_none());

        for status in [
            ExecutionStatus::Failed,
            ExecutionStatus::Cancelled,
            ExecutionStatus::Stopped,
        ] {
            assert_eq!(export_for_terminal_status(status, &manifest).unwrap(), None);
            assert_eq!(
                export_complete_manifest(status, &manifest)
                    .unwrap_err()
                    .code(),
                ErrorCode::InvalidManifest
            );
        }

        let mut reg = VersionRegistry::new(16);
        reg.record(
            "2m_temperature/.zarray",
            ObservedObjectVersion::present(
                ObjectRole::Metadata,
                Some(512),
                ObjectVersion::gcs_generation("100").unwrap(),
            ),
        )
        .unwrap();
        reg.record(
            "2m_temperature/c/0/0/0",
            ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
        )
        .unwrap();

        let src = sample_gcs_source();
        let req = sample_era5_request();
        let sel = ManifestSelection::from_request(&req);
        let proj = vec!["value".to_owned(), "point_id".to_owned()];

        assert!(
            export_manifest_from_registry(
                ExecutionStatus::Stopped,
                &src,
                &req.array_path,
                &sel,
                &proj,
                &reg,
                ManifestLimits::default(),
            )
            .unwrap()
            .is_none()
        );

        let exported = export_manifest_from_registry(
            ExecutionStatus::Complete,
            &src,
            &req.array_path,
            &sel,
            &proj,
            &reg,
            ManifestLimits::default(),
        )
        .unwrap()
        .expect("complete scan must emit manifest");
        let parsed = parse_and_validate(&exported).unwrap();
        assert_eq!(parsed.projection, vec!["point_id", "value"]);
        assert_eq!(parsed.objects.len(), 2);
    }

    #[test]
    fn validate_against_request_allows_objective_budget_change_and_rejects_mismatches() {
        let manifest = sample_gcs_manifest_all_roles();
        let src = sample_gcs_source();
        let mut req = sample_era5_request();
        req.objective = Objective::Bandwidth;
        req.memory_budget = MemoryBudget::new(1024 * 1024).unwrap();

        // Reordered projection set is accepted.
        validate_against_request(
            &manifest,
            &req,
            &src,
            &["units".into(), "value".into(), "point_id".into()],
        )
        .unwrap();

        // Projection mismatch -> invalid_manifest.
        assert_eq!(
            validate_against_request(&manifest, &req, &src, &["value".into()])
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Equivalent UTC timestamp formatting accepted; different range rejected.
        let mut same_time = req.clone();
        same_time.time_range =
            Some(TimeRange::parse_pair("2025-01-01T00:00:00.000Z", "2025-01-02T00:00:00Z").unwrap());
        validate_against_request(
            &manifest,
            &same_time,
            &src,
            &["point_id".into(), "value".into(), "units".into()],
        )
        .unwrap();

        let mut diff_time = req.clone();
        diff_time.time_range =
            Some(TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-03T00:00:00Z").unwrap());
        assert_eq!(
            validate_against_request(
                &manifest,
                &diff_time,
                &src,
                &["point_id".into(), "value".into(), "units".into()],
            )
            .unwrap_err()
            .code(),
            ErrorCode::InvalidManifest
        );

        // Cross-origin / wrong source rejected.
        let evil_src = SourceIdentity::new(
            Some("era5".into()),
            Some("arco-era5".into()),
            "gs://evil-bucket/store".into(),
        )
        .unwrap();
        assert_eq!(
            validate_against_request(
                &manifest,
                &req,
                &evil_src,
                &["point_id".into(), "value".into(), "units".into()],
            )
            .unwrap_err()
            .code(),
            ErrorCode::InvalidManifest
        );

        // Incompatible explicit asset pin rejected.
        let mut wrong_pin = req.clone();
        wrong_pin.asset = Some("other-asset".into());
        assert_eq!(
            validate_against_request(
                &manifest,
                &wrong_pin,
                &src,
                &["point_id".into(), "value".into(), "units".into()],
            )
            .unwrap_err()
            .code(),
            ErrorCode::InvalidManifest
        );
    }

    #[test]
    fn parse_and_validate_rejects_malformed_duplicate_escaping_credential_and_oversized() {
        let valid = sample_gcs_manifest_all_roles();
        let valid_json = export_complete_manifest(ExecutionStatus::Complete, &valid).unwrap();

        let bad_inputs = [
            "",
            "   ",
            "{not json",
            "[]",
            &format!("{valid_json} {valid_json}"),
            r#"{"manifest":{"schema_version":1,"schema_version":1}}"#,
            r#"{"manifest":{"schema_version":1,"source":"gs://b/p","collection_id":null,"asset_id":null,"array_path":"a","selection":{"slices":{"time":{"start":0,"stop":1},"time":{"start":0,"stop":2}}},"projection":[],"objects":[]}}"#,
            r#"{"manifest":{"schema_version":1,"source":"gs://b/p","extra":true}}"#,
            r#"{"manifest":{"schema_version":1},"extra":1}"#,
            // Unicode-escaped duplicate key collision
            r#"{"manifest":{"schema_version":1,"\u0073chema_version":1}}"#,
        ];
        for bad in bad_inputs {
            let err = parse_and_validate(bad).unwrap_err();
            assert_eq!(err.code(), ErrorCode::InvalidManifest, "input: {bad}");
        }

        // Excessive nesting depth.
        let deep = format!("{}{}", "{\"a\":".repeat(70), "1".to_owned() + &"}".repeat(70));
        assert_eq!(
            parse_and_validate(&deep).unwrap_err().code(),
            ErrorCode::InvalidManifest
        );

        // Oversized manifest bytes.
        let tiny_limits = ManifestLimits {
            max_bytes: 32,
            ..ManifestLimits::default()
        };
        assert_eq!(
            parse_and_validate_with_limits(&valid_json, tiny_limits)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Oversized object count.
        let obj_limits = ManifestLimits {
            max_objects: 2,
            ..ManifestLimits::default()
        };
        assert_eq!(
            parse_and_validate_with_limits(&valid_json, obj_limits)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Unsafe / escaping / credential-bearing keys and sources.
        let bad_keys = [
            "../escape",
            "a/../b",
            "./dot",
            "/etc/passwd",
            "a\\b",
            "a//b",
            "a\0b",
            "a\nb",
            "a?X-Goog-Signature=secret",
            "a#frag",
            "gs://bucket/key",
            "a/%2e%2e/b",
            "a/%00/b",
            "a%2fb",
            "a%5cb",
        ];
        for key in bad_keys {
            let mut m = valid.clone();
            m.objects[0].key = key.to_owned();
            assert_eq!(
                validate_manifest(&m, ManifestLimits::default())
                    .unwrap_err()
                    .code(),
                ErrorCode::InvalidManifest,
                "key should fail: {key:?}"
            );
        }

        for bad_source in [
            "gs://user:pw@bucket/p",
            "gs://bucket/p?access_token=ya29.secret",
            "s3://bucket/p",
            "https://storage.googleapis.com/b/p",
            "collection:era5",
            "relative/local.zarr",
            "/tmp/../escape.zarr",
            "/tmp/a%2e%2eb.zarr",
        ] {
            let mut m = valid.clone();
            m.source = bad_source.to_owned();
            let err = validate_manifest(&m, ManifestLimits::default()).unwrap_err();
            assert_eq!(err.code(), ErrorCode::InvalidManifest, "src: {bad_source}");
            assert!(!err.message().contains("ya29.secret"));
            assert!(!err.message().contains("user:pw"));
        }

        // Duplicate object key (even identical) rejected.
        let mut dup = valid.clone();
        dup.objects.push(dup.objects[0].clone());
        assert_eq!(
            validate_manifest(&dup, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Conflicting duplicate rejected in ManifestBuilder with SourceChanged.
        let mut builder = ManifestBuilder::new(
            sample_gcs_source(),
            ArrayPath::parse("2m_temperature").unwrap(),
            ManifestSelection::default(),
            vec!["value".into()],
            ManifestLimits::default(),
        )
        .unwrap();
        builder
            .record_present(
                "2m_temperature/.zarray",
                ObjectRole::Metadata,
                512,
                ObjectVersion::gcs_generation("1").unwrap(),
            )
            .unwrap();
        // Identical duplicate (e.g. cache hit) is accepted as no-op.
        builder
            .record_present(
                "2m_temperature/.zarray",
                ObjectRole::Metadata,
                512,
                ObjectVersion::gcs_generation("1").unwrap(),
            )
            .unwrap();
        // Conflicting version is rejected.
        assert_eq!(
            builder
                .record_present(
                    "2m_temperature/.zarray",
                    ObjectRole::Metadata,
                    512,
                    ObjectVersion::gcs_generation("2").unwrap(),
                )
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );

        // Mixed backend entries rejected (GCS source with local file_identity).
        let mut mixed = valid.clone();
        mixed.objects.push(
            ManifestObject::present(
                "local/0",
                ObjectRole::Measurement,
                16,
                ObjectVersion::Local(sample_local_identity(16, 100, 9)),
            )
            .unwrap(),
        );
        assert_eq!(
            validate_manifest(&mixed, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Local file_identity.len != size_bytes rejected.
        let mut bad_local = VersionManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            source: "/tmp/grid.zarr".into(),
            collection_id: None,
            asset_id: None,
            array_path: "temperature".into(),
            selection: ManifestSelection::default(),
            projection: vec!["value".into()],
            objects: vec![
                ManifestObject::present(
                    "temperature/.zarray",
                    ObjectRole::Metadata,
                    128,
                    ObjectVersion::Local(sample_local_identity(256, 100, 1)),
                )
                .unwrap(),
            ],
        };
        assert_eq!(
            validate_manifest(&bad_local, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
        bad_local.objects[0].size_bytes = Some(256);
        assert!(validate_manifest(&bad_local, ManifestLimits::default()).is_ok());

        // Unsupported schema version.
        let mut bad_ver = valid;
        bad_ver.schema_version = 99;
        assert_eq!(
            validate_manifest(&bad_ver, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
    }

    #[test]
    fn pin_set_enforces_latest_fallback_rejection_cache_hits_and_role_checks() {
        let manifest = sample_gcs_manifest_all_roles();
        let pins = ManifestPinSet::from_manifest(&manifest).unwrap();

        // Unpinned object MUST fail InvalidManifest (no latest fallback).
        assert_eq!(
            pins.require_pin("2m_temperature/c/9/9/9", ObjectRole::Measurement)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
        // Wrong role rejected.
        assert_eq!(
            pins.require_pin("2m_temperature/.zarray", ObjectRole::Measurement)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Cache hit matching exact pin passes; wrong generation or size fails SourceChanged.
        let meta_ver = ObjectVersion::gcs_generation("1700000000000001").unwrap();
        pins.verify_cache_hit("2m_temperature/.zarray", ObjectRole::Metadata, 512, &meta_ver)
            .unwrap();
        assert_eq!(
            pins.verify_cache_hit(
                "2m_temperature/.zarray",
                ObjectRole::Metadata,
                512,
                &ObjectVersion::gcs_generation("999").unwrap(),
            )
            .unwrap_err()
            .code(),
            ErrorCode::SourceChanged
        );
        assert_eq!(
            pins.verify_cache_hit("2m_temperature/.zarray", ObjectRole::Metadata, 513, &meta_ver)
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );
        assert_eq!(
            pins.verify_cache_hit("unpinned/0", ObjectRole::Measurement, 10, &meta_ver)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
    }

    #[test]
    fn pinned_object_store_verifies_gcs_generations_absence_and_denial() {
        let gcs_root = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3";
        let meta_ver = ObjectVersion::gcs_generation("1700000000000001").unwrap();
        let meas_ver = ObjectVersion::gcs_generation("1700000000000004").unwrap();
        let coord_ver = ObjectVersion::gcs_generation("1700000000000002").unwrap();

        let mock = MockStore::new(StoreBackend::Gcs, gcs_root);
        mock.insert_present("2m_temperature/.zarray", vec![1u8; 512], meta_ver.clone());
        mock.insert_present("latitude/0", vec![2u8; 2048], coord_ver);
        mock.insert_present("2m_temperature/c/0/0/0", vec![3u8; 16384], meas_ver);

        let pins = Arc::new(ManifestPinSet::from_manifest(&sample_gcs_manifest_all_roles()).unwrap());
        let pinned = PinnedObjectStore::new(mock, pins).unwrap();
        let scope = gcs_scope();
        let cancel = CancelToken::new();

        // 1. Unpinned read dispatches ZERO inner requests and fails InvalidManifest.
        let unpinned_req = ReadRequest::new(
            scope.clone(),
            "2m_temperature/c/1/1/1",
            ObjectRole::Measurement,
            VersionPin::Any,
            cancel.clone(),
        )
        .unwrap();
        assert_eq!(
            pinned.get_object(&unpinned_req).unwrap_err().code(),
            ErrorCode::InvalidManifest
        );
        assert_eq!(pinned.inner().total_calls(), 0);

        // 2. Pinned metadata read sends VersionPin::Exact.
        let meta_req = ReadRequest::new(
            scope.clone(),
            "2m_temperature/.zarray",
            ObjectRole::Metadata,
            VersionPin::Any,
            cancel.clone(),
        )
        .unwrap();
        let out = pinned.get_object(&meta_req).unwrap();
        assert!(out.is_present());
        assert_eq!(
            pinned.inner().last_pins.lock().unwrap().last().unwrap(),
            &(
                "2m_temperature/.zarray".to_owned(),
                VersionPin::Exact(meta_ver.clone())
            )
        );

        // 3. Pinned range read succeeds within bounds.
        let meas_req = ReadRequest::new(
            scope.clone(),
            "2m_temperature/c/0/0/0",
            ObjectRole::Measurement,
            VersionPin::Any,
            cancel.clone(),
        )
        .unwrap();
        let ranged = pinned
            .get_range(&meas_req, ByteRange::new(0, 16).unwrap())
            .unwrap();
        assert_eq!(ranged.present_data().unwrap().len(), 16);

        // 4. Fill-absent chunk verified via head_object only (no payload GET).
        let absent_req = ReadRequest::new(
            scope.clone(),
            "2m_temperature/c/0/0/1",
            ObjectRole::Measurement,
            VersionPin::Any,
            cancel.clone(),
        )
        .unwrap();
        let gets_before = pinned.inner().get_calls.load(Ordering::SeqCst);
        assert!(pinned.get_object(&absent_req).unwrap().is_absent());
        assert_eq!(pinned.inner().get_calls.load(Ordering::SeqCst), gets_before);

        // 5. Fill-absent chunk appearing later fails SourceChanged without payload GET.
        pinned.inner().insert_present(
            "2m_temperature/c/0/0/1",
            vec![9u8; 64],
            ObjectVersion::gcs_generation("1700000000009999").unwrap(),
        );
        assert_eq!(
            pinned.get_object(&absent_req).unwrap_err().code(),
            ErrorCode::SourceChanged
        );
        assert_eq!(pinned.inner().get_calls.load(Ordering::SeqCst), gets_before);

        // 6. Changed metadata generation fails SourceChanged.
        pinned.inner().insert_present(
            "2m_temperature/.zarray",
            vec![1u8; 512],
            ObjectVersion::gcs_generation("1700000000008888").unwrap(),
        );
        assert_eq!(
            pinned.get_object(&meta_req).unwrap_err().code(),
            ErrorCode::SourceChanged
        );

        // 7. Missing old generation fails SourceChanged.
        pinned.inner().remove("latitude/0");
        let coord_req = ReadRequest::new(
            scope.clone(),
            "latitude/0",
            ObjectRole::Coordinate,
            VersionPin::Any,
            cancel.clone(),
        )
        .unwrap();
        assert_eq!(
            pinned.get_object(&coord_req).unwrap_err().code(),
            ErrorCode::SourceChanged
        );

        // 8. Access denial propagates as AccessDenied.
        pinned.inner().insert_denied("forecast_meta/.zattrs");
        let pub_req = ReadRequest::new(
            scope,
            "forecast_meta/.zattrs",
            ObjectRole::Publication,
            VersionPin::Any,
            cancel,
        )
        .unwrap();
        assert_eq!(
            pinned.get_object(&pub_req).unwrap_err().code(),
            ErrorCode::AccessDenied
        );
    }

    #[test]
    fn local_mutation_detected_on_size_mtime_or_inode_change() {
        let orig_id = sample_local_identity(1024, 1_700_000_000, 42);
        let mut builder = ManifestBuilder::new(
            sample_local_source(),
            ArrayPath::parse("temperature").unwrap(),
            ManifestSelection::default(),
            vec!["value".into()],
            ManifestLimits::default(),
        )
        .unwrap();
        builder
            .record_present(
                "temperature/0.0.0",
                ObjectRole::Measurement,
                1024,
                ObjectVersion::Local(orig_id),
            )
            .unwrap();
        let manifest = builder.build().unwrap();
        let pins = ManifestPinSet::from_manifest(&manifest).unwrap();

        // Exact match succeeds.
        pins.verify_observed_present(
            "temperature/0.0.0",
            ObjectRole::Measurement,
            1024,
            &ObjectVersion::Local(orig_id),
        )
        .unwrap();

        // Same size but mutated mtime fails SourceChanged.
        let mtime_changed = sample_local_identity(1024, 1_700_000_001, 42);
        assert_eq!(
            pins.verify_observed_present(
                "temperature/0.0.0",
                ObjectRole::Measurement,
                1024,
                &ObjectVersion::Local(mtime_changed),
            )
            .unwrap_err()
            .code(),
            ErrorCode::SourceChanged
        );

        // Same size and mtime but replaced inode fails SourceChanged.
        let inode_changed = sample_local_identity(1024, 1_700_000_000, 99);
        assert_eq!(
            pins.verify_observed_present(
                "temperature/0.0.0",
                ObjectRole::Measurement,
                1024,
                &ObjectVersion::Local(inode_changed),
            )
            .unwrap_err()
            .code(),
            ErrorCode::SourceChanged
        );

        // Deleted local file fails SourceChanged.
        assert_eq!(
            pins.verify_observed_absent("temperature/0.0.0", ObjectRole::Measurement)
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );
    }

    #[test]
    fn parse_and_validate_file_reads_valid_and_rejects_oversized_or_directory() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("zarrzuela-manifest-test-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("replay.json");

        let manifest = sample_gcs_manifest_all_roles();
        let json = export_complete_manifest(ExecutionStatus::Complete, &manifest).unwrap();
        std::fs::write(&file, &json).unwrap();

        let parsed = parse_and_validate_file(&file, ManifestLimits::default()).unwrap();
        assert_eq!(parsed, manifest);

        // Reject directory path.
        assert_eq!(
            parse_and_validate_file(&dir, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // Reject oversized file.
        assert_eq!(
            parse_and_validate_file(
                &file,
                ManifestLimits {
                    max_bytes: 16,
                    ..ManifestLimits::default()
                },
            )
            .unwrap_err()
            .code(),
            ErrorCode::InvalidManifest
        );

        // Reject missing file.
        assert_eq!(
            parse_and_validate_file(dir.join("missing.json"), ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_selection_rejects_invalid_combinations() {
        let base = sample_gcs_manifest_all_roles();

        let mut mixed = base.clone();
        mixed
            .selection
            .slices
            .insert("time".into(), SliceRange::new(0, 1).unwrap());
        assert_eq!(
            validate_manifest(&mixed, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        let mut both_spatial = base.clone();
        both_spatial.selection.bbox = Some(BBox::new(0.0, 0.0, 1.0, 1.0).unwrap());
        assert_eq!(
            validate_manifest(&both_spatial, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        let mut mixed_products = base;
        mixed_products.selection.init_time = Some("2026-12-22T00:00:00Z".into());
        mixed_products.selection.lead_range = Some(LeadRange::new(1, 49).unwrap());
        assert_eq!(
            validate_manifest(&mixed_products, ManifestLimits::default())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );
    }
}
