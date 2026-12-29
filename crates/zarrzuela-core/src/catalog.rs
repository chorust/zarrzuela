//! Offline STAC 1.1 catalog loader, validator, and case-sensitive asset resolver.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::{
    contains_credential_material, sanitize_message, SourceSpec, ZarrzuelaError,
};

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_catalog.rs"));
}

/// Optional operator-controlled equivalence claim parsed from local test catalogs.
/// Membership in the same collection never implies equivalence by itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivalenceProof {
    pub revision: String,
    pub group: String,
}

/// Single validated data asset belonging to a STAC collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogAsset {
    pub collection_id: String,
    pub asset_id: String,
    pub href: String,
    pub media_type: String,
    pub title: String,
    pub description: String,
    pub access_description: String,
    pub roles: Vec<String>,
    pub extent_json: String,
    pub equivalence: Option<EquivalenceProof>,
}

/// One row emitted by `zarrzuela_catalog()` matching the SQL contract exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogRow {
    pub collection_id: String,
    pub title: String,
    pub description: String,
    pub asset_id: String,
    pub href: String,
    pub media_type: String,
    pub access_description: String,
    pub extent_json: String,
}

/// Validated STAC 1.1 collection with its data assets and optional declared primary asset ID.
/// Note: `primary_asset` grants NO trust, permissions, billing authority, or equivalence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogCollection {
    pub id: String,
    pub title: String,
    pub description: String,
    pub extent_json: String,
    pub primary_asset: Option<String>,
    pub assets: BTreeMap<String, CatalogAsset>,
}

/// Validated, immutable STAC 1.1 catalog root and its direct child collections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    pub id: String,
    pub description: String,
    pub digest: String,
    collections: BTreeMap<String, CatalogCollection>,
}

impl Catalog {
    /// Loads the embedded bundled catalog with zero filesystem or network I/O.
    pub fn load_embedded() -> Result<Self, ZarrzuelaError> {
        let root_val = parse_json_strict(embedded::EMBEDDED_CATALOG_JSON, "embedded catalog.json")?;
        let root_obj = validate_stac_root(&root_val, "embedded catalog.json")?;
        let catalog_id = required_non_empty_str(root_obj, "id", "embedded catalog.json")?;
        let description = optional_str(root_obj, "description").unwrap_or_default();

        let mut embedded_map: BTreeMap<&str, &str> = BTreeMap::new();
        for &(href, body) in embedded::EMBEDDED_COLLECTIONS {
            embedded_map.insert(href, body);
        }

        let child_hrefs = extract_child_link_hrefs(root_obj, "embedded catalog.json")?;
        let mut hasher = Sha256::new();
        hasher.update(embedded::EMBEDDED_CATALOG_JSON.as_bytes());

        let mut collections = BTreeMap::new();
        for href in child_hrefs {
            validate_safe_local_link(&href)?;
            let body = embedded_map.get(href.as_str()).ok_or_else(|| {
                ZarrzuelaError::corrupt_data(format!(
                    "embedded collection missing for child link '{href}'"
                ))
            })?;
            hasher.update(body.as_bytes());
            let col_val = parse_json_strict(body, &format!("embedded collection '{href}'"))?;
            let col = parse_collection(&col_val, None, &href)?;
            if collections.contains_key(&col.id) {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "duplicate collection id '{}' in embedded catalog",
                    col.id
                )));
            }
            collections.insert(col.id.clone(), col);
        }

        Ok(Self {
            id: catalog_id,
            description,
            digest: hex_digest(hasher.finalize()),
            collections,
        })
    }

    /// Loads and validates a local STAC 1.1 root catalog from disk.
    /// Rejects remote traversal, escaping symlinks, path traversal, duplicate JSON keys,
    /// duplicate collection/asset IDs, and credential-bearing hrefs.
    pub fn load_local(path: impl AsRef<Path>) -> Result<Self, ZarrzuelaError> {
        let raw_path = path.as_ref();
        let canon_root_file = raw_path.canonicalize().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                ZarrzuelaError::unknown_source(format!("catalog file not found: {}", raw_path.display()))
            }
            std::io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied(format!("permission denied reading catalog: {e}"))
            }
            _ => ZarrzuelaError::corrupt_data(format!("failed to resolve catalog path: {e}")),
        })?;
        let root_dir = canon_root_file.parent().ok_or_else(|| {
            ZarrzuelaError::corrupt_data("catalog path has no parent directory")
        })?;

        let root_bytes = fs::read_to_string(&canon_root_file).map_err(|e| match e.kind() {
            std::io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied(format!("permission denied reading catalog: {e}"))
            }
            std::io::ErrorKind::NotFound => {
                ZarrzuelaError::unknown_source("catalog file not found")
            }
            _ => ZarrzuelaError::corrupt_data(format!("failed to read catalog file: {e}")),
        })?;

        let root_val = parse_json_strict(&root_bytes, "catalog.json")?;
        let root_obj = validate_stac_root(&root_val, "catalog.json")?;
        let catalog_id = required_non_empty_str(root_obj, "id", "catalog.json")?;
        let description = optional_str(root_obj, "description").unwrap_or_default();

        let child_hrefs = extract_child_link_hrefs(root_obj, "catalog.json")?;
        let mut hasher = Sha256::new();
        hasher.update(root_bytes.as_bytes());

        let mut collections = BTreeMap::new();
        for href in child_hrefs {
            validate_safe_local_link(&href)?;
            let clean_rel = normalize_relative_path(&href)?;
            let candidate = root_dir.join(&clean_rel);
            let canon_child = candidate.canonicalize().map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => {
                    ZarrzuelaError::unknown_source(format!("collection file not found for link '{href}'"))
                }
                std::io::ErrorKind::PermissionDenied => {
                    ZarrzuelaError::access_denied(format!("permission denied reading collection: {e}"))
                }
                _ => ZarrzuelaError::corrupt_data(format!("failed to resolve collection link '{href}': {e}")),
            })?;
            if !canon_child.starts_with(root_dir) {
                return Err(ZarrzuelaError::access_denied(format!(
                    "catalog link traversal escapes root directory: '{href}'"
                )));
            }
            if !canon_child.is_file() {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "collection link '{href}' does not refer to a regular file"
                )));
            }

            let col_bytes = fs::read_to_string(&canon_child).map_err(|e| match e.kind() {
                std::io::ErrorKind::PermissionDenied => {
                    ZarrzuelaError::access_denied(format!("permission denied reading collection: {e}"))
                }
                _ => ZarrzuelaError::corrupt_data(format!("failed to read collection '{href}': {e}")),
            })?;
            hasher.update(col_bytes.as_bytes());
            let col_val = parse_json_strict(&col_bytes, &href)?;
            let col_dir = canon_child.parent();
            let col = parse_collection(&col_val, col_dir, &href)?;
            if collections.contains_key(&col.id) {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "duplicate collection id '{}' in catalog",
                    col.id
                )));
            }
            collections.insert(col.id.clone(), col);
        }

        Ok(Self {
            id: catalog_id,
            description,
            digest: hex_digest(hasher.finalize()),
            collections,
        })
    }

    /// Returns all data asset rows sorted deterministically by `(collection_id, asset_id)`.
    #[must_use]
    pub fn list_rows(&self) -> Vec<CatalogRow> {
        let mut rows = Vec::new();
        for col in self.collections.values() {
            for asset in col.assets.values() {
                rows.push(CatalogRow {
                    collection_id: col.id.clone(),
                    title: col.title.clone(),
                    description: col.description.clone(),
                    asset_id: asset.asset_id.clone(),
                    href: asset.href.clone(),
                    media_type: asset.media_type.clone(),
                    access_description: asset.access_description.clone(),
                    extent_json: asset.extent_json.clone(),
                });
            }
        }
        rows
    }

    /// Case-sensitive collection lookup.
    pub fn resolve_collection(&self, collection_id: &str) -> Result<&CatalogCollection, ZarrzuelaError> {
        if collection_id.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "collection_id must not be empty",
            ));
        }
        self.collections.get(collection_id).ok_or_else(|| {
            ZarrzuelaError::unknown_source(format!("unknown collection '{collection_id}'"))
        })
    }

    /// Case-sensitive asset lookup inside a collection.
    pub fn resolve_asset(
        &self,
        collection_id: &str,
        asset_id: &str,
    ) -> Result<&CatalogAsset, ZarrzuelaError> {
        let col = self.resolve_collection(collection_id)?;
        if asset_id.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "asset_id must not be empty",
            ));
        }
        col.assets.get(asset_id).ok_or_else(|| {
            ZarrzuelaError::unknown_source(format!(
                "unknown asset '{asset_id}' in collection '{collection_id}'"
            ))
        })
    }

    #[must_use]
    pub fn collections(&self) -> &BTreeMap<String, CatalogCollection> {
        &self.collections
    }
}

/// Parses JSON while rejecting duplicate object keys at EVERY nesting level.
fn parse_json_strict(raw: &str, label: &str) -> Result<Value, ZarrzuelaError> {
    let mut de = serde_json::Deserializer::from_str(raw);
    let val = StrictValueSeed
        .deserialize(&mut de)
        .map_err(|e| ZarrzuelaError::corrupt_data(format!("invalid JSON in {label}: {e}")))?;
    de.end()
        .map_err(|e| ZarrzuelaError::corrupt_data(format!("trailing data in {label}: {e}")))?;
    Ok(val)
}

struct StrictValueSeed;

impl<'de> DeserializeSeed<'de> for StrictValueSeed {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictValueVisitor)
    }
}

struct StrictValueVisitor;

impl<'de> Visitor<'de> for StrictValueVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| de::Error::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut arr = Vec::new();
        while let Some(elem) = seq.next_element_seed(StrictValueSeed)? {
            arr.push(elem);
        }
        Ok(Value::Array(arr))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut out = serde_json::Map::new();
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate JSON key '{key}'")));
            }
            let val = map.next_value_seed(StrictValueSeed)?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

fn validate_stac_root<'a>(
    val: &'a Value,
    label: &str,
) -> Result<&'a serde_json::Map<String, Value>, ZarrzuelaError> {
    let obj = val
        .as_object()
        .ok_or_else(|| ZarrzuelaError::corrupt_data(format!("{label} must be a JSON object")))?;
    let stac_version = required_non_empty_str(obj, "stac_version", label)?;
    if !stac_version.starts_with("1.1") {
        return Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported stac_version '{stac_version}' in {label}; expected 1.1.x"
        )));
    }
    let stac_type = required_non_empty_str(obj, "type", label)?;
    if stac_type != "Catalog" {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "expected STAC type 'Catalog' in {label}, got '{stac_type}'"
        )));
    }
    Ok(obj)
}

fn extract_child_link_hrefs(
    obj: &serde_json::Map<String, Value>,
    label: &str,
) -> Result<Vec<String>, ZarrzuelaError> {
    let links = obj
        .get("links")
        .and_then(Value::as_array)
        .ok_or_else(|| ZarrzuelaError::corrupt_data(format!("{label} missing 'links' array")))?;
    let mut out = Vec::new();
    for link in links {
        let lobj = link.as_object().ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!("{label} link entry must be an object"))
        })?;
        if lobj.get("rel").and_then(Value::as_str) == Some("child") {
            let href = required_non_empty_str(lobj, "href", &format!("{label} child link"))?;
            out.push(href);
        }
    }
    Ok(out)
}

fn validate_safe_local_link(href: &str) -> Result<(), ZarrzuelaError> {
    if href.is_empty() || href.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_selection(
            "catalog child link must be non-empty without control characters",
        ));
    }
    if contains_credential_material(href) {
        return Err(ZarrzuelaError::access_denied(
            "credential-bearing catalog link rejected",
        ));
    }
    if href.contains("://") {
        return Err(ZarrzuelaError::access_denied(
            "remote catalog traversal is forbidden",
        ));
    }
    if href.starts_with('/') || href.starts_with('\\') || href.contains('\\') {
        return Err(ZarrzuelaError::access_denied(
            "catalog child link traversal is forbidden",
        ));
    }
    if href.contains(['?', '#']) {
        return Err(ZarrzuelaError::invalid_selection(
            "catalog child link must not contain query or fragment delimiters",
        ));
    }
    for seg in href.split('/') {
        if seg == ".." {
            return Err(ZarrzuelaError::access_denied(
                "catalog child link parent traversal is forbidden",
            ));
        }
        if seg.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "catalog child link contains empty path segment",
            ));
        }
    }
    Ok(())
}

fn normalize_relative_path(href: &str) -> Result<PathBuf, ZarrzuelaError> {
    let mut out = PathBuf::new();
    for seg in href.split('/') {
        match seg {
            "" => {
                return Err(ZarrzuelaError::invalid_selection(
                    "relative path contains empty segment",
                ));
            }
            "." => {}
            ".." => {
                return Err(ZarrzuelaError::access_denied(
                    "parent directory traversal is forbidden",
                ));
            }
            other => out.push(other),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(ZarrzuelaError::invalid_selection(
            "relative path resolves to empty",
        ));
    }
    Ok(out)
}

fn parse_collection(
    val: &Value,
    collection_dir: Option<&Path>,
    label: &str,
) -> Result<CatalogCollection, ZarrzuelaError> {
    let obj = val
        .as_object()
        .ok_or_else(|| ZarrzuelaError::corrupt_data(format!("{label} must be a JSON object")))?;
    let stac_version = required_non_empty_str(obj, "stac_version", label)?;
    if !stac_version.starts_with("1.1") {
        return Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported stac_version '{stac_version}' in {label}"
        )));
    }
    let stac_type = required_non_empty_str(obj, "type", label)?;
    if stac_type != "Collection" {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "expected STAC type 'Collection' in {label}, got '{stac_type}'"
        )));
    }
    let id = required_non_empty_str(obj, "id", label)?;
    let title = optional_str(obj, "title").unwrap_or_else(|| id.clone());
    let description = optional_str(obj, "description").unwrap_or_default();
    let extent_json = match obj.get("extent") {
        Some(ext) => serde_json::to_string(ext).unwrap_or_else(|_| "{}".to_owned()),
        None => "{}".to_owned(),
    };

    let primary_asset = match obj.get("zarrzuela:primary_asset") {
        None => None,
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "zarrzuela:primary_asset in collection '{id}' must be a non-empty string"
            )));
        }
    };

    let assets_obj = obj
        .get("assets")
        .and_then(Value::as_object)
        .ok_or_else(|| ZarrzuelaError::corrupt_data(format!("{label} missing 'assets' object")))?;

    let mut assets = BTreeMap::new();
    for (asset_id, asset_val) in assets_obj {
        if asset_id.is_empty() {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "collection '{id}' contains an empty asset id"
            )));
        }
        let aobj = asset_val.as_object().ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "asset '{asset_id}' in collection '{id}' must be an object"
            ))
        })?;
        let roles: Vec<String> = match aobj.get("roles") {
            None => Vec::new(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect(),
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "asset '{asset_id}' roles must be an array"
                )));
            }
        };
        if !roles.iter().any(|r| r == "data") {
            continue;
        }

        let raw_href = required_non_empty_str(aobj, "href", &format!("asset '{asset_id}'"))?;
        let resolved_href = resolve_asset_href(&raw_href, collection_dir)?;
        let media_type =
            optional_str(aobj, "type").unwrap_or_else(|| "application/vnd+zarr".to_owned());
        let asset_title = optional_str(aobj, "title").unwrap_or_else(|| title.clone());
        let asset_desc = optional_str(aobj, "description").unwrap_or_else(|| description.clone());
        let access_description =
            derive_access_description(aobj, &resolved_href, &description);
        let equivalence = parse_equivalence_proof(aobj)?;

        assets.insert(
            asset_id.clone(),
            CatalogAsset {
                collection_id: id.clone(),
                asset_id: asset_id.clone(),
                href: resolved_href,
                media_type,
                title: asset_title,
                description: asset_desc,
                access_description,
                roles,
                extent_json: extent_json.clone(),
                equivalence,
            },
        );
    }

    if let Some(ref primary) = primary_asset
        && !assets.contains_key(primary)
    {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "zarrzuela:primary_asset '{primary}' does not match any data asset in collection '{id}'"
        )));
    }

    Ok(CatalogCollection {
        id,
        title,
        description,
        extent_json,
        primary_asset,
        assets,
    })
}

fn resolve_asset_href(raw_href: &str, collection_dir: Option<&Path>) -> Result<String, ZarrzuelaError> {
    if raw_href.is_empty() || raw_href.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_selection(
            "asset href must not be empty or contain control characters",
        ));
    }
    if contains_credential_material(raw_href) {
        return Err(ZarrzuelaError::access_denied(
            "credential-bearing asset href rejected",
        ));
    }
    if raw_href.contains("://") {
        let parsed = SourceSpec::parse(raw_href)?;
        return match parsed {
            SourceSpec::GcsUri { .. } => Ok(parsed.canonical_string()),
            _ => Err(ZarrzuelaError::unsupported_layout(
                "unsupported asset href scheme",
            )),
        };
    }
    if raw_href.starts_with('/') || raw_href.starts_with('\\') || raw_href.contains('\\') {
        return Err(ZarrzuelaError::access_denied(
            "local asset href must be a safe relative path",
        ));
    }
    if raw_href.contains(['?', '#']) {
        return Err(ZarrzuelaError::invalid_selection(
            "local asset href must not contain query or fragment delimiters",
        ));
    }
    let clean_rel = normalize_relative_path(raw_href)?;
    let Some(base_dir) = collection_dir else {
        return Err(ZarrzuelaError::corrupt_data(
            "embedded catalog cannot resolve relative local asset hrefs",
        ));
    };
    let joined = base_dir.join(&clean_rel);
    // Normalize lexically so unresolved synthetic fixture targets stay clean absolute paths.
    let mut normalized = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(ZarrzuelaError::access_denied(
                    "asset href traversal is forbidden",
                ));
            }
            other => normalized.push(other),
        }
    }
    let s = normalized.to_str().ok_or_else(|| {
        ZarrzuelaError::invalid_selection("resolved asset path is not valid UTF-8")
    })?;
    Ok(s.to_owned())
}

fn derive_access_description(
    asset_obj: &serde_json::Map<String, Value>,
    href: &str,
    collection_desc: &str,
) -> String {
    if let Some(explicit) = optional_str(asset_obj, "zarrzuela:access")
        && !explicit.is_empty()
    {
        return sanitize_message(&explicit);
    }
    if collection_desc.to_ascii_lowercase().contains("requires approval") {
        return "Authorized access required (user ADC / approved principal); no credentials stored in catalog.".to_owned();
    }
    if href.starts_with("gs://gcp-public-data-") {
        return "Public anonymous GCS access; verify source bucket policy at read time."
            .to_owned();
    }
    if href.starts_with("gs://") {
        return "GCS access governed by caller authorization and bucket billing policy.".to_owned();
    }
    "Local filesystem access governed by DuckDB host external-access policy.".to_owned()
}

fn parse_equivalence_proof(
    asset_obj: &serde_json::Map<String, Value>,
) -> Result<Option<EquivalenceProof>, ZarrzuelaError> {
    let Some(val) = asset_obj.get("zarrzuela:equivalence") else {
        return Ok(None);
    };
    let obj = val.as_object().ok_or_else(|| {
        ZarrzuelaError::corrupt_data("zarrzuela:equivalence must be a JSON object")
    })?;
    let revision = required_non_empty_str(obj, "revision", "zarrzuela:equivalence")?;
    let group = required_non_empty_str(obj, "group", "zarrzuela:equivalence")?;
    Ok(Some(EquivalenceProof { revision, group }))
}

fn required_non_empty_str(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    label: &str,
) -> Result<String, ZarrzuelaError> {
    match obj.get(key).and_then(Value::as_str) {
        Some(s) if !s.is_empty() => Ok(s.to_owned()),
        _ => Err(ZarrzuelaError::corrupt_data(format!(
            "{label} missing or empty string field '{key}'"
        ))),
    }
}

fn optional_str(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(ToOwned::to_owned)
}

fn hex_digest(bytes: impl AsRef<[u8]>) -> String {
    let mut hex = String::with_capacity(bytes.as_ref().len() * 2);
    for b in bytes.as_ref() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ErrorCode;

    fn fixture_root(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test/fixtures/catalogs")
            .join(name)
            .join("catalog.json")
    }

    #[test]
    fn embedded_catalog_lists_two_products_offline_without_secrets() {
        let cat = Catalog::load_embedded().unwrap();
        let rows = cat.list_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].collection_id, "era5");
        assert_eq!(rows[0].asset_id, "arco-hourly");
        assert_eq!(
            rows[0].href,
            "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
        );
        assert_eq!(rows[0].media_type, "application/vnd+zarr");
        assert!(!rows[0].access_description.is_empty());
        assert!(serde_json::from_str::<Value>(&rows[0].extent_json).is_ok());

        assert_eq!(rows[1].collection_id, "weathernext3");
        assert_eq!(rows[1].asset_id, "canonical-statistics");
        assert_eq!(
            rows[1].href,
            "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr"
        );
        assert!(rows[1]
            .access_description
            .to_ascii_lowercase()
            .contains("authorized"));

        // Case-sensitive resolution.
        assert!(cat.resolve_asset("era5", "arco-hourly").is_ok());
        assert_eq!(
            cat.resolve_collection("ERA5").unwrap_err().code(),
            ErrorCode::UnknownSource
        );
        assert_eq!(
            cat.resolve_asset("era5", "ARCO-HOURLY").unwrap_err().code(),
            ErrorCode::UnknownSource
        );
        assert_eq!(
            cat.resolve_asset("era5", "missing").unwrap_err().code(),
            ErrorCode::UnknownSource
        );
    }

    #[test]
    fn local_override_resolves_relative_hrefs_and_filters_non_data_roles() {
        let cat = Catalog::load_local(fixture_root("valid")).unwrap();
        let rows = cat.list_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].asset_id, "alternate-grid");
        assert!(rows[0]
            .href
            .ends_with("test/fixtures/catalogs/valid/synthetic/stores/grid_v3.zarr"));
        assert_eq!(rows[1].asset_id, "primary-grid");
        assert!(rows[1]
            .href
            .ends_with("test/fixtures/catalogs/valid/synthetic/stores/grid_v2.zarr"));
        assert!(rows.iter().all(|r| r.asset_id != "readme-doc"));

        let col = cat.resolve_collection("synthetic").unwrap();
        assert_eq!(col.primary_asset.as_deref(), Some("primary-grid"));
    }

    #[test]
    fn rejects_all_invalid_catalog_fixtures() {
        let dup_primary = Catalog::load_local(fixture_root("primary_duplicate")).unwrap_err();
        assert_eq!(dup_primary.code(), ErrorCode::CorruptData);
        assert!(dup_primary.message().contains("duplicate"));

        let missing_primary =
            Catalog::load_local(fixture_root("primary_nonexistent")).unwrap_err();
        assert_eq!(missing_primary.code(), ErrorCode::InvalidSelection);
        assert!(missing_primary.message().contains("primary"));

        let dup_col = Catalog::load_local(fixture_root("dup_collection_id")).unwrap_err();
        assert_eq!(dup_col.code(), ErrorCode::CorruptData);
        assert!(dup_col.message().contains("duplicate"));

        let dup_asset = Catalog::load_local(fixture_root("dup_asset_id")).unwrap_err();
        assert_eq!(dup_asset.code(), ErrorCode::CorruptData);
        assert!(dup_asset.message().contains("duplicate"));

        let remote = Catalog::load_local(fixture_root("remote_child")).unwrap_err();
        assert_eq!(remote.code(), ErrorCode::AccessDenied);
        assert!(remote.message().contains("remote"));

        let traversal = Catalog::load_local(fixture_root("traversal_child")).unwrap_err();
        assert_eq!(traversal.code(), ErrorCode::AccessDenied);
        assert!(traversal.message().contains("traversal"));

        let cred = Catalog::load_local(fixture_root("credential_href")).unwrap_err();
        assert_eq!(cred.code(), ErrorCode::AccessDenied);
        assert!(!cred.message().contains("TopSecret123"));
        assert!(!cred.message().contains("deadbeef"));
    }
}
