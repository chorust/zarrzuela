//! Trusted product adapters, shared coordinate resolution interfaces, and publication states.

pub mod era5;
pub mod grid;
pub mod weathernext3;

pub use era5::{
    Era5Adapter, Era5Coordinates, Era5FieldKind, Era5PublicationLimits, Era5ResolvedQuery,
    Era5TimeAxis,
};
pub use weathernext3::{
    WeatherNext3Adapter, Wn3ArrayPath, Wn3GroupCoordinates, Wn3Publication, Wn3ResolvedQuery,
};

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::layout::ArrayDescriptor;
use crate::model::{
    ColumnDef, ManifestObject, OutputSchema, ScanRequest, SourceSpec, ZarrzuelaError,
};
use crate::runtime::MemoryPool;
use crate::selection::CompiledSelection;
use crate::store::identity::AccessScope;
use crate::store::{CancelToken, ObjectStore, VersionPin};

pub use grid::{
    exact_coordinate_index, resolve_bbox, resolve_locations, AxisDirection, CoordinateAxis,
    LongitudeAxis, MatchedLocation, ResolvedBBox,
};

/// Trusted direct GCS URI for Google ARCO ERA5 hourly reanalysis.
pub const ARCO_ERA5_URI: &str =
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3";

/// Trusted direct GCS URI for WeatherNext 3 canonical statistics.
pub const WEATHERNEXT3_URI: &str =
    "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr";

/// Recognized product semantics (independent of catalog vs direct URI access).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProductKind {
    Generic,
    Era5,
    WeatherNext3,
}

/// Publication readiness state reported by a product adapter before reading measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicationStatus {
    Published,
    Provisional,
    Unpublished,
}

/// Trusted static metadata identifying a recognized weather product store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedProductProfile {
    pub kind: ProductKind,
    pub collection_id: String,
    pub canonical_uri: String,
    pub requires_auth: bool,
    pub allows_anonymous: bool,
}

impl TrustedProductProfile {
    #[must_use]
    pub fn era5() -> Self {
        Self {
            kind: ProductKind::Era5,
            collection_id: "era5".to_owned(),
            canonical_uri: ARCO_ERA5_URI.to_owned(),
            requires_auth: false,
            allows_anonymous: true,
        }
    }

    #[must_use]
    pub fn weathernext3() -> Self {
        Self {
            kind: ProductKind::WeatherNext3,
            collection_id: "weathernext3".to_owned(),
            canonical_uri: WEATHERNEXT3_URI.to_owned(),
            requires_auth: true,
            allows_anonymous: false,
        }
    }
}

/// Classifies a source as a trusted weather product or generic Zarr store.
/// Applies identical product rules whether referenced via catalog collection or direct GCS URI.
#[must_use]
pub fn identify_product(
    source: &SourceSpec,
    collection_id: Option<&str>,
    resolved_uri: Option<&str>,
) -> ProductKind {
    if let Some(cid) = collection_id {
        match cid {
            "era5" => return ProductKind::Era5,
            "weathernext3" => return ProductKind::WeatherNext3,
            _ => {}
        }
    }
    if let Some(u) = resolved_uri {
        let trimmed = u.trim_end_matches('/');
        if trimmed == ARCO_ERA5_URI {
            return ProductKind::Era5;
        }
        if trimmed == WEATHERNEXT3_URI {
            return ProductKind::WeatherNext3;
        }
    }
    match source {
        SourceSpec::Collection { id } if id == "era5" => ProductKind::Era5,
        SourceSpec::Collection { id } if id == "weathernext3" => ProductKind::WeatherNext3,
        SourceSpec::GcsUri { .. } => {
            let canonical = source.canonical_string();
            if canonical == ARCO_ERA5_URI {
                ProductKind::Era5
            } else if canonical == WEATHERNEXT3_URI {
                ProductKind::WeatherNext3
            } else {
                ProductKind::Generic
            }
        }
        _ => ProductKind::Generic,
    }
}

/// Translated product query carrying compiled index selections and product-specific output metadata.
#[derive(Debug, Clone)]
pub struct ResolvedProductQuery {
    pub product: ProductKind,
    pub publication_status: PublicationStatus,
    pub selection: CompiledSelection,
    pub extra_columns: Vec<ColumnDef>,
    pub matched_locations: Option<Vec<MatchedLocation>>,
    pub matched_times: Vec<DateTime<Utc>>,
    pub level: Option<f64>,
    pub preliminary: bool,
    pub init_time: Option<DateTime<Utc>>,
    pub statistic: Option<String>,
}

/// Shared adapter interface implemented by ERA5 and WeatherNext 3 product modules.
pub trait ProductAdapter: Send + Sync {
    fn kind(&self) -> ProductKind;
    fn profile(&self) -> TrustedProductProfile;
    fn validate_request(&self, request: &ScanRequest) -> Result<(), ZarrzuelaError>;
    fn extra_columns(&self, request: &ScanRequest) -> Vec<ColumnDef>;
}

static ERA5_ADAPTER: Era5Adapter = Era5Adapter::new();
static WN3_ADAPTER: WeatherNext3Adapter = WeatherNext3Adapter::new();

/// Returns the static trusted [`ProductAdapter`] for a recognized product kind.
#[must_use]
pub fn product_adapter(kind: ProductKind) -> Option<&'static dyn ProductAdapter> {
    match kind {
        ProductKind::Era5 => Some(&ERA5_ADAPTER),
        ProductKind::WeatherNext3 => Some(&WN3_ADAPTER),
        ProductKind::Generic => None,
    }
}

/// Product-specific coordinate and publication state loaded from a store.
#[derive(Debug, Clone)]
pub enum ProductCoordinates {
    Era5(Era5Coordinates),
    WeatherNext3(Wn3GroupCoordinates),
}

impl ProductCoordinates {
    #[must_use]
    pub const fn product(&self) -> ProductKind {
        match self {
            Self::Era5(_) => ProductKind::Era5,
            Self::WeatherNext3(_) => ProductKind::WeatherNext3,
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> &[ManifestObject] {
        match self {
            Self::Era5(c) => &c.dependencies,
            Self::WeatherNext3(c) => &c.dependencies,
        }
    }
}

/// Unified result of resolving an ERA5 or WeatherNext 3 query through its trusted adapter.
#[derive(Debug, Clone)]
pub enum DispatchedProductQuery {
    Era5(Era5ResolvedQuery),
    WeatherNext3(Wn3ResolvedQuery),
}

impl DispatchedProductQuery {
    #[must_use]
    pub const fn product(&self) -> ProductKind {
        match self {
            Self::Era5(_) => ProductKind::Era5,
            Self::WeatherNext3(_) => ProductKind::WeatherNext3,
        }
    }

    #[must_use]
    pub const fn query(&self) -> &ResolvedProductQuery {
        match self {
            Self::Era5(r) => &r.query,
            Self::WeatherNext3(r) => &r.query,
        }
    }

    #[must_use]
    pub const fn schema(&self) -> &OutputSchema {
        match self {
            Self::Era5(r) => &r.schema,
            Self::WeatherNext3(r) => &r.schema,
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> &[ManifestObject] {
        match self {
            Self::Era5(r) => &r.dependencies,
            Self::WeatherNext3(r) => &r.dependencies,
        }
    }

    #[must_use]
    pub const fn selection(&self) -> &CompiledSelection {
        &self.query().selection
    }

    #[must_use]
    pub const fn publication_status(&self) -> PublicationStatus {
        self.query().publication_status
    }
}

/// Validates request arguments against the recognized product rules (including direct URIs).
pub fn validate_product_request(
    kind: ProductKind,
    request: &ScanRequest,
) -> Result<(), ZarrzuelaError> {
    if let Some(adapter) = product_adapter(kind) {
        return adapter.validate_request(request);
    }
    request.validate()?;
    if request.is_coordinate_mode()
        || request.time_range.is_some()
        || request.level.is_some()
        || request.allow_preliminary
        || request.init_time.is_some()
        || request.lead_range.is_some()
        || request.locations.is_some()
        || request.bbox.is_some()
    {
        return Err(ZarrzuelaError::invalid_selection(
            "product-specific coordinate/time selectors are invalid for a generic Zarr store",
        ));
    }
    Ok(())
}

/// Dispatches coordinate and publication-limit loading for a recognized product store.
pub fn load_product_coordinates(
    kind: ProductKind,
    desc: &ArrayDescriptor,
    store: Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    pinned_versions: &BTreeMap<String, VersionPin>,
) -> Result<ProductCoordinates, ZarrzuelaError> {
    load_product_coordinates_for_request(
        kind,
        desc,
        store,
        scope,
        cancel,
        memory,
        pinned_versions,
        None,
    )
}

/// Like [`load_product_coordinates`], passing the optional [`ScanRequest`] so products can
/// load only the coordinate chunks required by the query.
#[allow(clippy::too_many_arguments)]
pub fn load_product_coordinates_for_request(
    kind: ProductKind,
    desc: &ArrayDescriptor,
    store: Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    pinned_versions: &BTreeMap<String, VersionPin>,
    request: Option<&ScanRequest>,
) -> Result<ProductCoordinates, ZarrzuelaError> {
    match kind {
        ProductKind::Era5 => {
            let field_kind = Era5Adapter::classify_field(desc)?;
            let need_level = field_kind == Era5FieldKind::PressureLevel;
            let coords = Era5Adapter::load_coordinates_for_request(
                store,
                scope,
                cancel,
                memory,
                need_level,
                pinned_versions,
                request,
            )?;
            Ok(ProductCoordinates::Era5(coords))
        }
        ProductKind::WeatherNext3 => {
            let wn3_path = Wn3ArrayPath::parse(&desc.array_path)?;
            let coords = WeatherNext3Adapter::load_group_coordinates(
                store,
                scope,
                cancel,
                memory,
                &wn3_path.group,
                pinned_versions,
            )?;
            Ok(ProductCoordinates::WeatherNext3(coords))
        }
        ProductKind::Generic => Err(ZarrzuelaError::invalid_selection(
            "cannot load product coordinates for a generic Zarr store",
        )),
    }
}

/// Dispatches ERA5 or WeatherNext 3 query binding while enforcing publication coverage,
/// exact levels, readiness flags, lead bounds, and direct-URI parity.
pub fn resolve_product_query(
    kind: ProductKind,
    desc: &ArrayDescriptor,
    coords: &ProductCoordinates,
    request: &ScanRequest,
) -> Result<DispatchedProductQuery, ZarrzuelaError> {
    validate_product_request(kind, request)?;
    match (kind, coords) {
        (ProductKind::Era5, ProductCoordinates::Era5(era5_coords)) => {
            let resolved = Era5Adapter::resolve_query(desc, era5_coords, request)?;
            Ok(DispatchedProductQuery::Era5(resolved))
        }
        (ProductKind::WeatherNext3, ProductCoordinates::WeatherNext3(wn3_coords)) => {
            let resolved = WeatherNext3Adapter::resolve_query(desc, wn3_coords, request)?;
            Ok(DispatchedProductQuery::WeatherNext3(resolved))
        }
        _ => Err(ZarrzuelaError::invalid_selection(
            "product kind does not match loaded coordinate state",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        parse_utc_z, ArrayPath, BBox, ErrorCode, LeadRange, LonLat, MemoryBudget, PointSelection,
        SliceRange, TimeRange,
    };
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};
    use crate::store::LocalStore;
    use std::path::PathBuf;

    fn wn3_fixture_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/fixtures/wn3")
    }

    fn local_scope(store: &LocalStore) -> AccessScope {
        AccessScope::new(
            StoreBackend::Local,
            store.canonical_root().to_owned(),
            PrincipalScope::Public,
            BillingContext::None,
            0,
            0,
        )
        .unwrap()
    }

    #[test]
    fn identifies_trusted_products_for_catalog_and_direct_uris() {
        let era5_direct = SourceSpec::parse(ARCO_ERA5_URI).unwrap();
        assert_eq!(identify_product(&era5_direct, None, None), ProductKind::Era5);
        assert!(product_adapter(ProductKind::Era5).is_some());

        let wn3_direct = SourceSpec::parse(WEATHERNEXT3_URI).unwrap();
        assert_eq!(
            identify_product(&wn3_direct, None, None),
            ProductKind::WeatherNext3
        );
        assert!(product_adapter(ProductKind::WeatherNext3).is_some());

        let col_era5 = SourceSpec::parse("collection:era5").unwrap();
        assert_eq!(identify_product(&col_era5, None, None), ProductKind::Era5);

        let local = SourceSpec::parse("/tmp/grid.zarr").unwrap();
        assert_eq!(identify_product(&local, None, None), ProductKind::Generic);
        assert!(product_adapter(ProductKind::Generic).is_none());
        assert_eq!(
            identify_product(&local, Some("weathernext3"), None),
            ProductKind::WeatherNext3
        );

        let other_gcs = SourceSpec::parse("gs://other-bucket/store.zarr").unwrap();
        assert_eq!(identify_product(&other_gcs, None, None), ProductKind::Generic);
    }

    #[test]
    fn dispatches_era5_rules_for_direct_and_catalog_requests() {
        let surf_desc = ArrayDescriptor::from_v2(
            ArrayPath::parse("2m_temperature").unwrap(),
            r#"{"zarr_format":2,"shape":[72,91,360],"chunks":[1,91,360],"dtype":"<f4","order":"C","fill_value":null,"filters":null,"compressor":{"id":"blosc","cname":"lz4","clevel":5,"shuffle":1,"blocksize":0}}"#,
            Some(r#"{"_ARRAY_DIMENSIONS":["time","latitude","longitude"],"units":"K"}"#),
        )
        .unwrap();
        let pres_desc = ArrayDescriptor::from_v2(
            ArrayPath::parse("temperature").unwrap(),
            r#"{"zarr_format":2,"shape":[72,3,91,360],"chunks":[1,3,91,360],"dtype":"<f4","order":"C","fill_value":null,"filters":null,"compressor":{"id":"blosc","cname":"lz4","clevel":5,"shuffle":1,"blocksize":0}}"#,
            Some(r#"{"_ARRAY_DIMENSIONS":["time","level","latitude","longitude"],"units":"K"}"#),
        )
        .unwrap();

        let limits = Era5PublicationLimits::from_root_attrs_json(
            r#"{"valid_time_stop":"2025-01-01T23:00:00Z","valid_time_stop_era5t":"2025-01-02T23:00:00Z"}"#,
        )
        .unwrap();
        let time = Era5TimeAxis::from_cf_offsets(
            &(0..72).collect::<Vec<_>>(),
            "hours since 2025-01-01 00:00:00",
            Some("proleptic_gregorian"),
        )
        .unwrap();
        let lat_vals: Vec<f64> = (0..91).map(|i| 45.0 - i as f64).collect();
        let lon_vals: Vec<f64> = (0..360).map(|i| i as f64).collect();
        let coords = ProductCoordinates::Era5(Era5Coordinates {
            limits,
            time,
            latitude: CoordinateAxis::new(lat_vals).unwrap(),
            longitude: LongitudeAxis::new(lon_vals).unwrap(),
            level: Some(CoordinateAxis::new(vec![1000.0, 850.0, 500.0]).unwrap()),
            dependencies: Vec::new(),
        });

        let kind = identify_product(&SourceSpec::parse(ARCO_ERA5_URI).unwrap(), None, None);
        assert_eq!(kind, ProductKind::Era5);

        // Final UTC day surface request succeeds with preliminary=false.
        let mut req = ScanRequest::new(
            SourceSpec::parse(ARCO_ERA5_URI).unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        req.time_range = Some(
            TimeRange::new(
                parse_utc_z("2025-01-01T00:00:00Z").unwrap(),
                parse_utc_z("2025-01-02T00:00:00Z").unwrap(),
            )
            .unwrap(),
        );
        req.locations = Some(vec![
            LonLat::new(108.9, 34.3).unwrap(),
            LonLat::new(116.4, 39.9).unwrap(),
        ]);
        let dispatched = resolve_product_query(kind, &surf_desc, &coords, &req).unwrap();
        assert_eq!(dispatched.product(), ProductKind::Era5);
        assert_eq!(dispatched.publication_status(), PublicationStatus::Published);
        assert_eq!(dispatched.selection().total_rows(), 48);

        // Provisional ERA5T rejected by default, allowed with allow_preliminary = true.
        req.time_range = Some(
            TimeRange::new(
                parse_utc_z("2025-01-02T00:00:00Z").unwrap(),
                parse_utc_z("2025-01-03T00:00:00Z").unwrap(),
            )
            .unwrap(),
        );
        assert_eq!(
            resolve_product_query(kind, &surf_desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );
        req.allow_preliminary = true;
        let prelim = resolve_product_query(kind, &surf_desc, &coords, &req).unwrap();
        assert_eq!(prelim.publication_status(), PublicationStatus::Provisional);

        // Pressure-level requires explicit existing level; surface rejects level.
        let mut pres_req = req.clone();
        pres_req.array_path = ArrayPath::parse("temperature").unwrap();
        pres_req.allow_preliminary = false;
        pres_req.time_range = Some(
            TimeRange::new(
                parse_utc_z("2025-01-01T00:00:00Z").unwrap(),
                parse_utc_z("2025-01-02T00:00:00Z").unwrap(),
            )
            .unwrap(),
        );
        assert_eq!(
            resolve_product_query(kind, &pres_desc, &coords, &pres_req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
        pres_req.level = Some(850.0);
        let pres_ok = resolve_product_query(kind, &pres_desc, &coords, &pres_req).unwrap();
        assert_eq!(pres_ok.query().level, Some(850.0));

        // Cross-product WN3 argument rejected by ERA5 dispatch.
        let mut bad = req.clone();
        bad.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        assert_eq!(
            validate_product_request(ProductKind::Era5, &bad)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
    }

    #[test]
    fn dispatches_wn3_publication_lead_boundaries_and_rejects_truncation() {
        let root = wn3_fixture_root();
        let store = Arc::new(LocalStore::open(&root).unwrap());
        let scope = local_scope(&store);
        let cancel = CancelToken::new();
        let memory = MemoryPool::new(MemoryBudget::DEFAULT);
        let pinned = BTreeMap::new();

        // Published group res_0p1 succeeds for leads [48, 50).
        let pub_path = ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap();
        let pub_raw = std::fs::read_to_string(root.join("res_0p1/temperature_2m_mean/zarr.json")).unwrap();
        let pub_desc = ArrayDescriptor::from_v3(pub_path.clone(), &pub_raw).unwrap();
        let pub_coords = load_product_coordinates(
            ProductKind::WeatherNext3,
            &pub_desc,
            store.clone(),
            &scope,
            &cancel,
            &memory,
            &pinned,
        )
        .unwrap();

        let mut req = ScanRequest::new(SourceSpec::parse(WEATHERNEXT3_URI).unwrap(), pub_path.clone());
        req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        req.lead_range = Some(LeadRange::new(48, 50).unwrap());
        req.bbox = Some(BBox::new(105.0, 31.0, 112.0, 40.0).unwrap());
        let ok = resolve_product_query(ProductKind::WeatherNext3, &pub_desc, &pub_coords, &req).unwrap();
        assert_eq!(ok.product(), ProductKind::WeatherNext3);
        assert_eq!(ok.publication_status(), PublicationStatus::Published);
        assert_eq!(ok.query().statistic.as_deref(), Some("mean"));

        // Interim group rejects lead 49 in BOTH coordinate mode and index mode!
        let int_path = ArrayPath::parse("res_0p1_interim/temperature_2m_mean").unwrap();
        let int_raw =
            std::fs::read_to_string(root.join("res_0p1_interim/temperature_2m_mean/zarr.json")).unwrap();
        let int_desc = ArrayDescriptor::from_v3(int_path.clone(), &int_raw).unwrap();
        let int_coords = load_product_coordinates(
            ProductKind::WeatherNext3,
            &int_desc,
            store.clone(),
            &scope,
            &cancel,
            &memory,
            &pinned,
        )
        .unwrap();

        let interim_init = match &int_coords {
            ProductCoordinates::WeatherNext3(c) => c.init_times[0],
            _ => unreachable!(),
        };
        let mut int_req = req.clone();
        int_req.array_path = int_path.clone();
        int_req.init_time = Some(interim_init);
        let lead49_err =
            resolve_product_query(ProductKind::WeatherNext3, &int_desc, &int_coords, &int_req)
                .unwrap_err();
        assert_eq!(lead49_err.code(), ErrorCode::Unavailable);
        assert!(
            lead49_err.message().contains("max_lead_hours"),
            "expected max_lead_hours rejection, got: {}",
            lead49_err.message()
        );
        // Lead 48 alone succeeds.
        int_req.lead_range = Some(LeadRange::new(48, 49).unwrap());
        let ok_48 =
            resolve_product_query(ProductKind::WeatherNext3, &int_desc, &int_coords, &int_req)
                .expect("lead 48 should succeed on interim 48h group");
        assert_eq!(ok_48.publication_status(), PublicationStatus::Published);

        // Index mode reaching lead index 48 (lead hour 49) also fails!
        let mut idx_req = ScanRequest::new(SourceSpec::parse(WEATHERNEXT3_URI).unwrap(), int_path);
        idx_req.slices.insert("init_time".into(), SliceRange::new(0, 1).unwrap());
        idx_req
            .slices
            .insert("prediction_timedelta".into(), SliceRange::new(47, 49).unwrap());
        idx_req.point_selection = Some(
            PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![0, 0]]).unwrap(),
        );
        let idx_err =
            resolve_product_query(ProductKind::WeatherNext3, &int_desc, &int_coords, &idx_req)
                .unwrap_err();
        assert_eq!(idx_err.code(), ErrorCode::Unavailable);
        assert!(
            idx_err.message().contains("max_lead_hours"),
            "expected max_lead_hours rejection in index mode, got: {}",
            idx_err.message()
        );

        // Unpublished sibling group (res_0p05) rejects even lead 1!
        let unpub_path = ArrayPath::parse("res_0p05/temperature_2m_mean").unwrap();
        let unpub_raw =
            std::fs::read_to_string(root.join("res_0p05/temperature_2m_mean/zarr.json"))
                .unwrap();
        let unpub_desc = ArrayDescriptor::from_v3(unpub_path.clone(), &unpub_raw).unwrap();
        let unpub_coords = load_product_coordinates(
            ProductKind::WeatherNext3,
            &unpub_desc,
            store,
            &scope,
            &cancel,
            &memory,
            &pinned,
        )
        .unwrap();
        let mut unpub_req = req;
        unpub_req.array_path = unpub_path;
        unpub_req.lead_range = Some(LeadRange::new(1, 2).unwrap());
        assert_eq!(
            resolve_product_query(
                ProductKind::WeatherNext3,
                &unpub_desc,
                &unpub_coords,
                &unpub_req
            )
            .unwrap_err()
            .code(),
            ErrorCode::Unavailable
        );

        // Mismatched (kind, coords) rejected cleanly.
        assert_eq!(
            resolve_product_query(ProductKind::Era5, &pub_desc, &pub_coords, &unpub_req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
    }
}
