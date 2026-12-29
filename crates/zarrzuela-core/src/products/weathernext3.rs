//! WeatherNext 3 canonical statistics product adapter: group/run publication gating,
//! lead-horizon validation, statistic retention, and coordinate/index-mode query binding.

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::codecs::{extract_value, TypedScalar, ZarrsDecoder};
use crate::layout::ArrayDescriptor;
use crate::model::{
    parse_utc_z, ArrayPath, ColumnDef, ColumnType, ManifestObject, ObjectRole, OutputSchema,
    PointSelection, ScanRequest, SliceRange, ZarrzuelaError,
};
use crate::products::grid::{
    resolve_bbox, resolve_locations, CoordinateAxis, LongitudeAxis,
};
use crate::products::{
    ProductAdapter, ProductKind, PublicationStatus, ResolvedProductQuery, TrustedProductProfile,
};
use crate::runtime::MemoryPool;
use crate::selection::CompiledSelection;
use crate::store::identity::AccessScope;
use crate::store::{CancelToken, ObjectStore, ReadOutcome, ReadRequest, VersionPin};

/// Parsed `<resolution_group>/<array_name>` path inside a WeatherNext 3 store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wn3ArrayPath {
    pub group: String,
    pub array_name: String,
}

impl Wn3ArrayPath {
    /// Splits a validated relative array path into its resolution group prefix and array name.
    pub fn parse(array_path: &ArrayPath) -> Result<Self, ZarrzuelaError> {
        let raw = array_path.as_str();
        let (group, array_name) = raw.split_once('/').ok_or_else(|| {
            ZarrzuelaError::invalid_selection(format!(
                "WeatherNext 3 array_path '{raw}' must include a resolution group prefix (e.g. 'res_0p1/temperature_2m_mean')"
            ))
        })?;
        if group.is_empty() || array_name.is_empty() || array_name.contains('/') {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "invalid WeatherNext 3 array_path '{raw}'; expected '<group>/<array>'"
            )));
        }
        Ok(Self {
            group: group.to_owned(),
            array_name: array_name.to_owned(),
        })
    }
}

/// Publication readiness metadata for one WeatherNext 3 resolution group.
/// Requires BOTH `is_processed` and `max_lead_hours` evidence (group-level and/or per-run).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wn3Publication {
    pub group_is_processed: Option<bool>,
    pub group_max_lead_hours: Option<i64>,
    pub run_is_processed: Option<Vec<bool>>,
    pub run_max_lead_hours: Option<Vec<Option<i64>>>,
}

impl Wn3Publication {
    /// Validates that required readiness flags are present and returns the effective
    /// `(is_processed, max_lead_hours)` for a given `init_idx`.
    /// Missing publication metadata ALWAYS fails with `ErrorCode::Unavailable`.
    pub fn run_status(&self, group: &str, init_idx: usize) -> Result<(bool, i64), ZarrzuelaError> {
        if self.group_is_processed.is_none() && self.run_is_processed.is_none() {
            return Err(ZarrzuelaError::unavailable(format!(
                "WeatherNext 3 group '{group}' is missing required is_processed publication flag"
            )));
        }
        if self.group_max_lead_hours.is_none() && self.run_max_lead_hours.is_none() {
            return Err(ZarrzuelaError::unavailable(format!(
                "WeatherNext 3 group '{group}' is missing required max_lead_hours publication metadata"
            )));
        }

        let group_ok = self.group_is_processed.unwrap_or(true);
        let run_ok = match &self.run_is_processed {
            Some(arr) => *arr.get(init_idx).ok_or_else(|| {
                ZarrzuelaError::corrupt_data(format!(
                    "WeatherNext 3 is_processed array missing entry for init index {init_idx}"
                ))
            })?,
            None => true,
        };
        let is_processed = group_ok && run_ok;

        let max_lead = if let Some(hours) = &self.run_max_lead_hours {
            let run = hours.get(init_idx).ok_or_else(|| {
                ZarrzuelaError::corrupt_data("WeatherNext 3 max_lead_hours array is too short")
            })?.ok_or_else(|| ZarrzuelaError::unavailable("WeatherNext 3 run has no published horizon"))?;
            self.group_max_lead_hours.map_or(run, |group| group.min(run))
        } else {
            self.group_max_lead_hours.expect("checked above")
        };
        Ok((is_processed, max_lead))
    }

    /// Enforces that run `init_idx` is processed and returns its effective `max_lead_hours`.
    pub fn require_published(
        &self,
        group: &str,
        init_idx: usize,
        init_time: DateTime<Utc>,
    ) -> Result<i64, ZarrzuelaError> {
        let (is_processed, max_lead) = self.run_status(group, init_idx)?;
        if !is_processed {
            return Err(ZarrzuelaError::unavailable(format!(
                "WeatherNext 3 group '{group}' run {} is not processed/published",
                init_time.to_rfc3339()
            )));
        }
        if max_lead < 0 {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "WeatherNext 3 group '{group}' has negative max_lead_hours ({max_lead})"
            )));
        }
        Ok(max_lead)
    }
}

/// Loaded WeatherNext 3 group coordinates and publication metadata.
#[derive(Debug, Clone)]
pub struct Wn3GroupCoordinates {
    pub group: String,
    pub publication: Wn3Publication,
    pub init_times: Vec<DateTime<Utc>>,
    pub lead_axis_name: String,
    pub lead_hours: Vec<i64>,
    pub lat_axis_name: String,
    pub latitude: CoordinateAxis,
    pub lon_axis_name: String,
    pub longitude: LongitudeAxis,
    pub dependencies: Vec<ManifestObject>,
}

impl Wn3GroupCoordinates {
    /// Exact lookup of an initialization timestamp (never picks a nearest run).
    pub fn exact_init_index(&self, target: DateTime<Utc>) -> Result<usize, ZarrzuelaError> {
        self.init_times
            .iter()
            .position(|&t| t == target)
            .ok_or_else(|| {
                ZarrzuelaError::unavailable(format!(
                    "WeatherNext 3 group '{}' does not contain initialization run {}",
                    self.group,
                    target.to_rfc3339()
                ))
            })
    }

    /// Resolves a half-open lead-hour interval `[start, stop)` against actual coordinate labels,
    /// enforcing `max_lead_hours` without silent truncation.
    pub fn resolve_lead_range(
        &self,
        start_hour: i64,
        stop_hour: i64,
        max_lead_hours: i64,
    ) -> Result<(SliceRange, Vec<i64>), ZarrzuelaError> {
        if start_hour < 0 || stop_hour < start_hour {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "invalid WeatherNext 3 lead_range [{start_hour}, {stop_hour})"
            )));
        }
        if start_hour == stop_hour {
            return Ok((SliceRange { start: 0, stop: 0 }, Vec::new()));
        }
        let max_requested = stop_hour - 1;
        if max_requested > max_lead_hours {
            return Err(ZarrzuelaError::unavailable(format!(
                "requested lead hour {max_requested} exceeds published max_lead_hours ({max_lead_hours}) for group '{}'",
                self.group
            )));
        }

        // Verify contiguous exact coverage of every integer lead hour in [start, stop).
        let first_idx = self
            .lead_hours
            .iter()
            .position(|&h| h == start_hour)
            .ok_or_else(|| {
                ZarrzuelaError::unavailable(format!(
                    "requested lead hour {start_hour} is unavailable in group '{}'",
                    self.group
                ))
            })?;
        let count = usize::try_from(stop_hour - start_hour).map_err(|_| {
            ZarrzuelaError::invalid_selection("lead_range span overflows usize")
        })?;
        let end_idx = first_idx.checked_add(count).ok_or_else(|| {
            ZarrzuelaError::invalid_selection("lead_range index overflow")
        })?;
        if end_idx > self.lead_hours.len() {
            return Err(ZarrzuelaError::unavailable(format!(
                "requested lead_range [{start_hour}, {stop_hour}) exceeds available leads in group '{}'",
                self.group
            )));
        }
        for (offset, expected) in (start_hour..stop_hour).enumerate() {
            let actual = self.lead_hours[first_idx + offset];
            if actual != expected {
                return Err(ZarrzuelaError::unavailable(format!(
                    "requested lead hour {expected} missing at expected index {} in group '{}' (found {actual})",
                    first_idx + offset,
                    self.group
                )));
            }
        }
        let slice = SliceRange::new(first_idx as i64, end_idx as i64)?;
        Ok((slice, self.lead_hours[first_idx..end_idx].to_vec()))
    }
}

/// Resolved WeatherNext 3 query carrying publication validation, output schema, and dependencies.
#[derive(Debug, Clone)]
pub struct Wn3ResolvedQuery {
    pub group: String,
    pub array_name: String,
    pub statistic: String,
    pub init_time: DateTime<Utc>,
    pub matched_lead_hours: Vec<i64>,
    /// Exact UTC valid times (`init_time + lead_hours`) aligned with `matched_lead_hours`.
    pub valid_times: Vec<DateTime<Utc>>,
    pub max_lead_hours: i64,
    pub query: ResolvedProductQuery,
    pub schema: OutputSchema,
    pub dependencies: Vec<ManifestObject>,
}

/// Stateless WeatherNext 3 product adapter implementing `ProductAdapter` and publication checks.
#[derive(Debug, Clone, Default)]
pub struct WeatherNext3Adapter;

impl WeatherNext3Adapter {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Derives the statistic name from array `attributes.statistic` or the suffix after the last `_`.
    #[must_use]
    pub fn derive_statistic(desc: &ArrayDescriptor, array_name: &str) -> String {
        if let Ok(val) = serde_json::from_str::<Value>(&desc.raw_metadata_json)
            && let Some(stat) = val
                .get("attributes")
                .and_then(|a| a.get("statistic"))
                .and_then(Value::as_str)
            && !stat.is_empty()
        {
            return stat.to_owned();
        }
        if let Some((_, suffix)) = array_name.rsplit_once('_')
            && !suffix.is_empty()
        {
            return suffix.to_owned();
        }
        array_name.to_owned()
    }

    /// Loads group metadata, publication flags/arrays, and coordinate arrays from a Zarr v3 store.
    pub fn load_group_coordinates(
        store: Arc<dyn ObjectStore>,
        scope: &AccessScope,
        cancel: &CancelToken,
        memory: &MemoryPool,
        group: &str,
        pinned_versions: &BTreeMap<String, VersionPin>,
    ) -> Result<Wn3GroupCoordinates, ZarrzuelaError> {
        let mut dependencies = Vec::new();

        // 1. Group zarr.json (is_processed / max_lead_hours attributes).
        let group_meta_key = format!("{group}/zarr.json");
        let group_json_str = read_required_utf8(
            &store,
            scope,
            cancel,
            &group_meta_key,
            ObjectRole::Publication,
            pinned_versions,
            &mut dependencies,
        )?;
        let group_val: Value = serde_json::from_str(&group_json_str).map_err(|e| {
            ZarrzuelaError::corrupt_data(format!("invalid WN3 group zarr.json: {e}"))
        })?;
        let attrs = group_val.get("attributes").and_then(Value::as_object);
        let group_is_processed = attrs
            .and_then(|a| a.get("is_processed"))
            .and_then(Value::as_bool);
        let group_max_lead_hours = attrs
            .and_then(|a| a.get("max_lead_hours"))
            .and_then(Value::as_i64);

        // 2. Per-run publication arrays (optional if group attrs exist; missing both fails closed!).
        let run_is_processed = read_optional_v3_bool_array(
            &store,
            scope,
            cancel,
            memory,
            &format!("{group}/is_processed"),
            pinned_versions,
            &mut dependencies,
        )?;
        let run_max_lead_hours = read_optional_horizons(
            &store,
            scope,
            cancel,
            memory,
            &format!("{group}/max_lead_hours"),
            pinned_versions,
            &mut dependencies,
        )?;

        let publication = Wn3Publication {
            group_is_processed,
            group_max_lead_hours,
            run_is_processed,
            run_max_lead_hours,
        };

        // 3. init_time coordinate array.
        let (init_desc, init_scalars) = read_v3_coord_array(
            &store,
            scope,
            cancel,
            memory,
            &format!("{group}/init_time"),
            pinned_versions,
            &mut dependencies,
        )?;
        let init_times = decode_init_times(&init_desc, &init_scalars)?;

        // 4. prediction_timedelta (fallback: lead_time).
        let (lead_axis_name, lead_desc, lead_scalars) = if let Some(res) =
            read_optional_v3_coord_array(
                &store,
                scope,
                cancel,
                memory,
                &format!("{group}/prediction_timedelta"),
                pinned_versions,
                &mut dependencies,
            )? {
            ("prediction_timedelta".to_owned(), res.0, res.1)
        } else {
            let (d, s) = read_v3_coord_array(
                &store,
                scope,
                cancel,
                memory,
                &format!("{group}/lead_time"),
                pinned_versions,
                &mut dependencies,
            )?;
            ("lead_time".to_owned(), d, s)
        };
        let lead_hours = decode_lead_hours(&lead_desc, &lead_scalars)?;

        // 5. lat (fallback: latitude) and lon (fallback: longitude).
        let (lat_axis_name, lat_scalars) = if let Some(res) = read_optional_v3_coord_array(
            &store,
            scope,
            cancel,
            memory,
            &format!("{group}/lat"),
            pinned_versions,
            &mut dependencies,
        )? {
            ("lat".to_owned(), res.1)
        } else {
            let (_, s) = read_v3_coord_array(
                &store,
                scope,
                cancel,
                memory,
                &format!("{group}/latitude"),
                pinned_versions,
                &mut dependencies,
            )?;
            ("latitude".to_owned(), s)
        };
        let latitude = CoordinateAxis::new(scalars_to_f64(&lat_scalars, &lat_axis_name)?)?;

        let (lon_axis_name, lon_scalars) = if let Some(res) = read_optional_v3_coord_array(
            &store,
            scope,
            cancel,
            memory,
            &format!("{group}/lon"),
            pinned_versions,
            &mut dependencies,
        )? {
            ("lon".to_owned(), res.1)
        } else {
            let (_, s) = read_v3_coord_array(
                &store,
                scope,
                cancel,
                memory,
                &format!("{group}/longitude"),
                pinned_versions,
                &mut dependencies,
            )?;
            ("longitude".to_owned(), s)
        };
        let longitude = LongitudeAxis::new(scalars_to_f64(&lon_scalars, &lon_axis_name)?)?;

        Ok(Wn3GroupCoordinates {
            group: group.to_owned(),
            publication,
            init_times,
            lead_axis_name,
            lead_hours,
            lat_axis_name,
            latitude,
            lon_axis_name,
            longitude,
            dependencies,
        })
    }

    /// Resolves a WeatherNext 3 request (coordinate or index mode) while enforcing
    /// group/run publication and exact lead-horizon bounds without silent substitution or truncation.
    pub fn resolve_query(
        desc: &ArrayDescriptor,
        coords: &Wn3GroupCoordinates,
        req: &ScanRequest,
    ) -> Result<Wn3ResolvedQuery, ZarrzuelaError> {
        req.validate()?;
        if req.time_range.is_some() || req.level.is_some() || req.allow_preliminary {
            return Err(ZarrzuelaError::invalid_selection(
                "time_range, level, and allow_preliminary are invalid for WeatherNext 3",
            ));
        }

        let parsed_path = Wn3ArrayPath::parse(&req.array_path)?;
        if parsed_path.group != coords.group {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "array group '{}' does not match loaded group '{}'",
                parsed_path.group, coords.group
            )));
        }
        let statistic = Self::derive_statistic(desc, &parsed_path.array_name);

        if req.is_coordinate_mode() {
            Self::resolve_coordinate_mode(desc, coords, req, &parsed_path, statistic)
        } else {
            Self::resolve_index_mode(desc, coords, req, &parsed_path, statistic)
        }
    }

    fn resolve_coordinate_mode(
        desc: &ArrayDescriptor,
        coords: &Wn3GroupCoordinates,
        req: &ScanRequest,
        parsed_path: &Wn3ArrayPath,
        statistic: String,
    ) -> Result<Wn3ResolvedQuery, ZarrzuelaError> {
        let init_time = req.init_time.ok_or_else(|| {
            ZarrzuelaError::invalid_selection("WeatherNext 3 coordinate mode requires init_time")
        })?;
        let lead_range = req.lead_range.ok_or_else(|| {
            ZarrzuelaError::invalid_selection("WeatherNext 3 coordinate mode requires lead_range")
        })?;

        let init_idx = coords.exact_init_index(init_time)?;
        let max_lead_hours = coords
            .publication
            .require_published(&coords.group, init_idx, init_time)?;
        let (lead_slice, matched_lead_hours) =
            coords.resolve_lead_range(lead_range.start, lead_range.stop, max_lead_hours)?;

        let valid_times = compute_valid_times(init_time, &matched_lead_hours)?;

        let mut multi_slices: BTreeMap<String, Vec<SliceRange>> = BTreeMap::new();
        multi_slices.insert(
            "init_time".to_owned(),
            vec![SliceRange::new(init_idx as i64, init_idx as i64 + 1)?],
        );
        multi_slices.insert(coords.lead_axis_name.clone(), vec![lead_slice]);

        let (matched_locations, point_selection) = if let Some(locs) = &req.locations {
            let matched = resolve_locations(&coords.longitude, &coords.latitude, locs)?;
            let pts: Vec<Vec<i64>> = matched
                .iter()
                .map(|m| vec![m.lat_idx as i64, m.lon_idx as i64])
                .collect();
            let ps = PointSelection::new(
                vec![coords.lat_axis_name.clone(), coords.lon_axis_name.clone()],
                pts,
            )?;
            (Some(matched), Some(ps))
        } else if let Some(bbox) = req.bbox {
            let rb = resolve_bbox(&coords.longitude, &coords.latitude, bbox)?;
            multi_slices.insert(coords.lat_axis_name.clone(), vec![rb.lat_slice]);
            if rb.lon_slices.is_empty() {
                multi_slices.insert(
                    coords.lon_axis_name.clone(),
                    vec![SliceRange { start: 0, stop: 0 }],
                );
            } else {
                multi_slices.insert(coords.lon_axis_name.clone(), rb.lon_slices);
            }
            (None, None)
        } else {
            return Err(ZarrzuelaError::invalid_selection(
                "WeatherNext 3 coordinate mode requires exactly one of locations or bbox",
            ));
        };

        let selection = CompiledSelection::compile_multi_slices(
            desc,
            &multi_slices,
            point_selection.as_ref(),
            false,
        )?;
        let extra_columns = wn3_extra_columns();
        let schema = build_output_schema(desc, req.locations.is_some(), &extra_columns)?;

        Ok(Wn3ResolvedQuery {
            group: coords.group.clone(),
            array_name: parsed_path.array_name.clone(),
            statistic: statistic.clone(),
            init_time,
            matched_lead_hours,
            valid_times: valid_times.clone(),
            max_lead_hours,
            query: ResolvedProductQuery {
                product: ProductKind::WeatherNext3,
                publication_status: PublicationStatus::Published,
                selection,
                extra_columns,
                matched_locations,
                matched_times: valid_times,
                level: None,
                preliminary: false,
                init_time: Some(init_time),
                statistic: Some(statistic),
            },
            schema,
            dependencies: coords.dependencies.clone(),
        })
    }

    fn resolve_index_mode(
        desc: &ArrayDescriptor,
        coords: &Wn3GroupCoordinates,
        req: &ScanRequest,
        parsed_path: &Wn3ArrayPath,
        statistic: String,
    ) -> Result<Wn3ResolvedQuery, ZarrzuelaError> {
        // Explicit selections required on recognized WN3 stores.
        let selection = CompiledSelection::from_request(desc, req, false)?;

        let init_indices = collect_axis_indices(req, "init_time")?;
        let lead_indices = collect_axis_indices(req, &coords.lead_axis_name)?;

        let mut max_lead_seen = i64::MAX;
        let mut first_init_time = coords.init_times[0];
        let mut matched_lead_hours = Vec::new();
        let mut valid_times = Vec::new();

        for (pos, &init_idx_u64) in init_indices.iter().enumerate() {
            let init_idx = usize::try_from(init_idx_u64).map_err(|_| {
                ZarrzuelaError::invalid_selection("init_time index overflow")
            })?;
            let init_time = *coords.init_times.get(init_idx).ok_or_else(|| {
                ZarrzuelaError::invalid_selection(format!(
                    "init_time index {init_idx} out of bounds"
                ))
            })?;
            if pos == 0 {
                first_init_time = init_time;
            }
            let max_lead = coords
                .publication
                .require_published(&coords.group, init_idx, init_time)?;
            max_lead_seen = max_lead_seen.min(max_lead);

            for &lead_idx_u64 in &lead_indices {
                let lead_idx = usize::try_from(lead_idx_u64).map_err(|_| {
                    ZarrzuelaError::invalid_selection("lead index overflow")
                })?;
                let lead_h = *coords.lead_hours.get(lead_idx).ok_or_else(|| {
                    ZarrzuelaError::invalid_selection(format!(
                        "lead index {lead_idx} out of bounds"
                    ))
                })?;
                if lead_h > max_lead {
                    return Err(ZarrzuelaError::unavailable(format!(
                        "requested lead hour {lead_h} (index {lead_idx}) exceeds published max_lead_hours ({max_lead}) for group '{}' run {}",
                        coords.group,
                        init_time.to_rfc3339()
                    )));
                }
                if pos == 0 {
                    matched_lead_hours.push(lead_h);
                    valid_times.push(init_time + Duration::hours(lead_h));
                }
            }
        }

        let schema = build_output_schema(desc, req.point_selection.is_some(), &[])?;
        Ok(Wn3ResolvedQuery {
            group: coords.group.clone(),
            array_name: parsed_path.array_name.clone(),
            statistic: statistic.clone(),
            init_time: first_init_time,
            matched_lead_hours,
            valid_times: valid_times.clone(),
            max_lead_hours: if max_lead_seen == i64::MAX {
                0
            } else {
                max_lead_seen
            },
            query: ResolvedProductQuery {
                product: ProductKind::WeatherNext3,
                publication_status: PublicationStatus::Published,
                selection,
                extra_columns: Vec::new(),
                matched_locations: None,
                matched_times: valid_times,
                level: None,
                preliminary: false,
                init_time: Some(first_init_time),
                statistic: Some(statistic),
            },
            schema,
            dependencies: coords.dependencies.clone(),
        })
    }
}

impl ProductAdapter for WeatherNext3Adapter {
    fn kind(&self) -> ProductKind {
        ProductKind::WeatherNext3
    }

    fn profile(&self) -> TrustedProductProfile {
        TrustedProductProfile::weathernext3()
    }

    fn validate_request(&self, request: &ScanRequest) -> Result<(), ZarrzuelaError> {
        request.validate()?;
        if request.time_range.is_some() || request.level.is_some() || request.allow_preliminary {
            return Err(ZarrzuelaError::invalid_selection(
                "time_range, level, and allow_preliminary are invalid for WeatherNext 3",
            ));
        }
        let _ = Wn3ArrayPath::parse(&request.array_path)?;
        Ok(())
    }

    fn extra_columns(&self, request: &ScanRequest) -> Vec<ColumnDef> {
        if request.is_coordinate_mode() {
            wn3_extra_columns()
        } else {
            Vec::new()
        }
    }
}

fn wn3_extra_columns() -> Vec<ColumnDef> {
    vec![
        ColumnDef::new("longitude", ColumnType::Double, false),
        ColumnDef::new("latitude", ColumnType::Double, false),
        ColumnDef::new("valid_time", ColumnType::TimestampTz, false),
        ColumnDef::new("init_time", ColumnType::TimestampTz, false),
        ColumnDef::new("lead_hours", ColumnType::BigInt, false),
        ColumnDef::new("statistic", ColumnType::Varchar, false),
    ]
}

fn build_output_schema(
    desc: &ArrayDescriptor,
    has_points: bool,
    extra_columns: &[ColumnDef],
) -> Result<OutputSchema, ZarrzuelaError> {
    let mut cols = Vec::with_capacity(desc.rank() + 4 + extra_columns.len());
    for axis in &desc.axes {
        cols.push(ColumnDef::new(
            format!("{}_idx", axis.name),
            ColumnType::BigInt,
            false,
        ));
    }
    if has_points {
        cols.push(ColumnDef::new("point_id", ColumnType::BigInt, false));
    }
    cols.push(ColumnDef::new("value", desc.value_column_type(), true));
    cols.push(ColumnDef::new("units", ColumnType::Varchar, true));
    cols.extend_from_slice(extra_columns);
    OutputSchema::new(cols)
}

fn compute_valid_times(
    init_time: DateTime<Utc>,
    lead_hours: &[i64],
) -> Result<Vec<DateTime<Utc>>, ZarrzuelaError> {
    let mut out = Vec::with_capacity(lead_hours.len());
    for &h in lead_hours {
        let delta = Duration::try_hours(h)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("lead_hours duration overflow"))?;
        let vt = init_time
            .checked_add_signed(delta)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("valid_time overflow"))?;
        out.push(vt);
    }
    Ok(out)
}

fn collect_axis_indices(req: &ScanRequest, axis_name: &str) -> Result<Vec<u64>, ZarrzuelaError> {
    let mut out = Vec::new();
    if let Some(slice) = req.slices.get(axis_name) {
        for idx in (slice.start as u64)..(slice.stop as u64) {
            out.push(idx);
        }
        return Ok(out);
    }
    if let Some(ps) = &req.point_selection
        && let Some(pos) = ps.axes.iter().position(|a| a == axis_name)
    {
        for tuple in &ps.points {
            out.push(tuple[pos] as u64);
        }
        return Ok(out);
    }
    Err(ZarrzuelaError::invalid_selection(format!(
        "WeatherNext 3 index selection missing axis '{axis_name}'"
    )))
}

fn read_required_utf8(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    key: &str,
    role: ObjectRole,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<String, ZarrzuelaError> {
    let pin = pinned_versions.get(key).cloned().unwrap_or(VersionPin::Any);
    let req = ReadRequest {
        scope: scope.clone(),
        key: key.to_owned(),
        role,
        pin,
        cancel: cancel.clone(),
    };
    match store.get_object(&req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            ..
        } => {
            dependencies.push(ManifestObject::present(key, role, size_bytes, version)?);
            String::from_utf8(data)
                .map_err(|e| ZarrzuelaError::corrupt_data(format!("{key} not UTF-8: {e}")))
        }
        ReadOutcome::Absent => Err(ZarrzuelaError::unavailable(format!(
            "required WeatherNext 3 metadata object '{key}' not found"
        ))),
    }
}

fn read_optional_v3_coord_array(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    array_path: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<Option<(ArrayDescriptor, Vec<TypedScalar>)>, ZarrzuelaError> {
    let meta_key = format!("{array_path}/zarr.json");
    let pin = pinned_versions
        .get(&meta_key)
        .cloned()
        .unwrap_or(VersionPin::Any);
    let req = ReadRequest {
        scope: scope.clone(),
        key: meta_key.clone(),
        role: ObjectRole::Metadata,
        pin,
        cancel: cancel.clone(),
    };
    let raw_meta = match store.get_object(&req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            ..
        } => {
            dependencies.push(ManifestObject::present(
                meta_key,
                ObjectRole::Metadata,
                size_bytes,
                version,
            )?);
            String::from_utf8(data).map_err(|e| {
                ZarrzuelaError::corrupt_data(format!("WN3 zarr.json not UTF-8: {e}"))
            })?
        }
        ReadOutcome::Absent => return Ok(None),
    };
    read_v3_array_values(
        store,
        scope,
        cancel,
        memory,
        array_path,
        &raw_meta,
        ObjectRole::Coordinate,
        pinned_versions,
        dependencies,
    )
    .map(Some)
}

fn read_v3_coord_array(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    array_path: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<(ArrayDescriptor, Vec<TypedScalar>), ZarrzuelaError> {
    read_optional_v3_coord_array(
        store,
        scope,
        cancel,
        memory,
        array_path,
        pinned_versions,
        dependencies,
    )?
    .ok_or_else(|| {
        ZarrzuelaError::unavailable(format!(
            "required WeatherNext 3 coordinate array '{array_path}' not found"
        ))
    })
}

fn read_optional_v3_bool_array(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    array_path: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<Option<Vec<bool>>, ZarrzuelaError> {
    let Some(raw_meta) = read_optional_meta(store, scope, cancel, array_path, pinned_versions, dependencies)? else {
        return Ok(None);
    };
    let (_, scalars) = read_v3_array_values(
        store,
        scope,
        cancel,
        memory,
        array_path,
        &raw_meta,
        ObjectRole::Publication,
        pinned_versions,
        dependencies,
    )?;
    let mut out = Vec::with_capacity(scalars.len());
    for s in scalars {
        match s {
            TypedScalar::Bool(b) => out.push(b),
            TypedScalar::Int8(0) | TypedScalar::Null => out.push(false),
            TypedScalar::Int8(1) => out.push(true),
            _ => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "expected bool values in '{array_path}'"
                )));
            }
        }
    }
    Ok(Some(out))
}

fn read_optional_horizons(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    array_path: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<Option<Vec<Option<i64>>>, ZarrzuelaError> {
    let Some(raw_meta) = read_optional_meta(store, scope, cancel, array_path, pinned_versions, dependencies)? else {
        return Ok(None);
    };
    let (_, scalars) = read_v3_array_values(
        store,
        scope,
        cancel,
        memory,
        array_path,
        &raw_meta,
        ObjectRole::Publication,
        pinned_versions,
        dependencies,
    )?;
    scalars.into_iter().map(published_hours).collect::<Result<Vec<_>, _>>().map(Some)
}

fn published_hours(scalar: TypedScalar) -> Result<Option<i64>, ZarrzuelaError> {
    match scalar {
        TypedScalar::Null => Ok(None),
        TypedScalar::Float32(v) if v.is_nan() => Ok(None),
        TypedScalar::Float32(v) if v.fract() == 0.0 && (0.0..i64::MAX as f32).contains(&v) => Ok(Some(v as i64)),
        TypedScalar::Int64(v) => Ok(Some(v)),
        TypedScalar::Int32(v) => Ok(Some(i64::from(v))),
        other => scalars_to_i64(&[other], "max_lead_hours").map(|v| Some(v[0])),
    }
}

fn read_optional_meta(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    array_path: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<Option<String>, ZarrzuelaError> {
    let meta_key = format!("{array_path}/zarr.json");
    let pin = pinned_versions
        .get(&meta_key)
        .cloned()
        .unwrap_or(VersionPin::Any);
    let req = ReadRequest {
        scope: scope.clone(),
        key: meta_key.clone(),
        role: ObjectRole::Publication,
        pin,
        cancel: cancel.clone(),
    };
    match store.get_object(&req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            ..
        } => {
            dependencies.push(ManifestObject::present(
                meta_key,
                ObjectRole::Publication,
                size_bytes,
                version,
            )?);
            String::from_utf8(data)
                .map(Some)
                .map_err(|e| ZarrzuelaError::corrupt_data(format!("WN3 zarr.json not UTF-8: {e}")))
        }
        ReadOutcome::Absent => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_v3_array_values(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    array_path: &str,
    raw_meta: &str,
    role: ObjectRole,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<(ArrayDescriptor, Vec<TypedScalar>), ZarrzuelaError> {
    let desc = ArrayDescriptor::from_v3(ArrayPath::parse(array_path)?, raw_meta)?;
    if desc.rank() != 1 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "WN3 metadata/coordinate array '{array_path}' must be 1D, got rank {}",
            desc.rank()
        )));
    }
    let total = usize::try_from(desc.shape[0])
        .map_err(|_| ZarrzuelaError::corrupt_data("coordinate array length overflow"))?;
    let mut values = Vec::with_capacity(total);
    let decoder = ZarrsDecoder::new(&desc)?;

    for chunk_idx in 0..desc.outer_grid_shape[0] {
        let key = desc.chunk_object_key(&[chunk_idx])?;
        let pin = pinned_versions.get(&key).cloned().unwrap_or(VersionPin::Any);
        let req = ReadRequest {
            scope: scope.clone(),
            key: key.clone(),
            role,
            pin,
            cancel: cancel.clone(),
        };
        let unit = match store.get_object(&req)? {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                ..
            } => {
                dependencies.push(ManifestObject::present(key, role, size_bytes, version)?);
                decoder.decode_full_chunk(&desc, &data, memory)?
            }
            ReadOutcome::Absent => {
                if role == ObjectRole::Publication && desc.fill_value.is_some() {
                    dependencies.push(ManifestObject::fill_absent(key, role)?);
                    crate::codecs::fill_unit(&desc, memory)?
                } else {
                    return Err(ZarrzuelaError::unavailable(format!(
                        "WN3 metadata/coordinate chunk '{key}' is missing"
                    )));
                }
            }
        };
        let ext = desc.clipped_outer_extent(&[chunk_idx])?[0];
        for local_i in 0..ext.valid_len {
            values.push(extract_value(&unit, &desc, &[local_i])?);
        }
    }

    Ok((desc, values))
}

fn decode_init_times(
    desc: &ArrayDescriptor,
    scalars: &[TypedScalar],
) -> Result<Vec<DateTime<Utc>>, ZarrzuelaError> {
    let val: Value = serde_json::from_str(&desc.raw_metadata_json).map_err(|e| {
        ZarrzuelaError::corrupt_data(format!("invalid init_time zarr.json: {e}"))
    })?;
    let units = val
        .get("attributes")
        .and_then(|a| a.get("units"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ZarrzuelaError::corrupt_data("WN3 init_time array missing attributes.units")
        })?;
    let offsets = scalars_to_i64(scalars, "init_time")?;
    let (step, epoch) = parse_cf_time_units(units)?;
    let mut times = Vec::with_capacity(offsets.len());
    for raw in offsets {
        times.push(add_cf_offset(epoch, step, raw)?);
    }
    if times.is_empty() {
        return Err(ZarrzuelaError::corrupt_data(
            "WN3 init_time coordinate must not be empty",
        ));
    }
    Ok(times)
}

fn decode_lead_hours(
    desc: &ArrayDescriptor,
    scalars: &[TypedScalar],
) -> Result<Vec<i64>, ZarrzuelaError> {
    let val: Value = serde_json::from_str(&desc.raw_metadata_json).map_err(|e| {
        ZarrzuelaError::corrupt_data(format!("invalid lead_time zarr.json: {e}"))
    })?;
    let units = val
        .get("attributes")
        .and_then(|a| a.get("units"))
        .and_then(Value::as_str)
        .unwrap_or("hours");
    let raw = scalars_to_i64(scalars, "prediction_timedelta")?;
    let divisor = match units.trim().to_ascii_lowercase().as_str() {
        "hours" | "hour" | "h" => 1i64,
        "minutes" | "minute" | "m" => 60i64,
        "seconds" | "second" | "s" => 3_600i64,
        "milliseconds" | "millisecond" | "ms" => 3_600_000i64,
        "microseconds" | "microsecond" | "us" => 3_600_000_000i64,
        "nanoseconds" | "nanosecond" | "ns" => 3_600_000_000_000i64,
        other => {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported WN3 lead_time units '{other}'"
            )));
        }
    };
    let mut hours = Vec::with_capacity(raw.len());
    for v in raw {
        if v % divisor != 0 {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "fractional lead hour value {v} ({units}) is unsupported"
            )));
        }
        hours.push(v / divisor);
    }
    Ok(hours)
}

#[derive(Debug, Clone, Copy)]
enum CfTimeStep {
    Days,
    Hours,
    Minutes,
    Seconds,
    Milliseconds,
    Microseconds,
    Nanoseconds,
}

fn parse_cf_time_units(units: &str) -> Result<(CfTimeStep, DateTime<Utc>), ZarrzuelaError> {
    let (unit_str, ref_str) = units.split_once(" since ").ok_or_else(|| {
        ZarrzuelaError::unsupported_layout(format!("unsupported CF time units '{units}'"))
    })?;
    let step = match unit_str.trim().to_ascii_lowercase().as_str() {
        "days" | "day" => CfTimeStep::Days,
        "hours" | "hour" => CfTimeStep::Hours,
        "minutes" | "minute" => CfTimeStep::Minutes,
        "seconds" | "second" => CfTimeStep::Seconds,
        "milliseconds" | "millisecond" => CfTimeStep::Milliseconds,
        "microseconds" | "microsecond" => CfTimeStep::Microseconds,
        "nanoseconds" | "nanosecond" => CfTimeStep::Nanoseconds,
        other => {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported CF time unit '{other}'"
            )));
        }
    };
    let trimmed = ref_str.trim();
    let epoch = if trimmed.ends_with('Z') {
        parse_utc_z(trimmed)?
    } else if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S") {
        DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc)
    } else if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M:%S") {
        DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc)
    } else if let Ok(nd) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let ndt = NaiveDateTime::new(nd, NaiveTime::MIN);
        DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc)
    } else {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "unparseable CF time epoch '{trimmed}'"
        )));
    };
    Ok((step, epoch))
}

fn add_cf_offset(
    epoch: DateTime<Utc>,
    step: CfTimeStep,
    raw: i64,
) -> Result<DateTime<Utc>, ZarrzuelaError> {
    let delta = match step {
        CfTimeStep::Days => Duration::try_days(raw),
        CfTimeStep::Hours => Duration::try_hours(raw),
        CfTimeStep::Minutes => Duration::try_minutes(raw),
        CfTimeStep::Seconds => Duration::try_seconds(raw),
        CfTimeStep::Milliseconds => Duration::try_milliseconds(raw),
        CfTimeStep::Microseconds => Some(Duration::microseconds(raw)),
        CfTimeStep::Nanoseconds => Some(Duration::nanoseconds(raw)),
    }
    .ok_or_else(|| ZarrzuelaError::corrupt_data("CF time offset overflow"))?;
    epoch
        .checked_add_signed(delta)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("CF timestamp overflow"))
}

fn scalars_to_i64(scalars: &[TypedScalar], name: &str) -> Result<Vec<i64>, ZarrzuelaError> {
    let mut out = Vec::with_capacity(scalars.len());
    for s in scalars {
        let v = match s {
            TypedScalar::Int8(x) => i64::from(*x),
            TypedScalar::Int16(x) => i64::from(*x),
            TypedScalar::Int32(x) => i64::from(*x),
            TypedScalar::Int64(x) => *x,
            TypedScalar::UInt8(x) => i64::from(*x),
            TypedScalar::UInt16(x) => i64::from(*x),
            TypedScalar::UInt32(x) => i64::from(*x),
            TypedScalar::UInt64(x) => i64::try_from(*x)
                .map_err(|_| ZarrzuelaError::corrupt_data(format!("{name} value exceeds i64")))?,
            _ => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "expected integer values in '{name}'"
                )));
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn scalars_to_f64(scalars: &[TypedScalar], name: &str) -> Result<Vec<f64>, ZarrzuelaError> {
    let mut out = Vec::with_capacity(scalars.len());
    for s in scalars {
        let v = match s {
            TypedScalar::Int8(x) => f64::from(*x),
            TypedScalar::Int16(x) => f64::from(*x),
            TypedScalar::Int32(x) => f64::from(*x),
            TypedScalar::Int64(x) => *x as f64,
            TypedScalar::UInt8(x) => f64::from(*x),
            TypedScalar::UInt16(x) => f64::from(*x),
            TypedScalar::UInt32(x) => f64::from(*x),
            TypedScalar::UInt64(x) => *x as f64,
            TypedScalar::Float32(x) => f64::from(*x),
            TypedScalar::Float64(x) => *x,
            _ => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "invalid coordinate value in '{name}'"
                )));
            }
        };
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BBox, ErrorCode, LeadRange, LonLat, MemoryBudget, SourceSpec};
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};
    use crate::store::LocalStore;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn publication_horizon_distinguishes_missing_from_fractional() {
        assert_eq!(published_hours(TypedScalar::Float32(360.0)).unwrap(), Some(360));
        assert_eq!(published_hours(TypedScalar::Float32(f32::NAN)).unwrap(), None);
        assert!(published_hours(TypedScalar::Float32(48.5)).is_err());
    }
    fn wn3_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/fixtures/wn3")
    }

    fn open_wn3_store() -> (Arc<LocalStore>, AccessScope) {
        let root = wn3_root();
        let store = Arc::new(LocalStore::open(&root).unwrap());
        let scope = AccessScope::new(
            StoreBackend::Local,
            store.canonical_root().to_owned(),
            PrincipalScope::Public,
            BillingContext::None,
            0,
            0,
        )
        .unwrap();
        (store, scope)
    }

    fn load_array_desc(array_path: &str) -> ArrayDescriptor {
        let meta = fs::read_to_string(wn3_root().join(array_path).join("zarr.json")).unwrap();
        ArrayDescriptor::from_v3(ArrayPath::parse(array_path).unwrap(), &meta).unwrap()
    }

    fn load_truth() -> Value {
        let raw = fs::read_to_string(wn3_root().join("forecast_truth.json")).unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    #[test]
    fn full_360h_run_50_stations_and_std_statistic_boundary() {
        let (store, scope) = open_wn3_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();
        let coords = WeatherNext3Adapter::load_group_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();

        let truth = load_truth();
        let stations: Vec<LonLat> = truth["stations_seed42"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                LonLat::new(
                    pair["longitude"].as_f64().unwrap(),
                    pair["latitude"].as_f64().unwrap(),
                )
                .unwrap()
            })
            .collect();
        assert_eq!(stations.len(), 50);

        let mean_desc = load_array_desc("res_0p1/temperature_2m_mean");
        let init0 = parse_utc_z("2026-12-22T00:00:00Z").unwrap();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(init0);
        req.lead_range = Some(LeadRange::new(1, 361).unwrap());
        req.locations = Some(stations.clone());

        let resolved = WeatherNext3Adapter::resolve_query(&mean_desc, &coords, &req).unwrap();
        assert_eq!(resolved.statistic, "mean");
        assert_eq!(resolved.query.selection.total_rows(), 18_000);
        assert_eq!(resolved.matched_lead_hours.len(), 360);
        assert_eq!(resolved.valid_times[0], init0 + Duration::hours(1));
        assert_eq!(resolved.valid_times[359], init0 + Duration::hours(360));
        assert!(resolved.schema.columns().iter().any(|c| c.name == "statistic"));
        assert!(resolved.schema.columns().iter().any(|c| c.name == "lead_hours"));

        // Second statistic across shard boundary leads 48..=49.
        let std_desc = load_array_desc("res_0p1/temperature_2m_std");
        req.array_path = ArrayPath::parse("res_0p1/temperature_2m_std").unwrap();
        req.lead_range = Some(LeadRange::new(48, 50).unwrap());
        req.locations = Some(vec![stations[0]]);
        let std_res = WeatherNext3Adapter::resolve_query(&std_desc, &coords, &req).unwrap();
        assert_eq!(std_res.statistic, "std");
        assert_eq!(std_res.matched_lead_hours, vec![48, 49]);
        assert_eq!(std_res.query.selection.total_rows(), 2);

        // Map box at lead 24 matches forecast_truth.json count (270 cells).
        let mut map_req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        map_req.init_time = Some(init0);
        map_req.lead_range = Some(LeadRange::new(24, 25).unwrap());
        map_req.bbox = Some(BBox::new(105.0, 31.0, 112.0, 40.0).unwrap());
        let map_res = WeatherNext3Adapter::resolve_query(&mean_desc, &coords, &map_req).unwrap();
        assert_eq!(map_res.query.selection.total_rows(), 270);
    }

    #[test]
    fn interim_48h_rejects_lead_49_in_coordinate_and_index_modes() {
        let (store, scope) = open_wn3_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();

        // 1. Interim second run inside res_0p1 (2026-12-22T06:00:00Z, max_lead_hours = 48).
        let coords = WeatherNext3Adapter::load_group_coordinates(
            store.clone(),
            &scope,
            &cancel,
            &mem,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = load_array_desc("res_0p1/temperature_2m_mean");
        let init1 = parse_utc_z("2026-12-22T06:00:00Z").unwrap();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(init1);
        req.lead_range = Some(LeadRange::new(1, 49).unwrap());
        req.locations = Some(vec![LonLat::new(108.0, 35.0).unwrap()]);
        assert_eq!(
            WeatherNext3Adapter::resolve_query(&desc, &coords, &req)
                .unwrap()
                .matched_lead_hours
                .len(),
            48
        );

        // Lead 49 rejected in coordinate mode.
        req.lead_range = Some(LeadRange::new(48, 50).unwrap());
        assert_eq!(
            WeatherNext3Adapter::resolve_query(&desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        // Lead 49 (index 48) rejected in index mode too.
        let mut idx_req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        idx_req
            .slices
            .insert("init_time".into(), SliceRange::new(1, 2).unwrap());
        idx_req
            .slices
            .insert("prediction_timedelta".into(), SliceRange::new(47, 49).unwrap());
        idx_req
            .slices
            .insert("lat".into(), SliceRange::new(0, 1).unwrap());
        idx_req
            .slices
            .insert("lon".into(), SliceRange::new(0, 1).unwrap());
        assert_eq!(
            WeatherNext3Adapter::resolve_query(&desc, &coords, &idx_req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        // 2. Standalone res_0p1_interim group (max_lead_hours = 48).
        let interim_coords = WeatherNext3Adapter::load_group_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            "res_0p1_interim",
            &BTreeMap::new(),
        )
        .unwrap();
        let interim_desc = load_array_desc("res_0p1_interim/temperature_2m_mean");
        let mut ireq = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1_interim/temperature_2m_mean").unwrap(),
        );
        ireq.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        ireq.lead_range = Some(LeadRange::new(48, 50).unwrap());
        ireq.locations = Some(vec![LonLat::new(108.0, 35.0).unwrap()]);
        assert_eq!(
            WeatherNext3Adapter::resolve_query(&interim_desc, &interim_coords, &ireq)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );
    }

    #[test]
    fn unpublished_group_and_missing_publication_flags_fail_closed() {
        let (store, scope) = open_wn3_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();

        let unpub = WeatherNext3Adapter::load_group_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            "res_0p05",
            &BTreeMap::new(),
        )
        .unwrap();
        let unpub_desc = load_array_desc("res_0p05/temperature_2m_mean");
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p05/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        req.lead_range = Some(LeadRange::new(1, 2).unwrap());
        req.locations = Some(vec![LonLat::new(108.0, 35.0).unwrap()]);
        assert_eq!(
            WeatherNext3Adapter::resolve_query(&unpub_desc, &unpub, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        // Missing publication flags MUST fail with Unavailable (never assume published).
        let missing_pub = Wn3Publication {
            group_is_processed: None,
            group_max_lead_hours: Some(360),
            run_is_processed: None,
            run_max_lead_hours: None,
        };
        assert_eq!(
            missing_pub
                .require_published("res_x", 0, parse_utc_z("2026-12-22T00:00:00Z").unwrap())
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        // Reject missing group prefix and ERA5-only arguments.
        assert_eq!(
            Wn3ArrayPath::parse(&ArrayPath::parse("temperature_2m_mean").unwrap())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
    }
}
