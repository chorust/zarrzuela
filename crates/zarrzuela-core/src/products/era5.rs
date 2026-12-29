//! ERA5 v2 dimension resolution, UTC time parsing, final vs provisional (ERA5T) coverage,
//! exact pressure-level validation, and coordinate/index-mode query binding.

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::codecs::{extract_value, TypedScalar, ZarrsDecoder};
use crate::layout::ArrayDescriptor;
use crate::model::{
    parse_utc_z, ArrayPath, ColumnDef, ColumnType, DType, ManifestObject, ObjectRole,
    OutputSchema, PointSelection, ScanRequest, SliceRange, ZarrzuelaError,
};
use crate::products::grid::{
    exact_coordinate_index, resolve_bbox, resolve_locations, CoordinateAxis, LongitudeAxis,
};
use crate::products::{
    ProductAdapter, ProductKind, PublicationStatus, ResolvedProductQuery, TrustedProductProfile,
};
use crate::runtime::MemoryPool;
use crate::store::{CancelToken, ObjectStore, ReadOutcome, ReadRequest, VersionPin};
use crate::store::identity::AccessScope;
use crate::selection::CompiledSelection;

/// Distinguishes 3D surface arrays from 4D pressure-level arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Era5FieldKind {
    Surface,
    PressureLevel,
}

/// Published final and provisional (ERA5T) UTC coverage bounds from store root `.zattrs`.
///
/// Date-only ISO strings (`"YYYY-MM-DD"`) denote inclusive end-of-day UTC (`23:59:59Z`)
/// so hourly timestamps `00:00Z..=23:00Z` on that day are included and the next midnight is excluded.
/// Full RFC 3339 timestamps with `Z` denote the exact inclusive UTC instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Era5PublicationLimits {
    pub valid_time_stop: DateTime<Utc>,
    pub valid_time_stop_era5t: DateTime<Utc>,
}

impl Era5PublicationLimits {
    /// Parses `valid_time_stop` (required) and `valid_time_stop_era5t` (optional) from root `.zattrs`.
    pub fn from_root_attrs_json(raw: &str) -> Result<Self, ZarrzuelaError> {
        let val: Value = serde_json::from_str(raw).map_err(|e| {
            ZarrzuelaError::corrupt_data(format!("invalid ERA5 root .zattrs JSON: {e}"))
        })?;
        let obj = val.as_object().ok_or_else(|| {
            ZarrzuelaError::corrupt_data("ERA5 root .zattrs must be a JSON object")
        })?;

        let final_raw = obj
            .get("valid_time_stop")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ZarrzuelaError::unavailable(
                    "ERA5 root .zattrs missing required valid_time_stop publication limit",
                )
            })?;
        let valid_time_stop = parse_era5_limit(final_raw, "valid_time_stop")?;

        let valid_time_stop_era5t = match obj.get("valid_time_stop_era5t") {
            None | Some(Value::Null) => valid_time_stop,
            Some(Value::String(s)) => parse_era5_limit(s, "valid_time_stop_era5t")?,
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "ERA5 valid_time_stop_era5t must be a string or null",
                ));
            }
        };

        if valid_time_stop_era5t < valid_time_stop {
            return Err(ZarrzuelaError::corrupt_data(
                "ERA5 valid_time_stop_era5t precedes valid_time_stop",
            ));
        }

        Ok(Self {
            valid_time_stop,
            valid_time_stop_era5t,
        })
    }

    /// Classifies a UTC timestamp against final and provisional coverage.
    /// Returns `Ok(false)` for final data, `Ok(true)` for permitted preliminary ERA5T data,
    /// or `ErrorCode::Unavailable` if outside allowed coverage.
    pub fn classify_time(
        self,
        t: DateTime<Utc>,
        allow_preliminary: bool,
    ) -> Result<bool, ZarrzuelaError> {
        if t <= self.valid_time_stop {
            return Ok(false);
        }
        if t > self.valid_time_stop_era5t {
            return Err(ZarrzuelaError::unavailable(format!(
                "requested ERA5 time {} exceeds published ERA5T limit {}",
                t.to_rfc3339(),
                self.valid_time_stop_era5t.to_rfc3339()
            )));
        }
        if allow_preliminary {
            Ok(true)
        } else {
            Err(ZarrzuelaError::unavailable(format!(
                "requested ERA5 time {} exceeds final coverage limit {} (set allow_preliminary := true for ERA5T through {})",
                t.to_rfc3339(),
                self.valid_time_stop.to_rfc3339(),
                self.valid_time_stop_era5t.to_rfc3339()
            )))
        }
    }
}

/// Strictly ascending UTC time coordinate axis decoded from CF-style units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5TimeAxis {
    times: Vec<DateTime<Utc>>,
}

impl Era5TimeAxis {
    pub fn new(times: Vec<DateTime<Utc>>) -> Result<Self, ZarrzuelaError> {
        if times.is_empty() {
            return Err(ZarrzuelaError::corrupt_data(
                "ERA5 time axis must not be empty",
            ));
        }
        for pair in times.windows(2) {
            if pair[1] <= pair[0] {
                return Err(ZarrzuelaError::corrupt_data(
                    "ERA5 time axis must be strictly ascending without duplicates",
                ));
            }
        }
        Ok(Self { times })
    }

    /// Decodes integer CF offsets (`"<unit> since <epoch>"`) into UTC timestamps.
    pub fn from_cf_offsets(
        offsets: &[i64],
        units: &str,
        calendar: Option<&str>,
    ) -> Result<Self, ZarrzuelaError> {
        validate_cf_calendar(calendar)?;
        let (step, epoch) = parse_cf_time_units(units)?;
        let mut times = Vec::with_capacity(offsets.len());
        for &raw in offsets {
            let dt = add_cf_offset(epoch, step, raw)?;
            times.push(dt);
        }
        Self::new(times)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    #[must_use]
    pub fn times(&self) -> &[DateTime<Utc>] {
        &self.times
    }

    pub fn time_at_index(&self, idx: u64) -> Result<DateTime<Utc>, ZarrzuelaError> {
        let i = usize::try_from(idx).map_err(|_| {
            ZarrzuelaError::invalid_selection(format!("time index {idx} out of range"))
        })?;
        self.times.get(i).copied().ok_or_else(|| {
            ZarrzuelaError::invalid_selection(format!(
                "time index {idx} out of bounds for length {}",
                self.times.len()
            ))
        })
    }

    /// Resolves a half-open UTC interval `[start, stop)` into a half-open index slice
    /// and its matched UTC timestamps. Next midnight is strictly excluded.
    pub fn resolve_range(
        &self,
        start: DateTime<Utc>,
        stop: DateTime<Utc>,
    ) -> Result<(SliceRange, Vec<DateTime<Utc>>), ZarrzuelaError> {
        if stop < start {
            return Err(ZarrzuelaError::invalid_selection(
                "time_range stop must be greater than or equal to start",
            ));
        }
        if start == stop {
            return Ok((SliceRange { start: 0, stop: 0 }, Vec::new()));
        }
        let s_idx = self.times.partition_point(|&t| t < start);
        let e_idx = self.times.partition_point(|&t| t < stop);
        if e_idx <= s_idx {
            return Ok((SliceRange { start: 0, stop: 0 }, Vec::new()));
        }
        let slice = SliceRange::new(s_idx as i64, e_idx as i64)?;
        Ok((slice, self.times[s_idx..e_idx].to_vec()))
    }
}

/// Resolved ERA5 coordinate axes loaded from a store (version-recorded for replay).
#[derive(Debug, Clone)]
pub struct Era5Coordinates {
    pub limits: Era5PublicationLimits,
    pub time: Era5TimeAxis,
    pub latitude: CoordinateAxis,
    pub longitude: LongitudeAxis,
    pub level: Option<CoordinateAxis>,
    pub dependencies: Vec<ManifestObject>,
}

/// Resolved ERA5 query carrying publication flags, output schema, and replay dependencies.
#[derive(Debug, Clone)]
pub struct Era5ResolvedQuery {
    pub field_kind: Era5FieldKind,
    pub query: ResolvedProductQuery,
    pub schema: OutputSchema,
    pub limits: Era5PublicationLimits,
    /// Per-matched-time `preliminary` flags aligned with `query.matched_times`.
    pub preliminary_by_time: Vec<bool>,
    pub dependencies: Vec<ManifestObject>,
}

/// Stateless ERA5 product adapter implementing `ProductAdapter` and coordinate/index binding.
#[derive(Debug, Clone, Default)]
pub struct Era5Adapter;

impl Era5Adapter {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Classifies an array as 3D surface or 4D pressure-level ERA5 data.
    pub fn classify_field(desc: &ArrayDescriptor) -> Result<Era5FieldKind, ZarrzuelaError> {
        let has_time = desc.axis_index("time").is_some();
        let has_lat = desc.axis_index("latitude").is_some();
        let has_lon = desc.axis_index("longitude").is_some();
        let has_level = desc.axis_index("level").is_some();
        if !has_time || !has_lat || !has_lon {
            return Err(ZarrzuelaError::unsupported_layout(
                "ERA5 array must declare 'time', 'latitude', and 'longitude' axes",
            ));
        }
        match (desc.rank(), has_level) {
            (3, false) => Ok(Era5FieldKind::Surface),
            (4, true) => Ok(Era5FieldKind::PressureLevel),
            _ => Err(ZarrzuelaError::unsupported_layout(
                "ERA5 array must be 3D surface or 4D pressure-level (time, level, latitude, longitude)",
            )),
        }
    }

    /// Resolves publication limits and coordinate arrays from an `ObjectStore`.
    pub fn load_coordinates(
        store: Arc<dyn ObjectStore>,
        scope: &AccessScope,
        cancel: &CancelToken,
        memory: &MemoryPool,
        need_level: bool,
        pinned_versions: &BTreeMap<String, VersionPin>,
    ) -> Result<Era5Coordinates, ZarrzuelaError> {
        let mut dependencies = Vec::new();

        // 1. Store root .zattrs (publication limits).
        let attrs_key = ".zattrs";
        let attrs_pin = pinned_versions
            .get(attrs_key)
            .cloned()
            .unwrap_or(VersionPin::Any);
        let attrs_req = ReadRequest {
            scope: scope.clone(),
            key: attrs_key.to_owned(),
            role: ObjectRole::Publication,
            pin: attrs_pin,
            cancel: cancel.clone(),
        };
        let attrs_raw = match store.get_object(&attrs_req)? {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                ..
            } => {
                dependencies.push(ManifestObject::present(
                    attrs_key,
                    ObjectRole::Publication,
                    size_bytes,
                    version,
                )?);
                String::from_utf8(data).map_err(|e| {
                    ZarrzuelaError::corrupt_data(format!("ERA5 root .zattrs not UTF-8: {e}"))
                })?
            }
            ReadOutcome::Absent => {
                return Err(ZarrzuelaError::unavailable(
                    "ERA5 store missing root .zattrs publication metadata",
                ));
            }
        };
        let limits = Era5PublicationLimits::from_root_attrs_json(&attrs_raw)?;

        // 2. Time coordinate array.
        let (time_desc, time_raw) = read_v2_coord_array(
            &store,
            scope,
            cancel,
            memory,
            "time",
            pinned_versions,
            &mut dependencies,
        )?;
        let time = decode_time_axis(&time_desc, &time_raw)?;

        // 3. Latitude and longitude axes.
        let (_, lat_vals) = read_v2_coord_array(
            &store,
            scope,
            cancel,
            memory,
            "latitude",
            pinned_versions,
            &mut dependencies,
        )?;
        let latitude = CoordinateAxis::new(scalars_to_f64(&lat_vals, "latitude")?)?;

        let (_, lon_vals) = read_v2_coord_array(
            &store,
            scope,
            cancel,
            memory,
            "longitude",
            pinned_versions,
            &mut dependencies,
        )?;
        let longitude = LongitudeAxis::new(scalars_to_f64(&lon_vals, "longitude")?)?;

        // 4. Optional pressure level axis.
        let level = if need_level {
            let (_, lvl_vals) = read_v2_coord_array(
                &store,
                scope,
                cancel,
                memory,
                "level",
                pinned_versions,
                &mut dependencies,
            )?;
            Some(CoordinateAxis::new(scalars_to_f64(&lvl_vals, "level")?)?)
        } else {
            None
        };

        Ok(Era5Coordinates {
            limits,
            time,
            latitude,
            longitude,
            level,
            dependencies,
        })
    }

    /// Resolves either coordinate-mode or index-mode ERA5 requests while enforcing
    /// publication coverage and surface vs pressure-level rules.
    pub fn resolve_query(
        desc: &ArrayDescriptor,
        coords: &Era5Coordinates,
        req: &ScanRequest,
    ) -> Result<Era5ResolvedQuery, ZarrzuelaError> {
        req.validate()?;
        if req.init_time.is_some() || req.lead_range.is_some() {
            return Err(ZarrzuelaError::invalid_selection(
                "init_time and lead_range are invalid for ERA5",
            ));
        }

        let field_kind = Self::classify_field(desc)?;
        if req.is_coordinate_mode() {
            Self::resolve_coordinate_mode(desc, coords, req, field_kind)
        } else {
            Self::resolve_index_mode(desc, coords, req, field_kind)
        }
    }

    fn resolve_coordinate_mode(
        desc: &ArrayDescriptor,
        coords: &Era5Coordinates,
        req: &ScanRequest,
        field_kind: Era5FieldKind,
    ) -> Result<Era5ResolvedQuery, ZarrzuelaError> {
        let tr = req.time_range.ok_or_else(|| {
            ZarrzuelaError::invalid_selection("ERA5 coordinate mode requires time_range")
        })?;

        let resolved_level = match (field_kind, req.level) {
            (Era5FieldKind::PressureLevel, None) => {
                return Err(ZarrzuelaError::invalid_selection(
                    "ERA5 pressure-level field requires explicit 'level' argument",
                ));
            }
            (Era5FieldKind::Surface, Some(_)) => {
                return Err(ZarrzuelaError::invalid_selection(
                    "ERA5 surface field does not accept 'level' argument",
                ));
            }
            (Era5FieldKind::Surface, None) => None,
            (Era5FieldKind::PressureLevel, Some(lvl)) => {
                let axis = coords.level.as_ref().ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("ERA5 level coordinate axis was not loaded")
                })?;
                let idx = exact_coordinate_index(axis, lvl)?.ok_or_else(|| {
                    ZarrzuelaError::invalid_selection(format!(
                        "requested ERA5 pressure level {lvl} does not exist in source coordinates"
                    ))
                })?;
                Some((lvl, idx))
            }
        };

        let (time_slice, matched_times) = coords.time.resolve_range(tr.start, tr.stop)?;
        let (preliminary_by_time, publication_status) =
            classify_times(&coords.limits, &matched_times, req.allow_preliminary)?;

        let mut multi_slices: BTreeMap<String, Vec<SliceRange>> = BTreeMap::new();
        multi_slices.insert("time".to_owned(), vec![time_slice]);
        if let Some((_, lvl_idx)) = resolved_level {
            multi_slices.insert(
                "level".to_owned(),
                vec![SliceRange::new(lvl_idx as i64, lvl_idx as i64 + 1)?],
            );
        }

        let (matched_locations, point_selection) = if let Some(locs) = &req.locations {
            let matched = resolve_locations(&coords.longitude, &coords.latitude, locs)?;
            let pts: Vec<Vec<i64>> = matched
                .iter()
                .map(|m| vec![m.lat_idx as i64, m.lon_idx as i64])
                .collect();
            let ps = PointSelection::new(vec!["latitude".to_owned(), "longitude".to_owned()], pts)?;
            (Some(matched), Some(ps))
        } else if let Some(bbox) = req.bbox {
            let rb = resolve_bbox(&coords.longitude, &coords.latitude, bbox)?;
            multi_slices.insert("latitude".to_owned(), vec![rb.lat_slice]);
            if rb.lon_slices.is_empty() {
                multi_slices.insert("longitude".to_owned(), vec![SliceRange { start: 0, stop: 0 }]);
            } else {
                multi_slices.insert("longitude".to_owned(), rb.lon_slices);
            }
            (None, None)
        } else {
            return Err(ZarrzuelaError::invalid_selection(
                "ERA5 coordinate mode requires exactly one of locations or bbox",
            ));
        };

        let selection = CompiledSelection::compile_multi_slices(
            desc,
            &multi_slices,
            point_selection.as_ref(),
            false,
        )?;
        let has_points = req.locations.is_some();
        let extra_columns = era5_extra_columns(field_kind);
        let schema = build_output_schema(desc, has_points, &extra_columns)?;
        let preliminary = preliminary_by_time.iter().any(|&p| p);

        Ok(Era5ResolvedQuery {
            field_kind,
            query: ResolvedProductQuery {
                product: ProductKind::Era5,
                publication_status,
                selection,
                extra_columns,
                matched_locations,
                matched_times,
                level: resolved_level.map(|(l, _)| l),
                preliminary,
                init_time: None,
                statistic: None,
            },
            schema,
            limits: coords.limits,
            preliminary_by_time,
            dependencies: coords.dependencies.clone(),
        })
    }

    fn resolve_index_mode(
        desc: &ArrayDescriptor,
        coords: &Era5Coordinates,
        req: &ScanRequest,
        field_kind: Era5FieldKind,
    ) -> Result<Era5ResolvedQuery, ZarrzuelaError> {
        // Explicit selections are required on recognized ERA5 stores (no unbounded full array).
        let selection = CompiledSelection::from_request(desc, req, false)?;
        let time_axis_idx = desc
            .axis_index("time")
            .ok_or_else(|| ZarrzuelaError::unsupported_layout("ERA5 missing 'time' axis"))?;

        let mut selected_times = Vec::new();
        if let Some(time_slice) = req.slices.get("time") {
            for idx in (time_slice.start as u64)..(time_slice.stop as u64) {
                selected_times.push(coords.time.time_at_index(idx)?);
            }
        } else if let Some(ps) = &req.point_selection
            && let Some(pos) = ps.axes.iter().position(|a| a == "time")
        {
            for tuple in &ps.points {
                let idx = tuple[pos] as u64;
                selected_times.push(coords.time.time_at_index(idx)?);
            }
        } else {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "ERA5 index selection missing 'time' axis (index {time_axis_idx})"
            )));
        }

        let (preliminary_by_time, publication_status) =
            classify_times(&coords.limits, &selected_times, req.allow_preliminary)?;
        let has_points = req.point_selection.is_some();
        let schema = build_output_schema(desc, has_points, &[])?;
        let preliminary = preliminary_by_time.iter().any(|&p| p);

        Ok(Era5ResolvedQuery {
            field_kind,
            query: ResolvedProductQuery {
                product: ProductKind::Era5,
                publication_status,
                selection,
                extra_columns: Vec::new(),
                matched_locations: None,
                matched_times: selected_times,
                level: None,
                preliminary,
                init_time: None,
                statistic: None,
            },
            schema,
            limits: coords.limits,
            preliminary_by_time,
            dependencies: coords.dependencies.clone(),
        })
    }
}

impl ProductAdapter for Era5Adapter {
    fn kind(&self) -> ProductKind {
        ProductKind::Era5
    }

    fn profile(&self) -> TrustedProductProfile {
        TrustedProductProfile::era5()
    }

    fn validate_request(&self, request: &ScanRequest) -> Result<(), ZarrzuelaError> {
        request.validate()?;
        if request.init_time.is_some() || request.lead_range.is_some() {
            return Err(ZarrzuelaError::invalid_selection(
                "init_time and lead_range are invalid for ERA5",
            ));
        }
        Ok(())
    }

    fn extra_columns(&self, request: &ScanRequest) -> Vec<ColumnDef> {
        if !request.is_coordinate_mode() {
            return Vec::new();
        }
        let kind = if request.level.is_some() {
            Era5FieldKind::PressureLevel
        } else {
            Era5FieldKind::Surface
        };
        era5_extra_columns(kind)
    }
}

fn era5_extra_columns(field_kind: Era5FieldKind) -> Vec<ColumnDef> {
    let mut cols = vec![
        ColumnDef::new("longitude", ColumnType::Double, false),
        ColumnDef::new("latitude", ColumnType::Double, false),
        ColumnDef::new("valid_time", ColumnType::TimestampTz, false),
        ColumnDef::new("preliminary", ColumnType::Boolean, false),
    ];
    if field_kind == Era5FieldKind::PressureLevel {
        cols.push(ColumnDef::new("level", ColumnType::Double, false));
    }
    cols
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

fn classify_times(
    limits: &Era5PublicationLimits,
    times: &[DateTime<Utc>],
    allow_preliminary: bool,
) -> Result<(Vec<bool>, PublicationStatus), ZarrzuelaError> {
    let mut flags = Vec::with_capacity(times.len());
    let mut any_preliminary = false;
    for &t in times {
        let is_prelim = limits.classify_time(t, allow_preliminary)?;
        if is_prelim {
            any_preliminary = true;
        }
        flags.push(is_prelim);
    }
    let status = if any_preliminary {
        PublicationStatus::Provisional
    } else {
        PublicationStatus::Published
    };
    Ok((flags, status))
}

fn parse_era5_limit(raw: &str, field: &str) -> Result<DateTime<Utc>, ZarrzuelaError> {
    if raw.ends_with('Z') {
        return parse_utc_z(raw).map_err(|e| {
            ZarrzuelaError::corrupt_data(format!("invalid ERA5 {field} timestamp: {}", e.message()))
        });
    }
    if let Ok(date) = NaiveDate::parse_from_str(raw, "%Y-%m-%d") {
        let eod = date.and_hms_opt(23, 59, 59).ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!("invalid ERA5 {field} date '{raw}'"))
        })?;
        return Ok(DateTime::<Utc>::from_naive_utc_and_offset(eod, Utc));
    }
    Err(ZarrzuelaError::corrupt_data(format!(
        "invalid ERA5 {field} format '{raw}'; expected YYYY-MM-DD or RFC3339 Z"
    )))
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

fn validate_cf_calendar(calendar: Option<&str>) -> Result<(), ZarrzuelaError> {
    match calendar.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("standard") | Some("gregorian") | Some("proleptic_gregorian") => Ok(()),
        Some(other) => Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported ERA5 time calendar '{other}'"
        ))),
    }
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

fn read_v2_coord_array(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    memory: &MemoryPool,
    name: &str,
    pinned_versions: &BTreeMap<String, VersionPin>,
    dependencies: &mut Vec<ManifestObject>,
) -> Result<(ArrayDescriptor, Vec<TypedScalar>), ZarrzuelaError> {
    let zarray_key = format!("{name}/.zarray");
    let zarray_json = read_required_utf8(
        store,
        scope,
        cancel,
        &zarray_key,
        ObjectRole::Metadata,
        pinned_versions,
        dependencies,
    )?;

    let zattrs_key = format!("{name}/.zattrs");
    let zattrs_pin = pinned_versions
        .get(&zattrs_key)
        .cloned()
        .unwrap_or(VersionPin::Any);
    let zattrs_req = ReadRequest {
        scope: scope.clone(),
        key: zattrs_key.clone(),
        role: ObjectRole::Metadata,
        pin: zattrs_pin,
        cancel: cancel.clone(),
    };
    let zattrs_json = match store.get_object(&zattrs_req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            ..
        } => {
            dependencies.push(ManifestObject::present(
                zattrs_key,
                ObjectRole::Metadata,
                size_bytes,
                version,
            )?);
            Some(String::from_utf8(data).map_err(|e| {
                ZarrzuelaError::corrupt_data(format!("coordinate .zattrs not UTF-8: {e}"))
            })?)
        }
        ReadOutcome::Absent => None,
    };

    let desc = ArrayDescriptor::from_v2(
        ArrayPath::parse(name)?,
        &zarray_json,
        zattrs_json.as_deref(),
    )?;
    if desc.rank() != 1 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "ERA5 coordinate array '{name}' must be 1D, got rank {}",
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
            role: ObjectRole::Coordinate,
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
                dependencies.push(ManifestObject::present(
                    key,
                    ObjectRole::Coordinate,
                    size_bytes,
                    version,
                )?);
                decoder.decode_full_chunk(&desc, &data, memory)?
            }
            ReadOutcome::Absent => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "ERA5 coordinate chunk '{key}' is missing"
                )));
            }
        };
        let ext = desc.clipped_outer_extent(&[chunk_idx])?[0];
        for local_i in 0..ext.valid_len {
            values.push(extract_value(&unit, &desc, &[local_i])?);
        }
    }

    Ok((desc, values))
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
        ReadOutcome::Absent => Err(ZarrzuelaError::unknown_source(format!(
            "required metadata object '{key}' not found"
        ))),
    }
}

fn decode_time_axis(
    desc: &ArrayDescriptor,
    scalars: &[TypedScalar],
) -> Result<Era5TimeAxis, ZarrzuelaError> {
    let attrs: Value = match &desc.raw_attrs_json {
        Some(raw) => serde_json::from_str(raw).map_err(|e| {
            ZarrzuelaError::corrupt_data(format!("invalid time .zattrs JSON: {e}"))
        })?,
        None => {
            return Err(ZarrzuelaError::corrupt_data(
                "ERA5 time coordinate missing .zattrs units",
            ));
        }
    };
    let units = attrs
        .get("units")
        .and_then(Value::as_str)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("ERA5 time coordinate missing 'units'"))?;
    let calendar = attrs.get("calendar").and_then(Value::as_str);

    let mut offsets = Vec::with_capacity(scalars.len());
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
                .map_err(|_| ZarrzuelaError::corrupt_data("time offset exceeds i64"))?,
            _ => {
                return Err(ZarrzuelaError::unsupported_layout(format!(
                    "unsupported ERA5 time coordinate dtype {:?}",
                    desc.dtype
                )));
            }
        };
        offsets.push(v);
    }
    if desc.dtype == DType::Float32 || desc.dtype == DType::Float64 {
        return Err(ZarrzuelaError::unsupported_layout(
            "floating ERA5 time coordinates are unsupported",
        ));
    }
    Era5TimeAxis::from_cf_offsets(&offsets, units, calendar)
}

fn scalars_to_f64(scalars: &[TypedScalar], axis_name: &str) -> Result<Vec<f64>, ZarrzuelaError> {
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
            TypedScalar::Bool(_) | TypedScalar::Null => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "invalid coordinate value in ERA5 axis '{axis_name}'"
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
    use crate::model::{BBox, ErrorCode, LonLat, MemoryBudget, SourceSpec, TimeRange};
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};
    use crate::store::LocalStore;
    use std::fs;
    use std::path::Path;

    fn write_f64_coord(root: &Path, name: &str, vals: &[f64], extra_attrs: &str) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        let zarray = format!(
            r#"{{"shape":[{}],"chunks":[{}],"dtype":"<f8","fill_value":"NaN","order":"C","filters":null,"compressor":null,"zarr_format":2}}"#,
            vals.len(),
            vals.len()
        );
        fs::write(dir.join(".zarray"), zarray).unwrap();
        fs::write(dir.join(".zattrs"), extra_attrs).unwrap();
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join("0"), bytes).unwrap();
    }

    fn write_i64_coord(root: &Path, name: &str, vals: &[i64], extra_attrs: &str) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        let zarray = format!(
            r#"{{"shape":[{}],"chunks":[{}],"dtype":"<i8","fill_value":0,"order":"C","filters":null,"compressor":null,"zarr_format":2}}"#,
            vals.len(),
            vals.len()
        );
        fs::write(dir.join(".zarray"), zarray).unwrap();
        fs::write(dir.join(".zattrs"), extra_attrs).unwrap();
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join("0"), bytes).unwrap();
    }

    fn build_synthetic_era5_store() -> (std::path::PathBuf, Arc<LocalStore>, AccessScope) {
        let tmp = std::env::temp_dir().join(format!(
            "zarrzuela_era5_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join(".zattrs"),
            r#"{"valid_time_stop":"2025-01-01","valid_time_stop_era5t":"2025-01-02"}"#,
        )
        .unwrap();

        // 72 hours: 2025-01-01 (final), 2025-01-02 (provisional ERA5T), 2025-01-03 (unavailable).
        let hours: Vec<i64> = (0..72).collect();
        write_i64_coord(
            &tmp,
            "time",
            &hours,
            r#"{"units":"hours since 2025-01-01 00:00:00","calendar":"proleptic_gregorian","_ARRAY_DIMENSIONS":["time"]}"#,
        );
        // Descending latitude & 0..350 longitude (step 10 deg for compact tests).
        let lats: Vec<f64> = (0..19).map(|i| 90.0 - (i as f64) * 10.0).collect();
        let lons: Vec<f64> = (0..36).map(|i| (i as f64) * 10.0).collect();
        let levels = vec![1000.0, 925.0, 850.0, 500.0];
        write_f64_coord(&tmp, "latitude", &lats, r#"{"_ARRAY_DIMENSIONS":["latitude"]}"#);
        write_f64_coord(&tmp, "longitude", &lons, r#"{"_ARRAY_DIMENSIONS":["longitude"]}"#);
        write_f64_coord(&tmp, "level", &levels, r#"{"_ARRAY_DIMENSIONS":["level"],"units":"hPa"}"#);

        let store = Arc::new(LocalStore::open(&tmp).unwrap());
        let scope = AccessScope::new(
            StoreBackend::Local,
            store.canonical_root().to_owned(),
            PrincipalScope::Public,
            BillingContext::None,
            0,
            0,
        )
        .unwrap();
        (tmp, store, scope)
    }

    fn surface_desc() -> ArrayDescriptor {
        let zarray = r#"{"shape":[72,19,36],"chunks":[1,19,36],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null,"zarr_format":2}"#;
        let zattrs = r#"{"units":"K","_ARRAY_DIMENSIONS":["time","latitude","longitude"]}"#;
        ArrayDescriptor::from_v2(ArrayPath::parse("2m_temperature").unwrap(), zarray, Some(zattrs)).unwrap()
    }

    fn pressure_desc() -> ArrayDescriptor {
        let zarray = r#"{"shape":[72,4,19,36],"chunks":[1,4,19,36],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null,"zarr_format":2}"#;
        let zattrs = r#"{"units":"K","_ARRAY_DIMENSIONS":["time","level","latitude","longitude"]}"#;
        ArrayDescriptor::from_v2(ArrayPath::parse("temperature").unwrap(), zarray, Some(zattrs)).unwrap()
    }

    #[test]
    fn two_locations_final_day_and_next_midnight_excluded() {
        let (tmp, store, scope) = build_synthetic_era5_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();
        let coords = Era5Adapter::load_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            false,
            &BTreeMap::new(),
        )
        .unwrap();

        let desc = surface_desc();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        req.time_range = Some(
            TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z").unwrap(),
        );
        req.locations = Some(vec![
            LonLat::new(105.0, 35.0).unwrap(),
            LonLat::new(120.0, 40.0).unwrap(),
        ]);

        let resolved = Era5Adapter::resolve_query(&desc, &coords, &req).unwrap();
        assert_eq!(resolved.field_kind, Era5FieldKind::Surface);
        assert_eq!(resolved.query.selection.total_rows(), 48);
        assert_eq!(resolved.query.matched_times.len(), 24);
        assert!(!resolved.query.preliminary);
        assert_eq!(resolved.query.publication_status, PublicationStatus::Published);
        assert!(resolved.preliminary_by_time.iter().all(|&p| !p));
        // Exact tie on descending lat 35.0 between 40.0 (idx 5) and 30.0 (idx 6) -> idx 5 wins.
        let locs = resolved.query.matched_locations.as_ref().unwrap();
        assert_eq!(locs[0].lat_idx, 5);
        assert_eq!(locs[0].matched_lat, 40.0);
        // Exact tie on ascending lon 105.0 between 100.0 (idx 10) and 110.0 (idx 11) -> idx 10 wins.
        assert_eq!(locs[0].lon_idx, 10);
        assert_eq!(locs[0].matched_lon, 100.0);
        assert!(!resolved.dependencies.is_empty());

        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn provisional_coverage_and_spanning_window() {
        let (tmp, store, scope) = build_synthetic_era5_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();
        let coords = Era5Adapter::load_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            false,
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = surface_desc();

        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        req.locations = Some(vec![LonLat::new(0.0, 0.0).unwrap()]);
        req.time_range = Some(
            TimeRange::parse_pair("2025-01-01T22:00:00Z", "2025-01-02T02:00:00Z").unwrap(),
        );
        assert_eq!(
            Era5Adapter::resolve_query(&desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        req.allow_preliminary = true;
        let ok = Era5Adapter::resolve_query(&desc, &coords, &req).unwrap();
        assert_eq!(ok.preliminary_by_time, vec![false, false, true, true]);
        assert!(ok.query.preliminary);
        assert_eq!(ok.query.publication_status, PublicationStatus::Provisional);

        // Beyond ERA5T limit always fails even with allow_preliminary = true.
        req.time_range = Some(
            TimeRange::parse_pair("2025-01-03T00:00:00Z", "2025-01-03T01:00:00Z").unwrap(),
        );
        assert_eq!(
            Era5Adapter::resolve_query(&desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn pressure_level_validation_and_surface_rejection() {
        let (tmp, store, scope) = build_synthetic_era5_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();
        let coords = Era5Adapter::load_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            true,
            &BTreeMap::new(),
        )
        .unwrap();

        let p_desc = pressure_desc();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:era5").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.time_range = Some(
            TimeRange::parse_pair("2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z").unwrap(),
        );
        req.bbox = Some(BBox::new(350.0, 20.0, 10.0, 40.0).unwrap());
        // Missing level on 4D pressure field -> InvalidSelection.
        assert_eq!(
            Era5Adapter::resolve_query(&p_desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
        // Nonexistent level -> InvalidSelection.
        req.level = Some(700.0);
        assert_eq!(
            Era5Adapter::resolve_query(&p_desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
        // Exact level succeeds (seam-crossing 3 lon x 3 lat x 1 hr = 9 cells).
        req.level = Some(850.0);
        let ok = Era5Adapter::resolve_query(&p_desc, &coords, &req).unwrap();
        assert_eq!(ok.field_kind, Era5FieldKind::PressureLevel);
        assert_eq!(ok.query.level, Some(850.0));
        assert_eq!(ok.query.selection.total_rows(), 9);
        assert!(ok.schema.columns().iter().any(|c| c.name == "level"));

        // Surface field rejects level.
        let s_desc = surface_desc();
        req.array_path = ArrayPath::parse("2m_temperature").unwrap();
        assert_eq!(
            Era5Adapter::resolve_query(&s_desc, &coords, &req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn index_mode_enforces_explicit_selectors_and_coverage() {
        let (tmp, store, scope) = build_synthetic_era5_store();
        let mem = MemoryPool::new(MemoryBudget::DEFAULT);
        let cancel = CancelToken::new();
        let coords = Era5Adapter::load_coordinates(
            store,
            &scope,
            &cancel,
            &mem,
            false,
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = surface_desc();

        let empty_req = ScanRequest::new(
            SourceSpec::parse(crate::products::ARCO_ERA5_URI).unwrap(),
            ArrayPath::parse("2m_temperature").unwrap(),
        );
        assert_eq!(
            Era5Adapter::resolve_query(&desc, &coords, &empty_req)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        let mut provisional_idx = empty_req.clone();
        provisional_idx
            .slices
            .insert("time".into(), SliceRange::new(24, 25).unwrap());
        provisional_idx
            .slices
            .insert("latitude".into(), SliceRange::new(0, 1).unwrap());
        provisional_idx
            .slices
            .insert("longitude".into(), SliceRange::new(0, 1).unwrap());
        assert_eq!(
            Era5Adapter::resolve_query(&desc, &coords, &provisional_idx)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );

        provisional_idx.allow_preliminary = true;
        let ok = Era5Adapter::resolve_query(&desc, &coords, &provisional_idx).unwrap();
        assert_eq!(ok.query.publication_status, PublicationStatus::Provisional);
        assert_eq!(ok.query.selection.total_rows(), 1);

        let _ = fs::remove_dir_all(tmp);
    }
}
