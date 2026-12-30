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
///
/// May hold either the full axis (starting at index 0) or a sparse subset of decoded chunks
/// covering the indices requested by an index-mode or time-range query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5TimeAxis {
    total_len: usize,
    times: Vec<DateTime<Utc>>,
    sparse: BTreeMap<u64, Vec<DateTime<Utc>>>,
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
        let total_len = times.len();
        Ok(Self {
            total_len,
            times,
            sparse: BTreeMap::new(),
        })
    }

    /// Creates a sparsely loaded time axis from validated ascending chunk slices keyed by their
    /// starting global index.
    pub fn from_sparse_chunks(
        total_len: usize,
        chunks: BTreeMap<u64, Vec<DateTime<Utc>>>,
    ) -> Result<Self, ZarrzuelaError> {
        if total_len == 0 {
            return Err(ZarrzuelaError::corrupt_data(
                "ERA5 time axis must not be empty",
            ));
        }
        let mut prev_end: Option<(u64, DateTime<Utc>)> = None;
        for (&start, vals) in &chunks {
            if vals.is_empty() {
                return Err(ZarrzuelaError::corrupt_data(
                    "ERA5 time coordinate chunk must not be empty",
                ));
            }
            for pair in vals.windows(2) {
                if pair[1] <= pair[0] {
                    return Err(ZarrzuelaError::corrupt_data(
                        "ERA5 time axis must be strictly ascending without duplicates",
                    ));
                }
            }
            let end = start
                .checked_add(vals.len() as u64)
                .ok_or_else(|| ZarrzuelaError::corrupt_data("ERA5 time index overflow"))?;
            if end > total_len as u64 {
                return Err(ZarrzuelaError::corrupt_data(
                    "ERA5 time coordinate chunk exceeds axis length",
                ));
            }
            if let Some((p_end, p_last)) = prev_end {
                if start < p_end || vals[0] <= p_last {
                    return Err(ZarrzuelaError::corrupt_data(
                        "ERA5 time axis chunks must be non-overlapping and strictly ascending",
                    ));
                }
            }
            prev_end = Some((end, *vals.last().unwrap()));
        }
        Ok(Self {
            total_len,
            times: Vec::new(),
            sparse: chunks,
        })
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
        self.total_len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    #[must_use]
    pub fn times(&self) -> &[DateTime<Utc>] {
        &self.times
    }

    pub fn time_at_index(&self, idx: u64) -> Result<DateTime<Utc>, ZarrzuelaError> {
        let i = usize::try_from(idx).map_err(|_| {
            ZarrzuelaError::invalid_selection(format!("time index {idx} out of range"))
        })?;
        if !self.times.is_empty() {
            return self.times.get(i).copied().ok_or_else(|| {
                ZarrzuelaError::invalid_selection(format!(
                    "time index {idx} out of bounds for length {}",
                    self.total_len
                ))
            });
        }
        if let Some((&start, chunk)) = self.sparse.range(..=idx).next_back() {
            let local = (idx - start) as usize;
            if let Some(&dt) = chunk.get(local) {
                return Ok(dt);
            }
        }
        Err(ZarrzuelaError::invalid_selection(format!(
            "time index {idx} out of bounds for length {}",
            self.total_len
        )))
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
        if !self.times.is_empty() {
            let s_idx = self.times.partition_point(|&t| t < start);
            let e_idx = self.times.partition_point(|&t| t < stop);
            if e_idx <= s_idx {
                return Ok((SliceRange { start: 0, stop: 0 }, Vec::new()));
            }
            let slice = SliceRange::new(s_idx as i64, e_idx as i64)?;
            return Ok((slice, self.times[s_idx..e_idx].to_vec()));
        }
        // Sparse chunks cover every index intersecting [start, stop) contiguously.
        let mut first_idx: Option<u64> = None;
        let mut last_idx_excl: u64 = 0;
        let mut matched = Vec::new();
        for (&chunk_start, vals) in &self.sparse {
            let s_local = vals.partition_point(|&t| t < start);
            let e_local = vals.partition_point(|&t| t < stop);
            if e_local > s_local {
                let g_start = chunk_start + s_local as u64;
                let g_end = chunk_start + e_local as u64;
                if first_idx.is_none() {
                    first_idx = Some(g_start);
                }
                last_idx_excl = g_end;
                matched.extend_from_slice(&vals[s_local..e_local]);
            }
        }
        let Some(s_idx) = first_idx else {
            return Ok((SliceRange { start: 0, stop: 0 }, Vec::new()));
        };
        let slice = SliceRange::new(s_idx as i64, last_idx_excl as i64)?;
        Ok((slice, matched))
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
        Self::load_coordinates_for_request(
            store,
            scope,
            cancel,
            memory,
            need_level,
            pinned_versions,
            None,
        )
    }

    /// Resolves publication limits and coordinate arrays, fetching metadata/chunks concurrently
    /// and loading only the needed `time` chunks (and skipping unused `latitude`/`longitude`/`level`
    /// axes for index-mode queries).
    pub fn load_coordinates_for_request(
        store: Arc<dyn ObjectStore>,
        scope: &AccessScope,
        cancel: &CancelToken,
        memory: &MemoryPool,
        need_level: bool,
        pinned_versions: &BTreeMap<String, VersionPin>,
        request: Option<&ScanRequest>,
    ) -> Result<Era5Coordinates, ZarrzuelaError> {
        let index_only = request.is_some_and(|r| !r.is_coordinate_mode());
        let need_spatial = !index_only;
        let load_level = need_level && !index_only;

        // Phase 1: Fetch root .zattrs plus coordinate metadata (.zarray / .zattrs) concurrently.
        let mut meta_tasks: Vec<(String, ObjectRole, bool)> = vec![
            (".zattrs".to_owned(), ObjectRole::Publication, true),
            ("time/.zarray".to_owned(), ObjectRole::Metadata, true),
            ("time/.zattrs".to_owned(), ObjectRole::Metadata, false),
        ];
        if need_spatial {
            meta_tasks.push(("latitude/.zarray".to_owned(), ObjectRole::Metadata, true));
            meta_tasks.push(("latitude/.zattrs".to_owned(), ObjectRole::Metadata, false));
            meta_tasks.push(("longitude/.zarray".to_owned(), ObjectRole::Metadata, true));
            meta_tasks.push(("longitude/.zattrs".to_owned(), ObjectRole::Metadata, false));
        }
        if load_level {
            meta_tasks.push(("level/.zarray".to_owned(), ObjectRole::Metadata, true));
            meta_tasks.push(("level/.zattrs".to_owned(), ObjectRole::Metadata, false));
        }

        let meta_results = fetch_objects_parallel(&store, scope, cancel, pinned_versions, &meta_tasks)?;
        let mut dependencies = Vec::new();
        let mut meta_by_key: BTreeMap<String, Option<Vec<u8>>> = BTreeMap::new();
        for ((key, role, required), outcome) in meta_tasks.into_iter().zip(meta_results) {
            match outcome {
                ReadOutcome::Present {
                    data,
                    version,
                    size_bytes,
                    ..
                } => {
                    dependencies.push(ManifestObject::present(&key, role, size_bytes, version)?);
                    meta_by_key.insert(key, Some(data));
                }
                ReadOutcome::Absent => {
                    if required {
                        if key == ".zattrs" {
                            return Err(ZarrzuelaError::unavailable(
                                "ERA5 store missing root .zattrs publication metadata",
                            ));
                        }
                        return Err(ZarrzuelaError::unknown_source(format!(
                            "required metadata object '{key}' not found"
                        )));
                    }
                    meta_by_key.insert(key, None);
                }
            }
        }

        let attrs_raw = String::from_utf8(
            meta_by_key
                .remove(".zattrs")
                .flatten()
                .ok_or_else(|| {
                    ZarrzuelaError::unavailable(
                        "ERA5 store missing root .zattrs publication metadata",
                    )
                })?,
        )
        .map_err(|e| ZarrzuelaError::corrupt_data(format!("ERA5 root .zattrs not UTF-8: {e}")))?;
        let limits = Era5PublicationLimits::from_root_attrs_json(&attrs_raw)?;

        let time_desc = parse_coord_descriptor("time", &mut meta_by_key)?;
        let lat_desc = if need_spatial {
            Some(parse_coord_descriptor("latitude", &mut meta_by_key)?)
        } else {
            None
        };
        let lon_desc = if need_spatial {
            Some(parse_coord_descriptor("longitude", &mut meta_by_key)?)
        } else {
            None
        };
        let lvl_desc = if load_level {
            Some(parse_coord_descriptor("level", &mut meta_by_key)?)
        } else {
            None
        };

        // Determine which `time` chunks are actually required.
        let time_chunk_indices = select_needed_time_chunks(&time_desc, request, pinned_versions)?;

        // Phase 2: Fetch required coordinate chunks concurrently (time + spatial + level).
        let mut chunk_tasks: Vec<(String, ObjectRole, bool)> = Vec::new();
        for &cid in &time_chunk_indices {
            chunk_tasks.push((
                time_desc.chunk_object_key(&[cid])?,
                ObjectRole::Coordinate,
                true,
            ));
        }
        let lat_chunk_count = lat_desc.as_ref().map_or(0, |d| d.outer_grid_shape[0]);
        if let Some(d) = &lat_desc {
            for cid in 0..lat_chunk_count {
                chunk_tasks.push((d.chunk_object_key(&[cid])?, ObjectRole::Coordinate, true));
            }
        }
        let lon_chunk_count = lon_desc.as_ref().map_or(0, |d| d.outer_grid_shape[0]);
        if let Some(d) = &lon_desc {
            for cid in 0..lon_chunk_count {
                chunk_tasks.push((d.chunk_object_key(&[cid])?, ObjectRole::Coordinate, true));
            }
        }
        let lvl_chunk_count = lvl_desc.as_ref().map_or(0, |d| d.outer_grid_shape[0]);
        if let Some(d) = &lvl_desc {
            for cid in 0..lvl_chunk_count {
                chunk_tasks.push((d.chunk_object_key(&[cid])?, ObjectRole::Coordinate, true));
            }
        }

        let mut chunk_results =
            fetch_objects_parallel(&store, scope, cancel, pinned_versions, &chunk_tasks)?
                .into_iter();
        let mut take_chunk = |key: &str| -> Result<Vec<u8>, ZarrzuelaError> {
            match chunk_results.next().expect("chunk result count matches") {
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
                    Ok(data)
                }
                ReadOutcome::Absent => Err(ZarrzuelaError::corrupt_data(format!(
                    "ERA5 coordinate chunk '{key}' is missing"
                ))),
            }
        };

        // Decode selected `time` chunks first, then spatial/level chunks from the phase-2 batch,
        // releasing the `take_chunk` borrow before any fallback fetch touches `dependencies`.
        let (step, epoch) = parse_time_desc_cf(&time_desc)?;
        let time_decoder = ZarrsDecoder::new(&time_desc)?;
        let mut sparse_time: BTreeMap<u64, Vec<DateTime<Utc>>> = BTreeMap::new();
        for &cid in &time_chunk_indices {
            let key = time_desc.chunk_object_key(&[cid])?;
            let raw = take_chunk(&key)?;
            let decoded = decode_time_chunk(&time_desc, &time_decoder, &raw, cid, step, epoch, memory)?;
            let start_idx = cid * time_desc.chunk_shape[0];
            sparse_time.insert(start_idx, decoded);
        }

        let latitude = if let Some(d) = &lat_desc {
            let vals = decode_coord_chunks(d, lat_chunk_count, memory, &mut take_chunk)?;
            CoordinateAxis::new(scalars_to_f64(&vals, "latitude")?)?
        } else {
            // Index-mode queries do not emit latitude/longitude columns or resolve spatial coords.
            CoordinateAxis::new(vec![0.0])?
        };
        let longitude = if let Some(d) = &lon_desc {
            let vals = decode_coord_chunks(d, lon_chunk_count, memory, &mut take_chunk)?;
            LongitudeAxis::new(scalars_to_f64(&vals, "longitude")?)?
        } else {
            LongitudeAxis::new(vec![0.0])?
        };
        let level = if let Some(d) = &lvl_desc {
            let vals = decode_coord_chunks(d, lvl_chunk_count, memory, &mut take_chunk)?;
            Some(CoordinateAxis::new(scalars_to_f64(&vals, "level")?)?)
        } else {
            None
        };
        drop(take_chunk);

        // For coordinate-mode `time_range` with sparse chunks, verify the bracket covers [start, stop).
        // If non-hourly or unexpected offsets mean the bracket does not enclose the range, fetch
        // any missing chunks for exact resolution.
        if let Some(req) = request
            && let Some(tr) = req.time_range
            && time_chunk_indices.len() < time_desc.outer_grid_shape[0] as usize
        {
            let total_chunks = time_desc.outer_grid_shape[0];
            let need_more = !sparse_chunks_cover_time_range(&sparse_time, &time_desc, tr.start, tr.stop);
            if need_more {
                let mut extra_cids: Vec<u64> = Vec::new();
                for cid in 0..total_chunks {
                    let start_idx = cid * time_desc.chunk_shape[0];
                    if !sparse_time.contains_key(&start_idx) {
                        extra_cids.push(cid);
                    }
                }
                let extra_tasks: Vec<(String, ObjectRole, bool)> = extra_cids
                    .iter()
                    .map(|&cid| {
                        Ok((
                            time_desc.chunk_object_key(&[cid])?,
                            ObjectRole::Coordinate,
                            true,
                        ))
                    })
                    .collect::<Result<Vec<_>, ZarrzuelaError>>()?;
                let extra_res =
                    fetch_objects_parallel(&store, scope, cancel, pinned_versions, &extra_tasks)?;
                for ((&cid, (key, _, _)), outcome) in
                    extra_cids.iter().zip(extra_tasks.iter()).zip(extra_res)
                {
                    let raw = match outcome {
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
                            data
                        }
                        ReadOutcome::Absent => {
                            return Err(ZarrzuelaError::corrupt_data(format!(
                                "ERA5 coordinate chunk '{key}' is missing"
                            )));
                        }
                    };
                    let decoded =
                        decode_time_chunk(&time_desc, &time_decoder, &raw, cid, step, epoch, memory)?;
                    sparse_time.insert(cid * time_desc.chunk_shape[0], decoded);
                }
            }
        }

        let total_time_len = usize::try_from(time_desc.shape[0])
            .map_err(|_| ZarrzuelaError::corrupt_data("coordinate array length overflow"))?;
        let time = if sparse_time.len() == time_desc.outer_grid_shape[0] as usize {
            let mut all_times = Vec::with_capacity(total_time_len);
            for (_, mut vals) in sparse_time {
                all_times.append(&mut vals);
            }
            Era5TimeAxis::new(all_times)?
        } else {
            Era5TimeAxis::from_sparse_chunks(total_time_len, sparse_time)?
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

fn fetch_objects_parallel(
    store: &Arc<dyn ObjectStore>,
    scope: &AccessScope,
    cancel: &CancelToken,
    pinned_versions: &BTreeMap<String, VersionPin>,
    tasks: &[(String, ObjectRole, bool)],
) -> Result<Vec<ReadOutcome<Vec<u8>>>, ZarrzuelaError> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    if tasks.len() == 1 || store.backend() != crate::store::identity::StoreBackend::Gcs {
        let mut out = Vec::with_capacity(tasks.len());
        for (key, role, _) in tasks {
            let pin = pinned_versions.get(key).cloned().unwrap_or(VersionPin::Any);
            let req = ReadRequest {
                scope: scope.clone(),
                key: key.clone(),
                role: *role,
                pin,
                cancel: cancel.clone(),
            };
            out.push(store.get_object(&req)?);
        }
        return Ok(out);
    }

    let worker_count = tasks.len().min(8);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<Option<Result<ReadOutcome<Vec<u8>>, ZarrzuelaError>>>> =
        std::sync::Mutex::new((0..tasks.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..worker_count {
            s.spawn(|| {
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    if i >= tasks.len() {
                        break;
                    }
                    let (key, role, _) = &tasks[i];
                    let pin = pinned_versions.get(key).cloned().unwrap_or(VersionPin::Any);
                    let req = ReadRequest {
                        scope: scope.clone(),
                        key: key.clone(),
                        role: *role,
                        pin,
                        cancel: cancel.clone(),
                    };
                    let res = store.get_object(&req);
                    let mut guard = results
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard[i] = Some(res);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(tasks.len());
    let mut guard = results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for slot in guard.drain(..) {
        out.push(slot.expect("every parallel fetch task produced a result")?);
    }
    Ok(out)
}

fn parse_coord_descriptor(
    name: &str,
    meta_by_key: &mut BTreeMap<String, Option<Vec<u8>>>,
) -> Result<ArrayDescriptor, ZarrzuelaError> {
    let zarray_key = format!("{name}/.zarray");
    let zattrs_key = format!("{name}/.zattrs");
    let zarray_bytes = meta_by_key
        .remove(&zarray_key)
        .flatten()
        .ok_or_else(|| {
            ZarrzuelaError::unknown_source(format!("required metadata object '{zarray_key}' not found"))
        })?;
    let zarray_json = String::from_utf8(zarray_bytes)
        .map_err(|e| ZarrzuelaError::corrupt_data(format!("{zarray_key} not UTF-8: {e}")))?;
    let zattrs_json = match meta_by_key.remove(&zattrs_key).flatten() {
        Some(bytes) => Some(
            String::from_utf8(bytes)
                .map_err(|e| ZarrzuelaError::corrupt_data(format!("coordinate .zattrs not UTF-8: {e}")))?,
        ),
        None => None,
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
    Ok(desc)
}

fn select_needed_time_chunks(
    time_desc: &ArrayDescriptor,
    request: Option<&ScanRequest>,
    pinned_versions: &BTreeMap<String, VersionPin>,
) -> Result<Vec<u64>, ZarrzuelaError> {
    let total_chunks = time_desc.outer_grid_shape[0];
    if total_chunks <= 1 {
        return Ok((0..total_chunks).collect());
    }
    // If a replay manifest is active, only fetch the time chunks explicitly pinned by it
    // (never probe unpinned chunks).
    if !pinned_versions.is_empty() {
        let mut pinned_cids = Vec::new();
        for cid in 0..total_chunks {
            let key = time_desc.chunk_object_key(&[cid])?;
            if pinned_versions.contains_key(&key) {
                pinned_cids.push(cid);
            }
        }
        if !pinned_cids.is_empty() {
            return Ok(pinned_cids);
        }
    }

    let Some(req) = request else {
        return Ok((0..total_chunks).collect());
    };
    let chunk_len = time_desc.chunk_shape[0].max(1);
    let shape_len = time_desc.shape[0];

    if !req.is_coordinate_mode() {
        let mut cids = std::collections::BTreeSet::new();
        if let Some(time_slice) = req.slices.get("time") {
            let s = time_slice.start.max(0) as u64;
            let e = (time_slice.stop.max(0) as u64).min(shape_len);
            if e > s {
                let first_c = s / chunk_len;
                let last_c = (e - 1) / chunk_len;
                for cid in first_c..=last_c.min(total_chunks - 1) {
                    cids.insert(cid);
                }
            }
        } else if let Some(ps) = &req.point_selection
            && let Some(pos) = ps.axes.iter().position(|a| a == "time")
        {
            for tuple in &ps.points {
                if let Ok(idx) = u64::try_from(tuple[pos])
                    && idx < shape_len
                {
                    cids.insert((idx / chunk_len).min(total_chunks - 1));
                }
            }
        }
        if !cids.is_empty() {
            return Ok(cids.into_iter().collect());
        }
        return Ok((0..total_chunks).collect());
    }

    // Coordinate mode: estimate the exact chunk bracket for hourly CF units since epoch
    // (1 hour/index; handles both offset=0 stores and ARCO ERA5 starting at 1940-01-01).
    if let Some(tr) = req.time_range
        && let Ok((CfTimeStep::Hours, epoch)) = parse_time_desc_cf(time_desc)
    {
        let mut cids = std::collections::BTreeSet::new();
        let h_start = (tr.start - epoch).num_hours();
        let h_stop = (tr.stop - epoch).num_hours();
        // If shape spans ~1900-2050 (>1.1M hours) with 1900-01-01 epoch, offset=index directly;
        // otherwise also check 1940-01-01 start offset (350,640 hours after 1900-01-01).
        let bases: &[i64] = if epoch.timestamp() == -2_208_988_800 && shape_len > 1_100_000 {
            &[0_i64]
        } else {
            &[0_i64, 350_640_i64]
        };
        for &base in bases {
            let est_s = (h_start - base).max(0) as u64;
            let est_e = (h_stop - base).max(0) as u64;
            if est_s < shape_len {
                let first_c = est_s / chunk_len;
                let last_c = (est_e.min(shape_len.saturating_sub(1)) / chunk_len).min(total_chunks - 1);
                for cid in first_c..=last_c {
                    cids.insert(cid);
                }
            }
        }
        if !cids.is_empty() && cids.len() < total_chunks as usize {
            return Ok(cids.into_iter().collect());
        }
    }

    Ok((0..total_chunks).collect())
}

fn sparse_chunks_cover_time_range(
    sparse: &BTreeMap<u64, Vec<DateTime<Utc>>>,
    time_desc: &ArrayDescriptor,
    start: DateTime<Utc>,
    stop: DateTime<Utc>,
) -> bool {
    if sparse.is_empty() {
        return false;
    }
    let chunk_len = time_desc.chunk_shape[0].max(1);
    let shape_len = time_desc.shape[0];
    // Find chunks containing `start` and `stop`, and require every chunk between them is loaded.
    let mut start_chunk_covered = false;
    let mut stop_chunk_covered = false;
    let mut min_needed: Option<u64> = None;
    let mut max_needed: Option<u64> = None;

    for (&c_start, vals) in sparse {
        let Some(&first_t) = vals.first() else { continue };
        let Some(&last_t) = vals.last() else { continue };
        let c_end = c_start + vals.len() as u64;
        if (first_t <= start || c_start == 0) && (last_t >= start || c_end == shape_len) {
            start_chunk_covered = true;
            min_needed = Some(min_needed.map_or(c_start, |m| m.min(c_start)));
        }
        if (first_t <= stop || c_start == 0) && (last_t >= stop || c_end == shape_len) {
            stop_chunk_covered = true;
            max_needed = Some(max_needed.map_or(c_start, |m| m.max(c_start)));
        }
    }
    if !(start_chunk_covered && stop_chunk_covered) {
        return false;
    }
    let (Some(lo), Some(hi)) = (min_needed, max_needed) else {
        return false;
    };
    let mut cur = lo;
    while cur <= hi {
        if !sparse.contains_key(&cur) {
            return false;
        }
        cur = cur.saturating_add(chunk_len);
    }
    true
}

fn parse_time_desc_cf(desc: &ArrayDescriptor) -> Result<(CfTimeStep, DateTime<Utc>), ZarrzuelaError> {
    if desc.dtype == DType::Float32 || desc.dtype == DType::Float64 {
        return Err(ZarrzuelaError::unsupported_layout(
            "floating ERA5 time coordinates are unsupported",
        ));
    }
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
    validate_cf_calendar(calendar)?;
    parse_cf_time_units(units)
}

fn decode_time_chunk(
    desc: &ArrayDescriptor,
    decoder: &ZarrsDecoder,
    raw: &[u8],
    chunk_idx: u64,
    step: CfTimeStep,
    epoch: DateTime<Utc>,
    memory: &MemoryPool,
) -> Result<Vec<DateTime<Utc>>, ZarrzuelaError> {
    let unit = decoder.decode_full_chunk(desc, raw, memory)?;
    let ext = desc.clipped_outer_extent(&[chunk_idx])?[0];
    let mut times = Vec::with_capacity(ext.valid_len as usize);
    for local_i in 0..ext.valid_len {
        let s = extract_value(&unit, desc, &[local_i])?;
        let offset = match s {
            TypedScalar::Int8(x) => i64::from(x),
            TypedScalar::Int16(x) => i64::from(x),
            TypedScalar::Int32(x) => i64::from(x),
            TypedScalar::Int64(x) => x,
            TypedScalar::UInt8(x) => i64::from(x),
            TypedScalar::UInt16(x) => i64::from(x),
            TypedScalar::UInt32(x) => i64::from(x),
            TypedScalar::UInt64(x) => i64::try_from(x)
                .map_err(|_| ZarrzuelaError::corrupt_data("time offset exceeds i64"))?,
            _ => {
                return Err(ZarrzuelaError::unsupported_layout(format!(
                    "unsupported ERA5 time coordinate dtype {:?}",
                    desc.dtype
                )));
            }
        };
        times.push(add_cf_offset(epoch, step, offset)?);
    }
    Ok(times)
}

fn decode_coord_chunks(
    desc: &ArrayDescriptor,
    chunk_count: u64,
    memory: &MemoryPool,
    take_chunk: &mut impl FnMut(&str) -> Result<Vec<u8>, ZarrzuelaError>,
) -> Result<Vec<TypedScalar>, ZarrzuelaError> {
    let total = usize::try_from(desc.shape[0])
        .map_err(|_| ZarrzuelaError::corrupt_data("coordinate array length overflow"))?;
    let mut values = Vec::with_capacity(total);
    let decoder = ZarrsDecoder::new(desc)?;
    for cid in 0..chunk_count {
        let key = desc.chunk_object_key(&[cid])?;
        let raw = take_chunk(&key)?;
        let unit = decoder.decode_full_chunk(desc, &raw, memory)?;
        let ext = desc.clipped_outer_extent(&[cid])?[0];
        for local_i in 0..ext.valid_len {
            values.push(extract_value(&unit, desc, &[local_i])?);
        }
    }
    Ok(values)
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
