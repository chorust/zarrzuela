//! Lazy index-selection compiler mapping slices and ordered point tuples to unique decode units.

use std::collections::{BTreeMap, BTreeSet};

use crate::layout::ArrayDescriptor;
use crate::model::{PointSelection, ScanRequest, SliceRange, ZarrzuelaError};

/// One sorted, non-overlapping half-open index interval `[start, stop)` along a single axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisIntervalSet {
    intervals: Vec<SliceRange>,
    total_len: u64,
}

impl AxisIntervalSet {
    /// Builds a single-interval set validated against `axis_len`.
    pub fn from_slice(range: SliceRange, axis_len: u64) -> Result<Self, ZarrzuelaError> {
        Self::from_slices(vec![range], axis_len)
    }

    /// Builds a normalized (sorted, coalesced) interval set validated against `axis_len`.
    /// Adjacent or overlapping intervals are merged so each coordinate is visited at most once.
    pub fn from_slices(
        mut ranges: Vec<SliceRange>,
        axis_len: u64,
    ) -> Result<Self, ZarrzuelaError> {
        let mut non_empty = Vec::with_capacity(ranges.len());
        for range in ranges.drain(..) {
            SliceRange::new(range.start, range.stop)?;
            let stop_u = range.stop as u64;
            if stop_u > axis_len {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "slice [{}, {}) exceeds axis length {axis_len}",
                    range.start, range.stop
                )));
            }
            if !range.is_empty() {
                non_empty.push(range);
            }
        }
        non_empty.sort_by_key(|r| (r.start, r.stop));

        let mut merged: Vec<SliceRange> = Vec::with_capacity(non_empty.len());
        for r in non_empty {
            if let Some(last) = merged.last_mut()
                && r.start <= last.stop
            {
                if r.stop > last.stop {
                    last.stop = r.stop;
                }
            } else {
                merged.push(r);
            }
        }

        let mut total_len = 0u64;
        for r in &merged {
            total_len = total_len
                .checked_add(r.len())
                .ok_or_else(|| ZarrzuelaError::invalid_selection("slice length overflow"))?;
        }

        Ok(Self {
            intervals: merged,
            total_len,
        })
    }

    /// Returns the full axis interval `[0, axis_len)`.
    #[must_use]
    pub fn full(axis_len: u64) -> Self {
        if axis_len == 0 {
            Self {
                intervals: Vec::new(),
                total_len: 0,
            }
        } else {
            Self {
                intervals: vec![SliceRange {
                    start: 0,
                    stop: axis_len as i64,
                }],
                total_len: axis_len,
            }
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    #[must_use]
    pub fn total_len(&self) -> u64 {
        self.total_len
    }

    #[must_use]
    pub fn intervals(&self) -> &[SliceRange] {
        &self.intervals
    }

    /// Counts distinct decode units touched along this axis in O(intervals) time.
    #[must_use]
    pub fn touched_unit_count(&self, unit_len: u64) -> u64 {
        debug_assert!(unit_len > 0);
        let mut count = 0u64;
        let mut last_unit: Option<u64> = None;
        for r in &self.intervals {
            let first = (r.start as u64) / unit_len;
            let last = (r.stop as u64 - 1) / unit_len;
            let effective_first = match last_unit {
                Some(prev) if prev >= first => prev + 1,
                _ => first,
            };
            if effective_first <= last {
                count = count.saturating_add(last - effective_first + 1);
                last_unit = Some(last);
            }
        }
        count
    }

    /// Returns a lazy iterator over clipped unit spans along this axis.
    #[must_use]
    pub fn iter_unit_spans(&self, unit_len: u64) -> UnitSpanIter<'_> {
        UnitSpanIter {
            intervals: &self.intervals,
            unit_len,
            interval_idx: 0,
            cur_unit: 0,
            started_interval: false,
        }
    }
}

/// One clipped local interval inside a decode unit along one slice axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalRange {
    pub global_start: u64,
    pub local_start: u64,
    pub local_stop: u64,
}

impl LocalRange {
    #[must_use]
    pub const fn len(self) -> u64 {
        self.local_stop - self.local_start
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.local_start == self.local_stop
    }
}

/// All clipped intervals falling within one decode unit along one slice axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitAxisSpan {
    pub unit_idx: u64,
    pub ranges: Vec<LocalRange>,
}

impl UnitAxisSpan {
    #[must_use]
    pub fn len(&self) -> u64 {
        self.ranges.iter().map(|r| r.len()).sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty() || self.ranges.iter().all(|r| r.is_empty())
    }

    /// Convenience accessor for the first range's `local_start` (single-range spans).
    #[must_use]
    pub fn local_start(&self) -> u64 {
        self.ranges[0].local_start
    }

    /// Convenience accessor for the first range's `local_stop` (single-range spans).
    #[must_use]
    pub fn local_stop(&self) -> u64 {
        self.ranges[0].local_stop
    }
}

/// Lazy iterator yielding one `UnitAxisSpan` per distinct touched decode unit.
/// Coalesces multiple disjoint intervals that fall within the same unit so each
/// decode unit is visited exactly once.
#[derive(Debug, Clone)]
pub struct UnitSpanIter<'a> {
    intervals: &'a [SliceRange],
    unit_len: u64,
    interval_idx: usize,
    cur_unit: u64,
    started_interval: bool,
}

impl Iterator for UnitSpanIter<'_> {
    type Item = UnitAxisSpan;

    fn next(&mut self) -> Option<Self::Item> {
        // Find the next unit index across remaining intervals.
        let mut target_unit: Option<u64> = None;
        let mut ranges = Vec::new();

        while self.interval_idx < self.intervals.len() {
            let r = self.intervals[self.interval_idx];
            let r_start = r.start as u64;
            let r_stop = r.stop as u64;
            if !self.started_interval {
                self.cur_unit = r_start / self.unit_len;
                self.started_interval = true;
            }
            let unit_base = self.cur_unit * self.unit_len;
            if unit_base >= r_stop {
                self.interval_idx += 1;
                self.started_interval = false;
                continue;
            }
            match target_unit {
                None => target_unit = Some(self.cur_unit),
                Some(u) if self.cur_unit != u => break,
                Some(_) => {}
            }
            let global_start = r_start.max(unit_base);
            let global_stop = r_stop.min(unit_base + self.unit_len);
            ranges.push(LocalRange {
                global_start,
                local_start: global_start - unit_base,
                local_stop: global_stop - unit_base,
            });
            if global_stop < r_stop {
                self.cur_unit += 1;
                break;
            }
            self.interval_idx += 1;
            self.started_interval = false;
        }

        target_unit.map(|unit_idx| UnitAxisSpan { unit_idx, ranges })
    }
}

/// Grouped point consumer entry referencing coordinates stored in the selection's flat arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointEntry {
    pub point_id: i64,
    coords_offset: usize,
}

/// Group of requested point tuples sharing the same decode-unit coordinates along `point_axes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointGroup {
    pub outer_coords: Vec<u64>,
    pub inner_coords: Option<Vec<u64>>,
    pub entries: Vec<PointEntry>,
}

/// Expanded point consumer returned by convenience helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointConsumer {
    pub point_id: i64,
    pub local_coords: Vec<u64>,
    pub global_coords: Vec<u64>,
}

/// Canonical identifier for one unique decode unit (chunk or sharded inner chunk).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecodeUnitKey {
    pub outer_chunk_coords: Vec<u64>,
    pub inner_chunk_coords: Option<Vec<u64>>,
}

/// Clipped slice extent(s) on a single axis inside a scheduled decode unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAxisSpan {
    pub axis_idx: usize,
    pub ranges: Vec<LocalRange>,
}

impl LocalAxisSpan {
    #[must_use]
    pub fn len(&self) -> u64 {
        self.ranges.iter().map(|r| r.len()).sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty() || self.ranges.iter().all(|r| r.is_empty())
    }
}

/// One scheduled decode unit paired with its slice spans and optional point-group reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeUnitPlan {
    pub key: DecodeUnitKey,
    pub slice_spans: Vec<LocalAxisSpan>,
    pub point_group_idx: Option<usize>,
    pub row_count: u128,
}

/// Compiled, validated index selection that drives lazy decode-unit scheduling.
#[derive(Debug, Clone)]
pub struct CompiledSelection {
    axis_names: Vec<String>,
    shape: Vec<u64>,
    decode_unit_shape: Vec<u64>,
    inner_grid_shape: Option<Vec<u64>>,
    slice_axes: Vec<usize>,
    slice_intervals: Vec<AxisIntervalSet>,
    point_axes: Vec<usize>,
    point_groups: Vec<PointGroup>,
    point_local_coords: Vec<u64>,
    point_global_coords: Vec<u64>,
    slice_row_count: u128,
    point_row_count: u128,
    total_rows: u128,
    total_decode_units: u128,
    estimated_memory_bytes: u64,
}

impl CompiledSelection {
    /// Compiles index selectors from a validated `ScanRequest`.
    pub fn from_request(
        desc: &ArrayDescriptor,
        req: &ScanRequest,
        allow_unbounded_full_array: bool,
    ) -> Result<Self, ZarrzuelaError> {
        Self::compile(
            desc,
            &req.slices,
            req.point_selection.as_ref(),
            allow_unbounded_full_array,
        )
    }

    /// Compiles single-interval slices and an optional paired point selection.
    pub fn compile(
        desc: &ArrayDescriptor,
        slices: &BTreeMap<String, SliceRange>,
        point_selection: Option<&PointSelection>,
        allow_unbounded_full_array: bool,
    ) -> Result<Self, ZarrzuelaError> {
        let mut multi: BTreeMap<String, Vec<SliceRange>> = BTreeMap::new();
        for (k, &v) in slices {
            multi.insert(k.clone(), vec![v]);
        }
        Self::compile_multi_slices(desc, &multi, point_selection, allow_unbounded_full_array)
    }

    /// Compiles multi-interval slices (e.g., seam-crossing wrapped windows) and optional points.
    pub fn compile_multi_slices(
        desc: &ArrayDescriptor,
        multi_slices: &BTreeMap<String, Vec<SliceRange>>,
        point_selection: Option<&PointSelection>,
        allow_unbounded_full_array: bool,
    ) -> Result<Self, ZarrzuelaError> {
        let rank = desc.rank();
        let inner_grid_shape = desc.sharding().map(|s| s.inner_grid_shape.clone());
        let has_any_selector = !multi_slices.is_empty() || point_selection.is_some();

        let mut assigned_axes = BTreeSet::new();
        let mut slice_map: BTreeMap<usize, AxisIntervalSet> = BTreeMap::new();
        let mut point_axes: Vec<usize> = Vec::new();
        let mut point_groups: Vec<PointGroup> = Vec::new();
        let mut point_local_coords: Vec<u64> = Vec::new();
        let mut point_global_coords: Vec<u64> = Vec::new();
        let mut point_row_count: u128 = 1;

        if !has_any_selector {
            if !allow_unbounded_full_array {
                return Err(ZarrzuelaError::invalid_selection(
                    "explicit selection required for this source",
                ));
            }
            for (i, &axis_len) in desc.shape.iter().enumerate().take(rank) {
                slice_map.insert(i, AxisIntervalSet::full(axis_len));
            }
        } else {
            for (axis_name, ranges) in multi_slices {
                let axis_idx = desc.axis_index(axis_name).ok_or_else(|| {
                    ZarrzuelaError::invalid_selection(format!(
                        "unknown slice axis '{axis_name}'"
                    ))
                })?;
                if !assigned_axes.insert(axis_idx) {
                    return Err(ZarrzuelaError::invalid_selection(format!(
                        "axis '{axis_name}' assigned more than once"
                    )));
                }
                let interval_set = AxisIntervalSet::from_slices(ranges.clone(), desc.shape[axis_idx])?;
                slice_map.insert(axis_idx, interval_set);
            }

            if let Some(ps) = point_selection {
                PointSelection::new(ps.axes.clone(), ps.points.clone())?;
                for axis_name in &ps.axes {
                    let axis_idx = desc.axis_index(axis_name).ok_or_else(|| {
                        ZarrzuelaError::invalid_selection(format!(
                            "unknown point axis '{axis_name}'"
                        ))
                    })?;
                    if !assigned_axes.insert(axis_idx) {
                        return Err(ZarrzuelaError::invalid_selection(format!(
                            "axis '{axis_name}' assigned in both slices and point_axes"
                        )));
                    }
                    point_axes.push(axis_idx);
                }

                // Validate all point coordinates up front, even if another slice is empty.
                for (pt_idx, tuple) in ps.points.iter().enumerate() {
                    for (col, &coord) in tuple.iter().enumerate() {
                        if coord < 0 {
                            return Err(ZarrzuelaError::invalid_selection(format!(
                                "point {pt_idx} has negative coordinate {coord}"
                            )));
                        }
                        let axis_idx = point_axes[col];
                        if (coord as u64) >= desc.shape[axis_idx] {
                            return Err(ZarrzuelaError::invalid_selection(format!(
                                "point {pt_idx} coordinate {coord} out of bounds for axis '{}' (length {})",
                                desc.axes[axis_idx].name, desc.shape[axis_idx]
                            )));
                        }
                    }
                }

                point_row_count = ps.points.len() as u128;

                // Only group points if the selection isn't empty on any slice axis.
                let any_slice_empty = slice_map.values().any(AxisIntervalSet::is_empty);
                if !ps.points.is_empty() && !any_slice_empty {
                    let p_rank = point_axes.len();
                    let mut grouped: BTreeMap<Vec<u64>, Vec<PointEntry>> = BTreeMap::new();
                    point_local_coords.reserve(
                        ps.points.len().saturating_mul(p_rank),
                    );
                    point_global_coords.reserve(
                        ps.points.len().saturating_mul(p_rank),
                    );

                    for (point_id, tuple) in ps.points.iter().enumerate() {
                        let mut unit_coords = Vec::with_capacity(p_rank);
                        let coords_offset = point_global_coords.len();
                        for (col, &coord) in tuple.iter().enumerate() {
                            let axis_idx = point_axes[col];
                            let g = coord as u64;
                            let unit_len = desc.decode_unit_shape[axis_idx];
                            unit_coords.push(g / unit_len);
                            point_global_coords.push(g);
                            point_local_coords.push(g % unit_len);
                        }
                        let entry = PointEntry {
                            point_id: point_id as i64,
                            coords_offset,
                        };
                        grouped.entry(unit_coords).or_default().push(entry);
                    }

                    point_groups.reserve(grouped.len());
                    for (unit_coords, entries) in grouped {
                        let (outer_coords, inner_coords) =
                            split_outer_inner(&unit_coords, &point_axes, inner_grid_shape.as_deref());
                        point_groups.push(PointGroup {
                            outer_coords,
                            inner_coords,
                            entries,
                        });
                    }
                }
            }

            if assigned_axes.len() != rank {
                let missing: Vec<&str> = desc
                    .axes
                    .iter()
                    .filter(|a| !assigned_axes.contains(&a.index))
                    .map(|a| a.name.as_str())
                    .collect();
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "incomplete axis coverage; missing axes: {}",
                    missing.join(", ")
                )));
            }
        }

        let slice_axes: Vec<usize> = slice_map.keys().copied().collect();
        let slice_intervals: Vec<AxisIntervalSet> = slice_map.into_values().collect();

        let mut slice_row_count: u128 = 1;
        for interval in &slice_intervals {
            slice_row_count = slice_row_count
                .checked_mul(u128::from(interval.total_len()))
                .ok_or_else(|| ZarrzuelaError::invalid_selection("selection row count overflow"))?;
        }

        let total_rows = slice_row_count
            .checked_mul(point_row_count)
            .ok_or_else(|| ZarrzuelaError::invalid_selection("selection row count overflow"))?;

        let total_decode_units = if total_rows == 0 {
            0
        } else {
            let mut slice_units: u128 = 1;
            for (&axis_idx, interval) in slice_axes.iter().zip(slice_intervals.iter()) {
                let u = interval.touched_unit_count(desc.decode_unit_shape[axis_idx]);
                slice_units = slice_units
                    .checked_mul(u128::from(u))
                    .ok_or_else(|| {
                        ZarrzuelaError::invalid_selection("decode unit count overflow")
                    })?;
            }
            let pt_units = if point_axes.is_empty() {
                1u128
            } else {
                point_groups.len() as u128
            };
            slice_units
                .checked_mul(pt_units)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("decode unit count overflow"))?
        };

        let estimated_memory_bytes = estimate_memory(
            &desc.axes.iter().map(|a| a.name.clone()).collect::<Vec<_>>(),
            &slice_intervals,
            &point_groups,
            point_local_coords.len(),
            point_global_coords.len(),
        )?;

        Ok(Self {
            axis_names: desc.axes.iter().map(|a| a.name.clone()).collect(),
            shape: desc.shape.clone(),
            decode_unit_shape: desc.decode_unit_shape.clone(),
            inner_grid_shape,
            slice_axes,
            slice_intervals,
            point_axes,
            point_groups,
            point_local_coords,
            point_global_coords,
            slice_row_count,
            point_row_count,
            total_rows,
            total_decode_units,
            estimated_memory_bytes,
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_rows == 0
    }

    #[must_use]
    pub fn total_rows(&self) -> u128 {
        self.total_rows
    }

    #[must_use]
    pub fn total_decode_units(&self) -> u128 {
        self.total_decode_units
    }

    #[must_use]
    pub fn estimated_memory_bytes(&self) -> u64 {
        self.estimated_memory_bytes
    }

    #[must_use]
    pub fn has_point_selection(&self) -> bool {
        !self.point_axes.is_empty()
    }

    #[must_use]
    pub fn slice_axes(&self) -> &[usize] {
        &self.slice_axes
    }

    #[must_use]
    pub fn point_axes(&self) -> &[usize] {
        &self.point_axes
    }

    #[must_use]
    pub fn point_group_count(&self) -> usize {
        self.point_groups.len()
    }

    #[must_use]
    pub fn point_group(&self, idx: usize) -> &PointGroup {
        &self.point_groups[idx]
    }

    #[must_use]
    pub fn point_row_count(&self) -> u128 {
        self.point_row_count
    }

    #[must_use]
    pub fn slice_row_count(&self) -> u128 {
        self.slice_row_count
    }

    #[must_use]
    pub fn axis_names(&self) -> &[String] {
        &self.axis_names
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Returns the unit-local coordinates along `point_axes` for one `PointEntry`.
    #[must_use]
    pub fn entry_local_coords(&self, entry: &PointEntry) -> &[u64] {
        let len = self.point_axes.len();
        &self.point_local_coords[entry.coords_offset..entry.coords_offset + len]
    }

    /// Returns the global coordinates along `point_axes` for one `PointEntry`.
    #[must_use]
    pub fn entry_global_coords(&self, entry: &PointEntry) -> &[u64] {
        let len = self.point_axes.len();
        &self.point_global_coords[entry.coords_offset..entry.coords_offset + len]
    }

    /// Expands the point consumers attached to `unit` into owned `PointConsumer` records.
    #[must_use]
    pub fn expand_unit_consumers(&self, unit: &DecodeUnitPlan) -> Vec<PointConsumer> {
        let Some(group_idx) = unit.point_group_idx else {
            return Vec::new();
        };
        let group = &self.point_groups[group_idx];
        group
            .entries
            .iter()
            .map(|e| PointConsumer {
                point_id: e.point_id,
                local_coords: self.entry_local_coords(e).to_vec(),
                global_coords: self.entry_global_coords(e).to_vec(),
            })
            .collect()
    }

    /// Returns a lazy O(rank)-memory iterator over scheduled decode-unit plans.
    #[must_use]
    pub fn iter_decode_units(&self) -> DecodeUnitIter<'_> {
        if self.is_empty() {
            return DecodeUnitIter {
                selection: self,
                done: true,
                slice_iters: Vec::new(),
                current_spans: Vec::new(),
                point_group_idx: 0,
            };
        }

        let mut slice_iters = Vec::with_capacity(self.slice_axes.len());
        let mut current_spans = Vec::with_capacity(self.slice_axes.len());
        for (&axis_idx, interval) in self.slice_axes.iter().zip(self.slice_intervals.iter()) {
            let mut it = interval.iter_unit_spans(self.decode_unit_shape[axis_idx]);
            let first = it.next().expect("non-empty selection must yield a span");
            slice_iters.push(it);
            current_spans.push(first);
        }

        DecodeUnitIter {
            selection: self,
            done: false,
            slice_iters,
            current_spans,
            point_group_idx: 0,
        }
    }
}

/// Lazy odometer iterator yielding `DecodeUnitPlan` items without materializing the full grid.
pub struct DecodeUnitIter<'a> {
    selection: &'a CompiledSelection,
    done: bool,
    slice_iters: Vec<UnitSpanIter<'a>>,
    current_spans: Vec<UnitAxisSpan>,
    point_group_idx: usize,
}

impl Iterator for DecodeUnitIter<'_> {
    type Item = DecodeUnitPlan;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let sel = self.selection;
        let rank = sel.shape.len();
        let mut outer_chunk_coords = vec![0u64; rank];
        let mut inner_chunk_coords = sel.inner_grid_shape.as_ref().map(|_| vec![0u64; rank]);
        let mut slice_spans = Vec::with_capacity(sel.slice_axes.len());
        let mut slice_cells: u128 = 1;

        for (i, &axis_idx) in sel.slice_axes.iter().enumerate() {
            let span = &self.current_spans[i];
            if let Some(inner_grid) = &sel.inner_grid_shape {
                outer_chunk_coords[axis_idx] = span.unit_idx / inner_grid[axis_idx];
                if let Some(inner_vec) = &mut inner_chunk_coords {
                    inner_vec[axis_idx] = span.unit_idx % inner_grid[axis_idx];
                }
            } else {
                outer_chunk_coords[axis_idx] = span.unit_idx;
            }
            slice_spans.push(LocalAxisSpan {
                axis_idx,
                ranges: span.ranges.clone(),
            });
            slice_cells *= u128::from(span.len());
        }

        let (point_group_idx, row_count) = if sel.has_point_selection() {
            let grp = &sel.point_groups[self.point_group_idx];
            for (i, &axis_idx) in sel.point_axes.iter().enumerate() {
                outer_chunk_coords[axis_idx] = grp.outer_coords[i];
                if let (Some(inner_vec), Some(grp_inner)) =
                    (&mut inner_chunk_coords, &grp.inner_coords)
                {
                    inner_vec[axis_idx] = grp_inner[i];
                }
            }
            (
                Some(self.point_group_idx),
                slice_cells * (grp.entries.len() as u128),
            )
        } else {
            (None, slice_cells)
        };

        let plan = DecodeUnitPlan {
            key: DecodeUnitKey {
                outer_chunk_coords,
                inner_chunk_coords,
            },
            slice_spans,
            point_group_idx,
            row_count,
        };

        // Advance odometer: point groups vary fastest, then slice axes right-to-left.
        if sel.has_point_selection() && self.point_group_idx + 1 < sel.point_groups.len() {
            self.point_group_idx += 1;
        } else {
            self.point_group_idx = 0;
            let mut advanced = false;
            for i in (0..self.slice_iters.len()).rev() {
                if let Some(next_span) = self.slice_iters[i].next() {
                    self.current_spans[i] = next_span;
                    advanced = true;
                    break;
                }
                let axis_idx = sel.slice_axes[i];
                let mut reset_it = sel.slice_intervals[i]
                    .iter_unit_spans(sel.decode_unit_shape[axis_idx]);
                self.current_spans[i] = reset_it
                    .next()
                    .expect("non-empty selection interval must reset cleanly");
                self.slice_iters[i] = reset_it;
            }
            if !advanced {
                self.done = true;
            }
        }

        Some(plan)
    }
}

fn split_outer_inner(
    unit_coords: &[u64],
    point_axes: &[usize],
    inner_grid_shape: Option<&[u64]>,
) -> (Vec<u64>, Option<Vec<u64>>) {
    let Some(inner_grid) = inner_grid_shape else {
        return (unit_coords.to_vec(), None);
    };
    let mut outer = Vec::with_capacity(unit_coords.len());
    let mut inner = Vec::with_capacity(unit_coords.len());
    for (i, &u) in unit_coords.iter().enumerate() {
        let g = inner_grid[point_axes[i]];
        outer.push(u / g);
        inner.push(u % g);
    }
    (outer, Some(inner))
}

fn estimate_memory(
    axis_names: &[String],
    slice_intervals: &[AxisIntervalSet],
    point_groups: &[PointGroup],
    local_coords_len: usize,
    global_coords_len: usize,
) -> Result<u64, ZarrzuelaError> {
    let mut bytes = 0usize;
    for name in axis_names {
        bytes = bytes
            .checked_add(std::mem::size_of::<String>() + name.len())
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("selection memory estimate overflow"))?;
    }
    for set in slice_intervals {
        bytes = bytes
            .checked_add(
                std::mem::size_of::<AxisIntervalSet>()
                    + set.intervals.len() * std::mem::size_of::<SliceRange>(),
            )
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("selection memory estimate overflow"))?;
    }
    for grp in point_groups {
        let grp_bytes = std::mem::size_of::<PointGroup>()
            + grp.outer_coords.len() * std::mem::size_of::<u64>()
            + grp
                .inner_coords
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<u64>())
            + grp.entries.len() * std::mem::size_of::<PointEntry>();
        bytes = bytes
            .checked_add(grp_bytes)
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("selection memory estimate overflow"))?;
    }
    bytes = bytes
        .checked_add(
            (local_coords_len + global_coords_len) * std::mem::size_of::<u64>(),
        )
        .ok_or_else(|| ZarrzuelaError::budget_exceeded("selection memory estimate overflow"))?;
    Ok(bytes as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArrayPath, ErrorCode};

    fn v2_grid_desc(shape: &str, chunks: &str, dims: Option<&str>) -> ArrayDescriptor {
        let zarray = format!(
            r#"{{"shape":{shape},"chunks":{chunks},"dtype":"<f4","fill_value":-9999.0,"order":"C","filters":null,"compressor":null,"zarr_format":2}}"#
        );
        let zattrs = dims.map(|d| format!(r#"{{"_ARRAY_DIMENSIONS":{d}}}"#));
        ArrayDescriptor::from_v2(
            ArrayPath::parse("temperature").unwrap(),
            &zarray,
            zattrs.as_deref(),
        )
        .unwrap()
    }

    fn v3_sharded_desc() -> ArrayDescriptor {
        let zarr_json = r#"{
            "shape": [24, 5, 7],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [12, 6, 8]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999.0,
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [6, 3, 4],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["time", "lat", "lon"],
            "zarr_format": 3,
            "node_type": "array"
        }"#;
        ArrayDescriptor::from_v3(ArrayPath::parse("temperature").unwrap(), zarr_json).unwrap()
    }

    #[test]
    fn stations_72_groups_duplicates_without_cartesian_expansion() {
        let desc = v2_grid_desc("[24,5,7]", "[6,3,4]", Some(r#"["time","lat","lon"]"#));
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 24).unwrap());
        let ps = PointSelection::new(
            vec!["lat".into(), "lon".into()],
            vec![vec![1, 2], vec![3, 4], vec![1, 2]],
        )
        .unwrap();

        let sel = CompiledSelection::compile(&desc, &slices, Some(&ps), false).unwrap();
        assert_eq!(sel.total_rows(), 72);
        assert_eq!(sel.point_group_count(), 2);
        // 4 time chunks * 2 spatial point groups = 8 unique decode units.
        assert_eq!(sel.total_decode_units(), 8);

        let units: Vec<_> = sel.iter_decode_units().collect();
        assert_eq!(units.len(), 8);
        assert_eq!(units.iter().map(|u| u.row_count).sum::<u128>(), 72);

        // Verify point_ids 0 and 2 share group (0,0) and NO (1,4) or (3,2) pairs exist.
        let mut seen_pairs = BTreeSet::new();
        let mut id_counts = BTreeMap::new();
        for u in &units {
            let consumers = sel.expand_unit_consumers(u);
            for c in consumers {
                seen_pairs.insert((c.global_coords[0], c.global_coords[1]));
                *id_counts.entry(c.point_id).or_insert(0u64) += u.slice_spans[0].len();
            }
        }
        assert_eq!(seen_pairs, BTreeSet::from([(1, 2), (3, 4)]));
        assert_eq!(id_counts.get(&0), Some(&24));
        assert_eq!(id_counts.get(&1), Some(&24));
        assert_eq!(id_counts.get(&2), Some(&24));
    }

    #[test]
    fn clipped_edge_window_and_duplicate_across_vectors() {
        let desc = v2_grid_desc("[24,5,7]", "[6,3,4]", Some(r#"["time","lat","lon"]"#));
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        slices.insert("lat".into(), SliceRange::new(3, 5).unwrap());
        slices.insert("lon".into(), SliceRange::new(4, 7).unwrap());
        let sel = CompiledSelection::compile(&desc, &slices, None, false).unwrap();
        assert_eq!(sel.total_rows(), 6);
        assert_eq!(sel.total_decode_units(), 1);
        let units: Vec<_> = sel.iter_decode_units().collect();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].key.outer_chunk_coords, vec![0, 1, 1]);
        assert_eq!(units[0].slice_spans[1].ranges[0].local_start, 0);
        assert_eq!(units[0].slice_spans[1].ranges[0].local_stop, 2);
        assert_eq!(units[0].slice_spans[2].ranges[0].local_start, 0);
        assert_eq!(units[0].slice_spans[2].ranges[0].local_stop, 3);

        // 2500 repeats of [1, 2] -> 1 unique decode unit, 2500 rows.
        let mut ts = BTreeMap::new();
        ts.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let ps = PointSelection::new(
            vec!["lat".into(), "lon".into()],
            vec![vec![1, 2]; 2500],
        )
        .unwrap();
        let dup_sel = CompiledSelection::compile(&desc, &ts, Some(&ps), false).unwrap();
        assert_eq!(dup_sel.total_rows(), 2500);
        assert_eq!(dup_sel.total_decode_units(), 1);
        assert_eq!(dup_sel.point_group(0).entries.len(), 2500);
    }

    #[test]
    fn sharded_v3_permuted_unnamed_and_full_array() {
        let sharded = v3_sharded_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let ps = PointSelection::new(
            vec!["lat".into(), "lon".into()],
            vec![vec![1, 2], vec![3, 4]],
        )
        .unwrap();
        let sel = CompiledSelection::compile(&sharded, &slices, Some(&ps), false).unwrap();
        let units: Vec<_> = sel.iter_decode_units().collect();
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].key.outer_chunk_coords, vec![0, 0, 0]);
        assert_eq!(units[0].key.inner_chunk_coords, Some(vec![0, 0, 0]));
        assert_eq!(units[1].key.outer_chunk_coords, vec![0, 0, 0]);
        assert_eq!(units[1].key.inner_chunk_coords, Some(vec![0, 1, 1]));

        let unnamed = v2_grid_desc("[24,5,7]", "[6,3,4]", None);
        let full = CompiledSelection::compile(&unnamed, &BTreeMap::new(), None, true).unwrap();
        assert_eq!(full.total_rows(), 840);
        assert_eq!(full.total_decode_units(), 16);
        assert_eq!(full.iter_decode_units().count(), 16);

        let permuted = v2_grid_desc("[7,24,5]", "[4,6,3]", Some(r#"["lon","time","lat"]"#));
        let mut p_slices = BTreeMap::new();
        p_slices.insert("time".into(), SliceRange::new(0, 24).unwrap());
        let p_ps = PointSelection::new(
            vec!["lat".into(), "lon".into()],
            vec![vec![1, 2]],
        )
        .unwrap();
        let p_sel = CompiledSelection::compile(&permuted, &p_slices, Some(&p_ps), false).unwrap();
        assert_eq!(p_sel.total_rows(), 24);
        assert_eq!(p_sel.total_decode_units(), 4);
    }

    #[test]
    fn wrapped_multi_interval_seam_and_empty_selections() {
        let desc = v2_grid_desc("[24,5,7]", "[6,3,4]", Some(r#"["time","lat","lon"]"#));
        let mut multi = BTreeMap::new();
        multi.insert("time".into(), vec![SliceRange::new(0, 1).unwrap()]);
        multi.insert("lat".into(), vec![SliceRange::new(0, 2).unwrap()]);
        multi.insert(
            "lon".into(),
            vec![SliceRange::new(5, 7).unwrap(), SliceRange::new(0, 2).unwrap()],
        );
        let sel = CompiledSelection::compile_multi_slices(&desc, &multi, None, false).unwrap();
        assert_eq!(sel.total_rows(), 8);
        assert_eq!(sel.total_decode_units(), 2);
        assert_eq!(sel.iter_decode_units().count(), 2);

        // Two disjoint intervals inside a single chunk coalesce into ONE unique DecodeUnitPlan.
        let one_chunk = v2_grid_desc("[1,1,10]", "[1,1,10]", Some(r#"["time","lat","lon"]"#));
        let mut same_chunk = BTreeMap::new();
        same_chunk.insert("time".into(), vec![SliceRange::new(0, 1).unwrap()]);
        same_chunk.insert("lat".into(), vec![SliceRange::new(0, 1).unwrap()]);
        same_chunk.insert(
            "lon".into(),
            vec![SliceRange::new(0, 2).unwrap(), SliceRange::new(8, 10).unwrap()],
        );
        let sc = CompiledSelection::compile_multi_slices(&one_chunk, &same_chunk, None, false).unwrap();
        assert_eq!(sc.total_rows(), 4);
        assert_eq!(sc.total_decode_units(), 1);
        let sc_units: Vec<_> = sc.iter_decode_units().collect();
        assert_eq!(sc_units.len(), 1);
        assert_eq!(sc_units[0].row_count, 4);
        assert_eq!(sc_units[0].slice_spans[2].ranges.len(), 2);

        // Empty slice -> 0 rows, 0 decode units.
        let mut empty_s = BTreeMap::new();
        empty_s.insert("time".into(), SliceRange::new(24, 24).unwrap());
        empty_s.insert("lat".into(), SliceRange::new(0, 5).unwrap());
        empty_s.insert("lon".into(), SliceRange::new(0, 7).unwrap());
        let es = CompiledSelection::compile(&desc, &empty_s, None, false).unwrap();
        assert!(es.is_empty());
        assert_eq!(es.total_decode_units(), 0);
        assert_eq!(es.iter_decode_units().count(), 0);

        // Empty points -> 0 rows, 0 decode units.
        let mut ts = BTreeMap::new();
        ts.insert("time".into(), SliceRange::new(0, 24).unwrap());
        let ep = PointSelection::new(vec!["lat".into(), "lon".into()], vec![]).unwrap();
        let eps = CompiledSelection::compile(&desc, &ts, Some(&ep), false).unwrap();
        assert!(eps.is_empty());
        assert_eq!(eps.total_decode_units(), 0);
    }

    #[test]
    fn huge_slice_compiles_lazily_without_cartesian_expansion() {
        let desc = v2_grid_desc("[100000,721,1440]", "[1,721,1440]", Some(r#"["time","lat","lon"]"#));
        let sel = CompiledSelection::compile(&desc, &BTreeMap::new(), None, true).unwrap();
        assert_eq!(sel.total_rows(), 100_000u128 * 721 * 1440);
        assert_eq!(sel.total_decode_units(), 100_000);
        assert!(sel.estimated_memory_bytes() < 4096);
        let first = sel.iter_decode_units().next().unwrap();
        assert_eq!(first.key.outer_chunk_coords, vec![0, 0, 0]);
        assert_eq!(first.row_count, 721 * 1440);
    }

    #[test]
    fn rejects_invalid_axis_coverage_bounds_and_conflicts() {
        let desc = v2_grid_desc("[24,5,7]", "[6,3,4]", Some(r#"["time","lat","lon"]"#));

        // Incomplete coverage.
        let mut incomplete = BTreeMap::new();
        incomplete.insert("time".into(), SliceRange::new(0, 1).unwrap());
        assert_eq!(
            CompiledSelection::compile(&desc, &incomplete, None, false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // Unknown axis.
        let mut unknown = BTreeMap::new();
        unknown.insert("depth".into(), SliceRange::new(0, 1).unwrap());
        assert_eq!(
            CompiledSelection::compile(&desc, &unknown, None, false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // Conflict between slice and point_axes.
        let mut conflict = BTreeMap::new();
        conflict.insert("time".into(), SliceRange::new(0, 1).unwrap());
        conflict.insert("lat".into(), SliceRange::new(0, 1).unwrap());
        let ps = PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![0, 0]]).unwrap();
        assert_eq!(
            CompiledSelection::compile(&desc, &conflict, Some(&ps), false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // Out-of-bounds slice.
        let mut oob = BTreeMap::new();
        oob.insert("time".into(), SliceRange::new(0, 25).unwrap());
        oob.insert("lat".into(), SliceRange::new(0, 5).unwrap());
        oob.insert("lon".into(), SliceRange::new(0, 7).unwrap());
        assert_eq!(
            CompiledSelection::compile(&desc, &oob, None, false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // Out-of-bounds point.
        let mut ts = BTreeMap::new();
        ts.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let oob_pt = PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![5, 0]]).unwrap();
        assert_eq!(
            CompiledSelection::compile(&desc, &ts, Some(&oob_pt), false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // No selectors disallowed when allow_unbounded_full_array is false.
        assert_eq!(
            CompiledSelection::compile(&desc, &BTreeMap::new(), None, false)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
    }
}
