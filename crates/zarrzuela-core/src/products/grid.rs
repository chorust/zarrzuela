//! Validated coordinate axes, periodic longitude normalization, nearest-label lookups,
//! paired location resolution, and seam-crossing bounding-box compilation.

use crate::model::{BBox, LonLat, SliceRange, ZarrzuelaError};

/// Monotonic direction of a coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AxisDirection {
    Ascending,
    Descending,
}

/// Validated strictly monotonic 1D coordinate axis (finite values, no duplicates).
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinateAxis {
    values: Vec<f64>,
    direction: AxisDirection,
}

impl CoordinateAxis {
    /// Validates that `values` is non-empty, finite, and strictly ascending or descending.
    pub fn new(values: Vec<f64>) -> Result<Self, ZarrzuelaError> {
        if values.is_empty() {
            return Err(ZarrzuelaError::corrupt_data(
                "coordinate axis must not be empty",
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(ZarrzuelaError::corrupt_data(
                "coordinate axis contains non-finite value",
            ));
        }
        let direction = if values.len() == 1 || values[1] > values[0] {
            AxisDirection::Ascending
        } else if values[1] < values[0] {
            AxisDirection::Descending
        } else {
            return Err(ZarrzuelaError::corrupt_data(
                "coordinate axis contains duplicate adjacent labels",
            ));
        };
        for pair in values.windows(2) {
            let ok = match direction {
                AxisDirection::Ascending => pair[1] > pair[0],
                AxisDirection::Descending => pair[1] < pair[0],
            };
            if !ok {
                return Err(ZarrzuelaError::corrupt_data(
                    "coordinate axis labels must be strictly monotonic without duplicates",
                ));
            }
        }
        Ok(Self { values, direction })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[must_use]
    pub fn direction(&self) -> AxisDirection {
        self.direction
    }

    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    #[must_use]
    pub fn min_value(&self) -> f64 {
        match self.direction {
            AxisDirection::Ascending => self.values[0],
            AxisDirection::Descending => *self.values.last().expect("non-empty axis"),
        }
    }

    #[must_use]
    pub fn max_value(&self) -> f64 {
        match self.direction {
            AxisDirection::Ascending => *self.values.last().expect("non-empty axis"),
            AxisDirection::Descending => self.values[0],
        }
    }

    /// Finds the nearest source index and label for `target` in O(log N) time.
    /// Exact ties always resolve to the lowest source index regardless of axis direction.
    pub fn nearest_index(&self, target: f64) -> Result<(u64, f64), ZarrzuelaError> {
        if !target.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "coordinate target must be finite",
            ));
        }
        if self.values.len() == 1 {
            return Ok((0, self.values[0]));
        }
        let pos = self.insertion_point(target);
        if pos == 0 {
            return Ok((0, self.values[0]));
        }
        if pos == self.values.len() {
            let last = self.values.len() - 1;
            return Ok((last as u64, self.values[last]));
        }
        let lo = pos - 1;
        let hi = pos;
        let d_lo = (self.values[lo] - target).abs();
        let d_hi = (self.values[hi] - target).abs();
        // lo < hi, so choosing lo on <= breaks exact ties by lowest source index.
        if d_lo <= d_hi {
            Ok((lo as u64, self.values[lo]))
        } else {
            Ok((hi as u64, self.values[hi]))
        }
    }

    /// Finds an exact coordinate match in O(log N) time.
    pub fn exact_index(&self, target: f64) -> Result<Option<u64>, ZarrzuelaError> {
        if !target.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "coordinate target must be finite",
            ));
        }
        let pos = self.insertion_point(target);
        if pos < self.values.len() && self.values[pos] == target {
            Ok(Some(pos as u64))
        } else {
            Ok(None)
        }
    }

    /// Returns a half-open index interval covering all labels inside closed `[low, high]`.
    pub fn inclusive_range_slice(&self, low: f64, high: f64) -> Result<SliceRange, ZarrzuelaError> {
        if !low.is_finite() || !high.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "range bounds must be finite",
            ));
        }
        if high < low {
            return Ok(SliceRange { start: 0, stop: 0 });
        }
        match self.direction {
            AxisDirection::Ascending => {
                let start = self.values.partition_point(|&v| v < low);
                let stop = self.values.partition_point(|&v| v <= high);
                if stop <= start {
                    Ok(SliceRange { start: 0, stop: 0 })
                } else {
                    SliceRange::new(start as i64, stop as i64)
                }
            }
            AxisDirection::Descending => {
                let start = self.values.partition_point(|&v| v > high);
                let stop = self.values.partition_point(|&v| v >= low);
                if stop <= start {
                    Ok(SliceRange { start: 0, stop: 0 })
                } else {
                    SliceRange::new(start as i64, stop as i64)
                }
            }
        }
    }

    fn insertion_point(&self, target: f64) -> usize {
        match self.direction {
            AxisDirection::Ascending => self.values.partition_point(|&v| v < target),
            AxisDirection::Descending => self.values.partition_point(|&v| v > target),
        }
    }
}

/// Periodic longitude axis supporting `[0, 360)`, `[-180, 180)`, or any strict monotonic
/// longitude span up to 360 degrees (exclusive of duplicate wrap-around endpoints).
#[derive(Debug, Clone, PartialEq)]
pub struct LongitudeAxis {
    axis: CoordinateAxis,
    min_val: f64,
}

impl LongitudeAxis {
    /// Validates a monotonic longitude coordinate axis whose span is strictly under 360°
    /// (allowing full-grid sampling like `[0, 0.25, ..., 359.75]` without duplicate endpoints).
    pub fn new(values: Vec<f64>) -> Result<Self, ZarrzuelaError> {
        let axis = CoordinateAxis::new(values)?;
        let min_val = axis.min_value();
        let max_val = axis.max_value();
        if (max_val - min_val) >= 360.0 {
            return Err(ZarrzuelaError::corrupt_data(
                "longitude axis span must be less than 360 degrees (duplicate seam endpoint)",
            ));
        }
        Ok(Self { axis, min_val })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.axis.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.axis.is_empty()
    }

    #[must_use]
    pub fn axis(&self) -> &CoordinateAxis {
        &self.axis
    }

    #[must_use]
    pub fn values(&self) -> &[f64] {
        self.axis.values()
    }

    /// Normalizes any finite longitude into `[min_val, min_val + 360)`.
    #[must_use]
    pub fn normalize(&self, lon: f64) -> f64 {
        (lon - self.min_val).rem_euclid(360.0) + self.min_val
    }

    /// Finds the nearest longitude index using circular angular distance.
    /// Exact angular ties always resolve to the lowest source index.
    pub fn nearest_index(&self, target_lon: f64) -> Result<(u64, f64), ZarrzuelaError> {
        if !target_lon.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "longitude target must be finite",
            ));
        }
        let n = self.axis.len();
        if n == 1 {
            return Ok((0, self.axis.values[0]));
        }
        let norm = self.normalize(target_lon);
        let pos = self.axis.insertion_point(norm);

        let mut best_idx = 0usize;
        let mut best_dist = circular_distance(self.axis.values[0], norm);

        let mut consider = |idx: usize| {
            let d = circular_distance(self.axis.values[idx], norm);
            if d < best_dist || (d == best_dist && idx < best_idx) {
                best_dist = d;
                best_idx = idx;
            }
        };

        if pos > 0 {
            consider(pos - 1);
        }
        if pos < n {
            consider(pos);
        }
        // Always check wrap-around seam endpoint (index n - 1; index 0 is initial best).
        consider(n - 1);

        Ok((best_idx as u64, self.axis.values[best_idx]))
    }

    /// Resolves a longitude bounding interval `[west, east]` (inclusive) into 0, 1, or 2
    /// sorted, disjoint half-open index ranges covering every matching cell at most once.
    pub fn resolve_span(&self, west: f64, east: f64) -> Result<Vec<SliceRange>, ZarrzuelaError> {
        if !west.is_finite() || !east.is_finite() {
            return Err(ZarrzuelaError::invalid_selection(
                "longitude bounds must be finite",
            ));
        }
        if east >= west && (east - west) >= 360.0 {
            return Ok(vec![SliceRange::new(0, self.axis.len() as i64)?]);
        }

        let norm_w = self.normalize(west);
        let norm_e = self.normalize(east);
        let raw_ranges = if norm_w <= norm_e {
            vec![self.axis.inclusive_range_slice(norm_w, norm_e)?]
        } else {
            // Wraps across the axis convention boundary: split into two disjoint arcs.
            let upper = self
                .axis
                .inclusive_range_slice(norm_w, self.axis.max_value())?;
            let lower = self
                .axis
                .inclusive_range_slice(self.axis.min_value(), norm_e)?;
            vec![upper, lower]
        };

        let mut out: Vec<SliceRange> = raw_ranges
            .into_iter()
            .filter(|r| !r.is_empty())
            .collect();
        out.sort_by_key(|r| (r.start, r.stop));
        // Coalesce touching/overlapping intervals so no cell can ever appear twice.
        let mut merged: Vec<SliceRange> = Vec::with_capacity(out.len());
        for r in out {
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
        Ok(merged)
    }
}

/// Resolved paired geographic location preserving caller order and duplicates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedLocation {
    pub point_id: i64,
    pub lon_idx: u64,
    pub lat_idx: u64,
    pub matched_lon: f64,
    pub matched_lat: f64,
}

/// Resolved geographic bounding box represented as half-open index intervals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBBox {
    pub lat_slice: SliceRange,
    pub lon_slices: Vec<SliceRange>,
}

impl ResolvedBBox {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lat_slice.is_empty()
            || self.lon_slices.is_empty()
            || self.lon_slices.iter().all(|s| s.is_empty())
    }
}

/// Resolves ordered longitude-first `(lon, lat)` pairs independently against `lon_axis` and `lat_axis`.
/// Preserves order and all duplicate locations with sequential zero-based `point_id`s.
pub fn resolve_locations(
    lon_axis: &LongitudeAxis,
    lat_axis: &CoordinateAxis,
    locations: &[LonLat],
) -> Result<Vec<MatchedLocation>, ZarrzuelaError> {
    let mut out = Vec::with_capacity(locations.len());
    for (idx, loc) in locations.iter().enumerate() {
        let valid = LonLat::new(loc.lon, loc.lat)?;
        let (lon_idx, matched_lon) = lon_axis.nearest_index(valid.lon)?;
        let (lat_idx, matched_lat) = lat_axis.nearest_index(valid.lat)?;
        out.push(MatchedLocation {
            point_id: idx as i64,
            lon_idx,
            lat_idx,
            matched_lon,
            matched_lat,
        });
    }
    Ok(out)
}

/// Resolves a geographic bounding box `[west, south, east, north]` into half-open index intervals.
/// Grid centers lying on boundaries are included; seam-crossing boxes split cleanly into at most
/// two disjoint longitude intervals; full 360° spans cover every longitude exactly once.
pub fn resolve_bbox(
    lon_axis: &LongitudeAxis,
    lat_axis: &CoordinateAxis,
    bbox: BBox,
) -> Result<ResolvedBBox, ZarrzuelaError> {
    let valid = BBox::new(bbox.west, bbox.south, bbox.east, bbox.north)?;
    let lat_slice = lat_axis.inclusive_range_slice(valid.south, valid.north)?;
    let lon_slices = lon_axis.resolve_span(valid.west, valid.east)?;
    Ok(ResolvedBBox {
        lat_slice,
        lon_slices,
    })
}

/// Exact scalar coordinate lookup (e.g., ERA5 pressure levels in source units).
pub fn exact_coordinate_index(
    axis: &CoordinateAxis,
    target: f64,
) -> Result<Option<u64>, ZarrzuelaError> {
    axis.exact_index(target)
}

#[must_use]
fn circular_distance(a: f64, b: f64) -> f64 {
    let diff = (a - b).rem_euclid(360.0);
    diff.min(360.0 - diff)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn era5_lat_axis() -> CoordinateAxis {
        let vals: Vec<f64> = (0..721).map(|i| 90.0 - (i as f64) * 0.25).collect();
        CoordinateAxis::new(vals).unwrap()
    }

    fn era5_lon_axis() -> LongitudeAxis {
        let vals: Vec<f64> = (0..1440).map(|i| (i as f64) * 0.25).collect();
        LongitudeAxis::new(vals).unwrap()
    }

    #[test]
    fn nearest_index_breaks_exact_ties_by_lowest_source_index() {
        let asc = CoordinateAxis::new(vec![10.0, 20.0, 30.0]).unwrap();
        assert_eq!(asc.nearest_index(15.0).unwrap(), (0, 10.0));
        assert_eq!(asc.nearest_index(25.0).unwrap(), (1, 20.0));
        assert_eq!(asc.nearest_index(5.0).unwrap(), (0, 10.0));
        assert_eq!(asc.nearest_index(35.0).unwrap(), (2, 30.0));

        let desc = CoordinateAxis::new(vec![30.0, 20.0, 10.0]).unwrap();
        // Midpoint 25.0 is equidistant from index 0 (30.0) and index 1 (20.0) -> index 0 wins.
        assert_eq!(desc.nearest_index(25.0).unwrap(), (0, 30.0));
        // Midpoint 15.0 is equidistant from index 1 (20.0) and index 2 (10.0) -> index 1 wins.
        assert_eq!(desc.nearest_index(15.0).unwrap(), (1, 20.0));
    }

    #[test]
    fn era5_descending_lat_and_periodic_lon_wrapping() {
        let lat = era5_lat_axis();
        let lon = era5_lon_axis();
        assert_eq!(lat.direction(), AxisDirection::Descending);
        assert_eq!(lat.nearest_index(0.0).unwrap(), (360, 0.0));
        assert_eq!(lon.nearest_index(180.0).unwrap(), (720, 180.0));
        assert_eq!(lon.nearest_index(-180.0).unwrap(), (720, 180.0));
        assert_eq!(lon.nearest_index(360.0).unwrap(), (0, 0.0));
        assert_eq!(lon.nearest_index(-0.25).unwrap(), (1439, 359.75));
        // Exact tie across seam: 359.875 is equidistant from index 0 (0.0) and 1439 (359.75) -> 0 wins.
        assert_eq!(lon.nearest_index(359.875).unwrap(), (0, 0.0));
        assert_eq!(lon.nearest_index(-0.125).unwrap(), (0, 0.0));
        assert_eq!(lon.nearest_index(540.0).unwrap(), (720, 180.0));
    }

    #[test]
    fn resolve_locations_preserves_order_and_duplicates() {
        let lat = era5_lat_axis();
        let lon = era5_lon_axis();
        let locs = vec![
            LonLat::new(108.9, 34.3).unwrap(),
            LonLat::new(-120.0, 35.0).unwrap(),
            LonLat::new(108.9, 34.3).unwrap(),
        ];
        let matched = resolve_locations(&lon, &lat, &locs).unwrap();
        assert_eq!(matched.len(), 3);
        assert_eq!(matched[0].point_id, 0);
        assert_eq!(matched[1].point_id, 1);
        assert_eq!(matched[2].point_id, 2);
        assert_eq!(matched[0].lon_idx, matched[2].lon_idx);
        assert_eq!(matched[0].lat_idx, matched[2].lat_idx);
        assert_eq!(matched[1].matched_lon, 240.0);
        assert_eq!(matched[1].matched_lat, 35.0);
    }

    #[test]
    fn bbox_handles_boundaries_seams_full_span_and_empty() {
        let lat = CoordinateAxis::new(vec![40.0, 30.0, 20.0, 10.0]).unwrap();
        let lon = LongitudeAxis::new((0..36).map(|i| (i as f64) * 10.0).collect()).unwrap();

        // Seam-crossing in 0..360 convention: [350, 10] -> [350] U [0, 10] (indices 35..36, 0..2).
        let seam_360 = resolve_bbox(&lon, &lat, BBox::new(350.0, 20.0, 10.0, 40.0).unwrap()).unwrap();
        assert_eq!(seam_360.lat_slice, SliceRange { start: 0, stop: 3 });
        assert_eq!(
            seam_360.lon_slices,
            vec![
                SliceRange { start: 0, stop: 2 },
                SliceRange { start: 35, stop: 36 }
            ]
        );

        // Seam-crossing in -180..180 convention on [-180, 170] grid.
        let lon_neg = LongitudeAxis::new((0..36).map(|i| -180.0 + (i as f64) * 10.0).collect()).unwrap();
        let seam_neg = resolve_bbox(&lon_neg, &lat, BBox::new(170.0, 10.0, -170.0, 20.0).unwrap()).unwrap();
        assert_eq!(seam_neg.lat_slice, SliceRange { start: 2, stop: 4 });
        assert_eq!(
            seam_neg.lon_slices,
            vec![
                SliceRange { start: 0, stop: 2 },
                SliceRange { start: 35, stop: 36 }
            ]
        );

        // Full 360° span includes every longitude exactly once.
        let full = resolve_bbox(&lon, &lat, BBox::new(-180.0, 10.0, 180.0, 40.0).unwrap()).unwrap();
        assert_eq!(full.lon_slices, vec![SliceRange { start: 0, stop: 36 }]);

        // Empty bbox (no grid center inside [21, 29]).
        let empty = resolve_bbox(&lon, &lat, BBox::new(0.0, 21.0, 10.0, 29.0).unwrap()).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn exact_coordinate_and_invalid_axis_rejections() {
        let levels = CoordinateAxis::new(vec![1000.0, 925.0, 850.0, 500.0]).unwrap();
        assert_eq!(exact_coordinate_index(&levels, 1000.0).unwrap(), Some(0));
        assert_eq!(exact_coordinate_index(&levels, 500.0).unwrap(), Some(3));
        assert_eq!(exact_coordinate_index(&levels, 700.0).unwrap(), None);

        assert!(CoordinateAxis::new(vec![]).is_err());
        assert!(CoordinateAxis::new(vec![1.0, f64::NAN, 3.0]).is_err());
        assert!(CoordinateAxis::new(vec![1.0, 2.0, 2.0]).is_err());
        assert!(CoordinateAxis::new(vec![1.0, 3.0, 2.0]).is_err());
        assert!(LongitudeAxis::new(vec![0.0, 180.0, 360.0]).is_err());
    }
}
