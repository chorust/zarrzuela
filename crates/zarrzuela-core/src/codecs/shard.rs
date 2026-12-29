//! Zarr v3 `sharding_indexed` directory parsing, CRC32C validation, and physical range planning.
//!
//! Strictly distinguishes format-defined empty inner slots (`(u64::MAX, u64::MAX)`)
//! from corrupt index entries (`ErrorCode::CorruptData`) and from absent expected
//! WeatherNext 3 shard objects (`ErrorCode::Unavailable`).

use std::collections::BTreeSet;

use crate::layout::{CodecSpec, Endianness, ShardIndexLocation, ShardingSpec};
use crate::model::ZarrzuelaError;
use crate::store::ByteRange;

/// Sentinel value encoding an empty (fill-only) inner chunk slot in Zarr v3 sharding.
pub const EMPTY_SLOT_SENTINEL: u64 = u64::MAX;

/// Entry in a validated shard index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardSlot {
    /// Legitimate format-defined empty inner chunk (`(u64::MAX, u64::MAX)` -> fill value).
    Empty,
    /// Present inner chunk located at an exact validated byte range within the shard object.
    Present(ByteRange),
}

impl ShardSlot {
    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }

    #[must_use]
    pub const fn byte_range(self) -> Option<ByteRange> {
        match self {
            Self::Empty => None,
            Self::Present(r) => Some(r),
        }
    }
}

/// One deduplicated inner chunk belonging to a [`PlannedShardRange`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedInnerMember {
    pub ordinal: usize,
    pub range: ByteRange,
}

/// Physical byte range to fetch from a shard object (either exact or gap-merged).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedShardRange {
    pub physical_range: ByteRange,
    pub members: Vec<PlannedInnerMember>,
    /// Sum of useful inner chunk bytes covered by `members`.
    pub payload_bytes: u64,
    /// Gap bytes over-read when merging adjacent physical ranges (`physical_range.len() - payload_bytes`).
    pub extra_bytes: u64,
}

/// Physical-offset-ordered read plan for a set of requested inner chunk coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardRangePlan {
    pub ranges: Vec<PlannedShardRange>,
    /// Unique inner chunk ordinals whose slot is legitimately [`ShardSlot::Empty`].
    pub empty_ordinals: Vec<usize>,
    pub total_payload_bytes: u64,
    pub total_extra_bytes: u64,
    pub total_wire_bytes: u64,
}

/// Validated Zarr v3 shard index directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardIndex {
    inner_grid_shape: Vec<u64>,
    index_location: ShardIndexLocation,
    index_range: ByteRange,
    object_size_bytes: u64,
    slots: Vec<ShardSlot>,
}

impl ShardIndex {
    #[must_use]
    pub fn inner_grid_shape(&self) -> &[u64] {
        &self.inner_grid_shape
    }

    #[must_use]
    pub const fn index_location(&self) -> ShardIndexLocation {
        self.index_location
    }

    #[must_use]
    pub const fn index_range(&self) -> ByteRange {
        self.index_range
    }

    #[must_use]
    pub const fn object_size_bytes(&self) -> u64 {
        self.object_size_bytes
    }

    #[must_use]
    pub fn slots(&self) -> &[ShardSlot] {
        &self.slots
    }

    /// Returns the slot at flat C-order `ordinal`.
    pub fn slot_by_ordinal(&self, ordinal: usize) -> Result<ShardSlot, ZarrzuelaError> {
        self.slots.get(ordinal).copied().ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "shard inner chunk ordinal {ordinal} out of range ({})",
                self.slots.len()
            ))
        })
    }

    /// Converts multi-dimensional inner chunk coordinates into a flat C-order ordinal.
    pub fn inner_coords_to_ordinal(&self, inner_coords: &[u64]) -> Result<usize, ZarrzuelaError> {
        if inner_coords.len() != self.inner_grid_shape.len() {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "inner chunk coordinate rank {} does not match shard grid rank {}",
                inner_coords.len(),
                self.inner_grid_shape.len()
            )));
        }
        let mut ordinal: u64 = 0;
        for (dim, (&coord, &dim_len)) in inner_coords
            .iter()
            .zip(self.inner_grid_shape.iter())
            .enumerate()
        {
            if coord >= dim_len {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "inner chunk coord {coord} out of bounds for dim {dim} (len {dim_len})"
                )));
            }
            ordinal = ordinal
                .checked_mul(dim_len)
                .and_then(|v| v.checked_add(coord))
                .ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("shard inner chunk ordinal overflows u64")
                })?;
        }
        usize::try_from(ordinal).map_err(|_| {
            ZarrzuelaError::corrupt_data("shard inner chunk ordinal exceeds usize")
        })
    }

    /// Looks up the validated [`ShardSlot`] for multi-dimensional `inner_coords`.
    pub fn slot_for_inner_coords(&self, inner_coords: &[u64]) -> Result<ShardSlot, ZarrzuelaError> {
        let ordinal = self.inner_coords_to_ordinal(inner_coords)?;
        self.slot_by_ordinal(ordinal)
    }

    /// Deduplicates requested inner chunk coordinates, separates empty fill slots from
    /// present payloads, sorts present slots by **physical byte offset**, and optionally
    /// merges adjacent ranges separated by at most `merge_gap_limit_bytes`.
    ///
    /// Pass `merge_gap_limit_bytes = 0` for exact non-merged inner chunk ranges.
    pub fn plan_inner_ranges(
        &self,
        inner_coords_list: &[Vec<u64>],
        merge_gap_limit_bytes: u64,
    ) -> Result<ShardRangePlan, ZarrzuelaError> {
        let mut seen_ordinals: BTreeSet<usize> = BTreeSet::new();
        let mut empty_ordinals: Vec<usize> = Vec::new();
        let mut present: Vec<PlannedInnerMember> = Vec::new();

        for coords in inner_coords_list {
            let ordinal = self.inner_coords_to_ordinal(coords)?;
            if !seen_ordinals.insert(ordinal) {
                continue;
            }
            match self.slot_by_ordinal(ordinal)? {
                ShardSlot::Empty => empty_ordinals.push(ordinal),
                ShardSlot::Present(range) => present.push(PlannedInnerMember { ordinal, range }),
            }
        }

        // Always order by physical byte offset, never by inner ordinal!
        present.sort_unstable_by_key(|m| (m.range.start, m.range.end, m.ordinal));

        let mut ranges: Vec<PlannedShardRange> = Vec::new();
        for member in present {
            let member_len = member.range.len();
            let can_merge = if let Some(last) = ranges.last() {
                let gap = member.range.start.saturating_sub(last.physical_range.end);
                member.range.start >= last.physical_range.end && gap <= merge_gap_limit_bytes
            } else {
                false
            };

            if can_merge {
                let last = ranges.last_mut().expect("checked non-empty");
                let gap = member.range.start - last.physical_range.end;
                last.physical_range.end = member.range.end;
                last.members.push(member);
                last.payload_bytes = last.payload_bytes.checked_add(member_len).ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("shard range payload_bytes overflow")
                })?;
                last.extra_bytes = last.extra_bytes.checked_add(gap).ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("shard range extra_bytes overflow")
                })?;
            } else {
                ranges.push(PlannedShardRange {
                    physical_range: member.range,
                    members: vec![member],
                    payload_bytes: member_len,
                    extra_bytes: 0,
                });
            }
        }

        let mut total_payload_bytes: u64 = 0;
        let mut total_extra_bytes: u64 = 0;
        for r in &ranges {
            total_payload_bytes = total_payload_bytes.checked_add(r.payload_bytes).ok_or_else(|| {
                ZarrzuelaError::corrupt_data("shard plan payload_bytes overflow")
            })?;
            total_extra_bytes = total_extra_bytes.checked_add(r.extra_bytes).ok_or_else(|| {
                ZarrzuelaError::corrupt_data("shard plan extra_bytes overflow")
            })?;
        }
        let total_wire_bytes = total_payload_bytes
            .checked_add(total_extra_bytes)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("shard plan wire_bytes overflow"))?;

        Ok(ShardRangePlan {
            ranges,
            empty_ordinals,
            total_payload_bytes,
            total_extra_bytes,
            total_wire_bytes,
        })
    }
}

/// Computes the exact half-open byte range of the shard index inside an object of
/// length `object_size_bytes`.
pub fn shard_index_byte_range(
    sharding: &ShardingSpec,
    object_size_bytes: u64,
) -> Result<ByteRange, ZarrzuelaError> {
    let index_len = sharding.index_byte_len.ok_or_else(|| {
        ZarrzuelaError::unsupported_layout("sharding index_codecs does not have a fixed byte length")
    })?;
    if index_len == 0 {
        return Err(ZarrzuelaError::corrupt_data("shard index_byte_len must be positive"));
    }
    if object_size_bytes < index_len {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "shard object size ({object_size_bytes}) is smaller than index length ({index_len})"
        )));
    }
    match sharding.index_location {
        ShardIndexLocation::Start => ByteRange::new(0, index_len),
        ShardIndexLocation::End => ByteRange::new(object_size_bytes - index_len, object_size_bytes),
    }
}

/// Validates raw shard index bytes (including optional trailing CRC32C checksum)
/// and parses every `(offset, nbytes)` slot pair while enforcing payload bounds,
/// non-overlap with the shard index, and non-overlap among present inner chunks.
pub fn parse_shard_index(
    sharding: &ShardingSpec,
    raw_index_bytes: &[u8],
    object_size_bytes: u64,
) -> Result<ShardIndex, ZarrzuelaError> {
    let (endian, has_crc32c) = parse_index_codec_config(&sharding.index_codecs)?;
    let index_range = shard_index_byte_range(sharding, object_size_bytes)?;
    let expected_len = index_range.len();

    if raw_index_bytes.len() as u64 != expected_len {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "shard index length mismatch: got {} bytes, expected {expected_len}",
            raw_index_bytes.len()
        )));
    }

    let entries_bytes = if has_crc32c {
        if raw_index_bytes.len() < 4 {
            return Err(ZarrzuelaError::corrupt_data(
                "shard index truncated before CRC32C checksum",
            ));
        }
        let split = raw_index_bytes.len() - 4;
        let payload = &raw_index_bytes[..split];
        let expected_crc = u32::from_le_bytes([
            raw_index_bytes[split],
            raw_index_bytes[split + 1],
            raw_index_bytes[split + 2],
            raw_index_bytes[split + 3],
        ]);
        let actual_crc = crc32c::crc32c(payload);
        if actual_crc != expected_crc {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "shard index CRC32C mismatch: computed {actual_crc:#010x}, expected {expected_crc:#010x}"
            )));
        }
        payload
    } else {
        raw_index_bytes
    };

    let expected_pairs = usize::try_from(sharding.inner_chunk_count).map_err(|_| {
        ZarrzuelaError::corrupt_data("shard inner_chunk_count exceeds usize")
    })?;
    let expected_entry_bytes = expected_pairs.checked_mul(16).ok_or_else(|| {
        ZarrzuelaError::corrupt_data("shard index entry byte size overflows usize")
    })?;
    if entries_bytes.len() != expected_entry_bytes {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "shard index table byte length {} != expected {expected_entry_bytes}",
            entries_bytes.len()
        )));
    }

    // Valid inner-chunk payload region (strictly disjoint from the shard index!).
    let (data_start, data_end) = match sharding.index_location {
        ShardIndexLocation::Start => (index_range.end, object_size_bytes),
        ShardIndexLocation::End => (0, index_range.start),
    };

    let mut slots = Vec::with_capacity(expected_pairs);
    let mut present_spans: Vec<ByteRange> = Vec::new();
    let (chunks, _rem) = entries_bytes.as_chunks::<16>();
    for (ordinal, raw) in chunks.iter().enumerate() {
        let offset = decode_u64([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]], endian)?;
        let nbytes = decode_u64([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]], endian)?;

        match (offset, nbytes) {
            (EMPTY_SLOT_SENTINEL, EMPTY_SLOT_SENTINEL) => slots.push(ShardSlot::Empty),
            (EMPTY_SLOT_SENTINEL, _) | (_, EMPTY_SLOT_SENTINEL) => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "shard slot {ordinal} has invalid half-empty sentinel ({offset}, {nbytes})"
                )));
            }
            (off, len) => {
                if len == 0 {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "shard slot {ordinal} has zero byte length"
                    )));
                }
                let end = off.checked_add(len).ok_or_else(|| {
                    ZarrzuelaError::corrupt_data(format!(
                        "shard slot {ordinal} byte range overflows u64"
                    ))
                })?;
                if off < data_start || end > data_end {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "shard slot {ordinal} range [{off}, {end}) falls outside data region [{data_start}, {data_end})"
                    )));
                }
                let range = ByteRange::new(off, end)?;
                present_spans.push(range);
                slots.push(ShardSlot::Present(range));
            }
        }
    }

    // Reject overlapping present inner-chunk byte ranges.
    present_spans.sort_unstable_by_key(|r| (r.start, r.end));
    for pair in present_spans.windows(2) {
        if pair[0].end > pair[1].start {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "overlapping shard inner chunk byte ranges {} and {}",
                pair[0], pair[1]
            )));
        }
    }

    Ok(ShardIndex {
        inner_grid_shape: sharding.inner_grid_shape.clone(),
        index_location: sharding.index_location,
        index_range,
        object_size_bytes,
        slots,
    })
}

/// Distinguishes a missing expected published WeatherNext 3 shard object (publication error)
/// from a legitimate missing shard object on a generic Zarr v3 sharded store (fill semantics).
pub fn classify_missing_shard_object(is_wn3_expected_published: bool) -> Result<(), ZarrzuelaError> {
    if is_wn3_expected_published {
        Err(ZarrzuelaError::unavailable(
            "expected published WeatherNext 3 shard object is missing",
        ))
    } else {
        Ok(())
    }
}

fn parse_index_codec_config(index_codecs: &[CodecSpec]) -> Result<(Endianness, bool), ZarrzuelaError> {
    match index_codecs {
        [CodecSpec::Bytes { endian }] if *endian != Endianness::None => Ok((*endian, false)),
        [CodecSpec::Bytes { endian }, CodecSpec::Crc32c] if *endian != Endianness::None => {
            Ok((*endian, true))
        }
        [CodecSpec::Bytes { .. }] | [CodecSpec::Bytes { .. }, CodecSpec::Crc32c] => Err(
            ZarrzuelaError::corrupt_data("shard index bytes codec must declare explicit endianness"),
        ),
        _ => Err(ZarrzuelaError::unsupported_layout(
            "unsupported shard index_codecs pipeline; expected [bytes] or [bytes, crc32c]",
        )),
    }
}

fn decode_u64(bytes: [u8; 8], endian: Endianness) -> Result<u64, ZarrzuelaError> {
    match endian {
        Endianness::Little => Ok(u64::from_le_bytes(bytes)),
        Endianness::Big => Ok(u64::from_be_bytes(bytes)),
        Endianness::None => Err(ZarrzuelaError::corrupt_data(
            "shard index bytes codec must declare explicit endianness",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::ZarrsDecoder;
    use crate::layout::ArrayDescriptor;
    use crate::model::{ArrayPath, ErrorCode, MemoryBudget};
    use crate::runtime::MemoryPool;
    use std::fs;
    use std::path::Path;

    fn wn3_fixture_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/fixtures/wn3")
    }

    fn load_v3_descriptor(store_root: &Path, array_rel: &str) -> ArrayDescriptor {
        let meta_path = store_root.join(array_rel).join("zarr.json");
        let meta = fs::read_to_string(&meta_path).unwrap();
        ArrayDescriptor::from_v3(ArrayPath::parse(array_rel).unwrap(), &meta).unwrap()
    }

    fn make_synthetic_index(
        sharding: &ShardingSpec,
        slots: &[(u64, u64)],
        endian: Endianness,
        with_crc: bool,
    ) -> Vec<u8> {
        assert_eq!(slots.len() as u64, sharding.inner_chunk_count);
        let mut out = Vec::with_capacity(slots.len() * 16 + if with_crc { 4 } else { 0 });
        for &(off, len) in slots {
            match endian {
                Endianness::Little => {
                    out.extend_from_slice(&off.to_le_bytes());
                    out.extend_from_slice(&len.to_le_bytes());
                }
                Endianness::Big => {
                    out.extend_from_slice(&off.to_be_bytes());
                    out.extend_from_slice(&len.to_be_bytes());
                }
                Endianness::None => panic!("test index requires explicit endianness"),
            }
        }
        if with_crc {
            let crc = crc32c::crc32c(&out);
            out.extend_from_slice(&crc.to_le_bytes());
        }
        out
    }

    fn test_sharding(location: ShardIndexLocation, inner_count: u64, with_crc: bool) -> ShardingSpec {
        let index_codecs = if with_crc {
            vec![
                CodecSpec::Bytes {
                    endian: Endianness::Little,
                },
                CodecSpec::Crc32c,
            ]
        } else {
            vec![CodecSpec::Bytes {
                endian: Endianness::Little,
            }]
        };
        let index_byte_len = inner_count * 16 + if with_crc { 4 } else { 0 };
        ShardingSpec {
            inner_chunk_shape: vec![1, 4],
            inner_grid_shape: vec![1, inner_count],
            inner_chunk_count: inner_count,
            inner_codecs: vec![CodecSpec::Bytes {
                endian: Endianness::Little,
            }],
            index_codecs,
            index_location: location,
            index_byte_len: Some(index_byte_len),
        }
    }

    #[test]
    fn parses_real_wn3_start_end_corrupt_and_res_0p1_shards() {
        let root = wn3_fixture_root();
        if !root.is_dir() {
            return;
        }
        let pool = MemoryPool::new(MemoryBudget::new(64 * 1024 * 1024).unwrap());

        // 1. index_at_start: empty inner slot [3], present slots decode via ZarrsDecoder.
        let start_desc = load_v3_descriptor(&root, "shard_edges/index_at_start");
        let start_sharding = start_desc.sharding().unwrap();
        let start_bytes = fs::read(root.join("shard_edges/index_at_start/c/0/0")).unwrap();
        let start_range = shard_index_byte_range(start_sharding, start_bytes.len() as u64).unwrap();
        assert_eq!(start_range.start, 0);
        let start_idx = parse_shard_index(
            start_sharding,
            &start_bytes[start_range.start as usize..start_range.end as usize],
            start_bytes.len() as u64,
        )
        .unwrap();
        assert_eq!(start_idx.slot_by_ordinal(3).unwrap(), ShardSlot::Empty);
        let slot0 = start_idx.slot_for_inner_coords(&[0, 0]).unwrap().byte_range().unwrap();
        let dec = ZarrsDecoder::new(&start_desc).unwrap();
        let inner_unit = dec
            .decode_inner_chunk(
                &start_desc,
                &start_bytes[slot0.start as usize..slot0.end as usize],
                &pool,
            )
            .unwrap();
        let full_unit = dec.decode_shard_inner_chunk(&start_desc, &start_bytes, &[0, 0], &pool).unwrap();
        assert_eq!(inner_unit.buffer(), full_unit.buffer());

        // 2. index_at_end_empty_slot: tail index, empty slot [3].
        let end_desc = load_v3_descriptor(&root, "shard_edges/index_at_end_empty_slot");
        let end_sharding = end_desc.sharding().unwrap();
        let end_bytes = fs::read(root.join("shard_edges/index_at_end_empty_slot/c/0/0")).unwrap();
        let end_range = shard_index_byte_range(end_sharding, end_bytes.len() as u64).unwrap();
        assert_eq!(end_range.end, end_bytes.len() as u64);
        let end_idx = parse_shard_index(
            end_sharding,
            &end_bytes[end_range.start as usize..end_range.end as usize],
            end_bytes.len() as u64,
        )
        .unwrap();
        assert_eq!(end_idx.slot_by_ordinal(3).unwrap(), ShardSlot::Empty);

        // 3. corrupt_crc_shard: CRC32C mismatch -> CorruptData.
        let crc_desc = load_v3_descriptor(&root, "shard_edges/corrupt_crc_shard");
        let crc_sharding = crc_desc.sharding().unwrap();
        let crc_bytes = fs::read(root.join("shard_edges/corrupt_crc_shard/c/0/0")).unwrap();
        let crc_range = shard_index_byte_range(crc_sharding, crc_bytes.len() as u64).unwrap();
        let err = parse_shard_index(
            crc_sharding,
            &crc_bytes[crc_range.start as usize..crc_range.end as usize],
            crc_bytes.len() as u64,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::CorruptData);

        // 4. res_0p1/temperature_2m_mean shard c/0/7/0/0: empty inner slot [3] + present slot [0].
        let wn3_desc = load_v3_descriptor(&root, "res_0p1/temperature_2m_mean");
        let wn3_sharding = wn3_desc.sharding().unwrap();
        let wn3_bytes = fs::read(root.join("res_0p1/temperature_2m_mean/c/0/7/0/0")).unwrap();
        let wn3_range = shard_index_byte_range(wn3_sharding, wn3_bytes.len() as u64).unwrap();
        let wn3_idx = parse_shard_index(
            wn3_sharding,
            &wn3_bytes[wn3_range.start as usize..wn3_range.end as usize],
            wn3_bytes.len() as u64,
        )
        .unwrap();
        assert_eq!(wn3_idx.slot_by_ordinal(3).unwrap(), ShardSlot::Empty);
        let tile0 = wn3_idx.slot_for_inner_coords(&[0, 0, 0, 0]).unwrap().byte_range().unwrap();
        let wn3_dec = ZarrsDecoder::new(&wn3_desc).unwrap();
        let decoded_tile0 = wn3_dec
            .decode_inner_chunk(
                &wn3_desc,
                &wn3_bytes[tile0.start as usize..tile0.end as usize],
                &pool,
            )
            .unwrap();
        let ref_tile0 = wn3_dec
            .decode_shard_inner_chunk(&wn3_desc, &wn3_bytes, &[0, 0, 0, 0], &pool)
            .unwrap();
        match (decoded_tile0.buffer(), ref_tile0.buffer()) {
            (crate::codecs::TypedBuffer::Float32(a), crate::codecs::TypedBuffer::Float32(b)) => {
                assert_eq!(a.len(), b.len());
                for (i, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(
                        va.to_bits() == vb.to_bits() || (va.is_nan() && vb.is_nan()),
                        "mismatch at {i}: {va} vs {vb}"
                    );
                }
            }
            other => panic!("unexpected buffers: {other:?}"),
        }
    }

    #[test]
    fn plans_physical_order_dedups_and_tracks_merge_extra_bytes() {
        let sharding = test_sharding(ShardIndexLocation::End, 4, true);
        let index_len = sharding.index_byte_len.unwrap();
        // Deliberately non-monotonic physical offsets with a 10-byte gap between slot 2 and slot 0:
        // slot 2: [0, 50), slot 0: [60, 100), slot 1: EMPTY, slot 3: [200, 240)
        let slots = [
            (60, 40),
            (EMPTY_SLOT_SENTINEL, EMPTY_SLOT_SENTINEL),
            (0, 50),
            (200, 40),
        ];
        let raw_idx = make_synthetic_index(&sharding, &slots, Endianness::Little, true);
        let obj_size = 240 + index_len;
        let idx = parse_shard_index(&sharding, &raw_idx, obj_size).unwrap();

        let requested = vec![
            vec![0, 3],
            vec![0, 1],
            vec![0, 0],
            vec![0, 2],
            vec![0, 0], // duplicate
        ];

        // Exact (no merge): ordered by physical offset (2, 0, 3), zero extra bytes.
        let exact = idx.plan_inner_ranges(&requested, 0).unwrap();
        assert_eq!(exact.empty_ordinals, vec![1]);
        assert_eq!(exact.ranges.len(), 3);
        assert_eq!(exact.ranges[0].physical_range, ByteRange::new(0, 50).unwrap());
        assert_eq!(exact.ranges[1].physical_range, ByteRange::new(60, 100).unwrap());
        assert_eq!(exact.ranges[2].physical_range, ByteRange::new(200, 240).unwrap());
        assert_eq!(exact.total_payload_bytes, 130);
        assert_eq!(exact.total_extra_bytes, 0);
        assert_eq!(exact.total_wire_bytes, 130);

        // Merge gaps <= 16 bytes: merges slot 2 [0,50) and slot 0 [60,100) into [0,100) with 10 extra bytes.
        let merged = idx.plan_inner_ranges(&requested, 16).unwrap();
        assert_eq!(merged.ranges.len(), 2);
        assert_eq!(merged.ranges[0].physical_range, ByteRange::new(0, 100).unwrap());
        assert_eq!(merged.ranges[0].payload_bytes, 90);
        assert_eq!(merged.ranges[0].extra_bytes, 10);
        assert_eq!(merged.ranges[1].physical_range, ByteRange::new(200, 240).unwrap());
        assert_eq!(merged.total_payload_bytes, 130);
        assert_eq!(merged.total_extra_bytes, 10);
        assert_eq!(merged.total_wire_bytes, 140);
    }

    #[test]
    fn rejects_invalid_sentinels_overlaps_bounds_and_missing_wn3_shard() {
        let end_sharding = test_sharding(ShardIndexLocation::End, 2, true);
        let idx_len = end_sharding.index_byte_len.unwrap();
        let obj_size = 100 + idx_len;

        // Half-empty sentinel -> CorruptData.
        let half = make_synthetic_index(&end_sharding, &[(EMPTY_SLOT_SENTINEL, 10), (0, 20)], Endianness::Little, true);
        assert_eq!(
            parse_shard_index(&end_sharding, &half, obj_size).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Slot overlapping End index -> CorruptData.
        let overlap_idx = make_synthetic_index(&end_sharding, &[(90, 20), (0, 10)], Endianness::Little, true);
        assert_eq!(
            parse_shard_index(&end_sharding, &overlap_idx, obj_size).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Two overlapping present slots -> CorruptData.
        let overlap_slots = make_synthetic_index(&end_sharding, &[(0, 30), (20, 30)], Endianness::Little, true);
        assert_eq!(
            parse_shard_index(&end_sharding, &overlap_slots, obj_size).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Slot overlapping Start index -> CorruptData.
        let start_sharding = test_sharding(ShardIndexLocation::Start, 2, false);
        let start_overlap = make_synthetic_index(&start_sharding, &[(0, 10), (40, 10)], Endianness::Little, false);
        assert_eq!(
            parse_shard_index(&start_sharding, &start_overlap, 100 + start_sharding.index_byte_len.unwrap())
                .unwrap_err()
                .code(),
            ErrorCode::CorruptData
        );

        // Truncated index -> CorruptData.
        assert_eq!(
            parse_shard_index(&end_sharding, &half[..10], obj_size).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Missing object smaller than index -> CorruptData.
        assert_eq!(
            shard_index_byte_range(&end_sharding, idx_len - 1).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Expected published WN3 shard absence is Unavailable, generic is Ok(()).
        assert_eq!(
            classify_missing_shard_object(true).unwrap_err().code(),
            ErrorCode::Unavailable
        );
        assert!(classify_missing_shard_object(false).is_ok());
    }
}
