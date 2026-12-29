//! Validated Blosc 1 header/directory parsing and bounded LZ4 split decoding.
//!
//! Specializes ERA5-compatible Blosc 1 frames (format version 2, LZ4 compressor,
//! byte-shuffle, `typesize == 4`) so partial byte-range scans can decode individual
//! physical blocks without reading whole objects. Valid unsupported variants return
//! [`BloscParseOutcome::FallbackToFullDecode`] so callers fall back to `zarrs`.
//! Corrupt framing always returns `Err(ErrorCode::CorruptData)`.

use std::collections::BTreeMap;

use crate::model::ZarrzuelaError;
use crate::store::ByteRange;

/// Fixed size of the Blosc 1 chunk header in bytes.
pub const BLOSC_HEADER_BYTES: usize = 16;

/// Standard Blosc 1 chunk format version (`BLOSC_VERSION_FORMAT`).
pub const BLOSC_VERSION_FORMAT: u8 = 2;

/// Blosc 1 header flag: byte shuffle enabled.
pub const BLOSC_DOSHUFFLE: u8 = 0x01;

/// Blosc 1 header flag: payload is stored verbatim (`memcpy`'d) with no `bstarts` directory.
pub const BLOSC_MEMCPYED: u8 = 0x02;

/// Blosc 1 header flag: bit shuffle enabled.
pub const BLOSC_DOBITSHUFFLE: u8 = 0x04;

/// Blosc 1 header flag: disable block splitting into `typesize` streams.
pub const BLOSC_NOSPLIT: u8 = 0x10;

/// Blosc 1 compressor code for LZ4 / LZ4HC (`(flags & 0xe0) >> 5`).
pub const BLOSC_COMPRESSOR_LZ4: u8 = 1;

/// Maximum sane decoded chunk size accepted by Blosc 1 (`i32::MAX`).
const MAX_BLOSC_BYTES: u64 = i32::MAX as u64;

/// Parsed 16-byte Blosc 1 chunk header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscHeader {
    pub version: u8,
    pub versionlz: u8,
    pub flags: u8,
    pub typesize: u8,
    pub nbytes: u32,
    pub blocksize: u32,
    pub cbytes: u32,
}

impl BloscHeader {
    /// Returns the number of logical blocks in this frame.
    #[must_use]
    pub const fn nblocks(self) -> usize {
        if self.nbytes == 0 {
            return 0;
        }
        (self.nbytes as usize).div_ceil(self.blocksize as usize)
    }

    /// Returns the total prefix length (`16 + 4 * nblocks`) needed to read the header and `bstarts`.
    pub fn directory_len(self) -> Result<usize, ZarrzuelaError> {
        if self.is_memcpyed() {
            return Ok(BLOSC_HEADER_BYTES);
        }
        let bstarts_bytes = self.nblocks().checked_mul(4).ok_or_else(|| {
            ZarrzuelaError::corrupt_data("Blosc bstarts directory size overflows usize")
        })?;
        BLOSC_HEADER_BYTES.checked_add(bstarts_bytes).ok_or_else(|| {
            ZarrzuelaError::corrupt_data("Blosc directory length overflows usize")
        })
    }

    #[must_use]
    pub const fn is_memcpyed(self) -> bool {
        (self.flags & BLOSC_MEMCPYED) != 0
    }

    #[must_use]
    pub const fn has_byte_shuffle(self) -> bool {
        (self.flags & BLOSC_DOSHUFFLE) != 0
    }

    #[must_use]
    pub const fn has_bit_shuffle(self) -> bool {
        (self.flags & BLOSC_DOBITSHUFFLE) != 0
    }

    #[must_use]
    pub const fn is_nosplit(self) -> bool {
        (self.flags & BLOSC_NOSPLIT) != 0
    }

    #[must_use]
    pub const fn compressor_code(self) -> u8 {
        (self.flags & 0xe0) >> 5
    }

    /// Returns the exact decoded byte length of `logical_block_idx`.
    pub fn block_decoded_len(self, logical_block_idx: usize) -> Result<usize, ZarrzuelaError> {
        let nblocks = self.nblocks();
        if logical_block_idx >= nblocks {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc logical block index {logical_block_idx} out of range (nblocks={nblocks})"
            )));
        }
        let bs = self.blocksize as usize;
        if logical_block_idx + 1 == nblocks {
            let prior = logical_block_idx.checked_mul(bs).ok_or_else(|| {
                ZarrzuelaError::corrupt_data("Blosc block offset overflow")
            })?;
            Ok((self.nbytes as usize) - prior)
        } else {
            Ok(bs)
        }
    }

    /// Returns `true` if `logical_block_idx` is a short trailing block (`decoded_len < blocksize`).
    pub fn is_leftover_block(self, logical_block_idx: usize) -> Result<bool, ZarrzuelaError> {
        let decoded = self.block_decoded_len(logical_block_idx)?;
        Ok(decoded < self.blocksize as usize)
    }
}

/// Physical byte interval for one logical Blosc block derived from sorted `bstarts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscBlockInfo {
    pub logical_idx: usize,
    pub physical_range: ByteRange,
    pub decoded_len: usize,
    pub is_leftover: bool,
}

/// Validated Blosc 1 directory mapping logical block indices to disjoint physical byte spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloscDirectory {
    pub header: BloscHeader,
    pub blocks: Vec<BloscBlockInfo>,
}

impl BloscDirectory {
    /// Looks up physical interval and decoded size metadata for `logical_block_idx`.
    pub fn block(&self, logical_block_idx: usize) -> Result<BloscBlockInfo, ZarrzuelaError> {
        self.blocks.get(logical_block_idx).copied().ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "Blosc logical block index {logical_block_idx} out of range"
            ))
        })
    }
}

/// Selected logical block and its physical span for a set of logical byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalBlockSelection {
    pub logical_block_idx: usize,
    pub physical_range: ByteRange,
    pub expected_decoded_len: usize,
    /// Half-open byte ranges inside the block's decoded buffer `[0, expected_decoded_len)`.
    pub local_ranges: Vec<ByteRange>,
}

/// Outcome of inspecting a Blosc 1 prefix buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BloscParseOutcome {
    /// The caller must fetch additional prefix bytes up to `required_prefix_len` and retry,
    /// reusing the bytes already downloaded.
    NeedMoreDirectoryBytes {
        required_prefix_len: usize,
        header: BloscHeader,
    },
    /// Valid Blosc frame outside the partial LZ4 byte-shuffle `typesize == 4` fast path.
    /// Callers should fall back cleanly to the `zarrs` full-decode path.
    FallbackToFullDecode {
        reason: &'static str,
        header: BloscHeader,
    },
    /// Fully validated Blosc directory ready for partial block range reads and decoding.
    Ready(BloscDirectory),
}

/// Parses and validates the 16-byte Blosc 1 header against an optional known object length.
pub fn parse_blosc_header(
    prefix: &[u8],
    object_size_bytes: Option<u64>,
) -> Result<BloscHeader, ZarrzuelaError> {
    if prefix.len() < BLOSC_HEADER_BYTES {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc header truncated: got {} bytes, need {BLOSC_HEADER_BYTES}",
            prefix.len()
        )));
    }

    let version = prefix[0];
    let versionlz = prefix[1];
    let flags = prefix[2];
    let typesize = prefix[3];
    let nbytes_i32 = i32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
    let blocksize_i32 = i32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
    let cbytes_i32 = i32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]);

    if version == 0 || version > 4 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "invalid Blosc header format version {version}"
        )));
    }
    if typesize == 0 {
        return Err(ZarrzuelaError::corrupt_data(
            "invalid Blosc header typesize 0",
        ));
    }
    if nbytes_i32 < 0 || blocksize_i32 <= 0 || cbytes_i32 < BLOSC_HEADER_BYTES as i32 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "invalid Blosc header lengths: nbytes={nbytes_i32}, blocksize={blocksize_i32}, cbytes={cbytes_i32}"
        )));
    }

    let nbytes = nbytes_i32 as u32;
    let blocksize = blocksize_i32 as u32;
    let cbytes = cbytes_i32 as u32;

    if u64::from(nbytes) > MAX_BLOSC_BYTES || u64::from(cbytes) > MAX_BLOSC_BYTES {
        return Err(ZarrzuelaError::corrupt_data(
            "Blosc header length exceeds signed 32-bit maximum",
        ));
    }

    if let Some(obj_len) = object_size_bytes
        && u64::from(cbytes) != obj_len
    {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc header cbytes ({cbytes}) does not match object size ({obj_len})"
        )));
    }

    if (flags & BLOSC_MEMCPYED) != 0 {
        let expected_cbytes = u64::from(nbytes).checked_add(BLOSC_HEADER_BYTES as u64);
        if expected_cbytes != Some(u64::from(cbytes)) {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc memcpyed frame cbytes ({cbytes}) != header + nbytes ({})",
                u64::from(nbytes) + BLOSC_HEADER_BYTES as u64
            )));
        }
    }

    Ok(BloscHeader {
        version,
        versionlz,
        flags,
        typesize,
        nbytes,
        blocksize,
        cbytes,
    })
}

/// Inspects a Blosc 1 prefix (e.g. initial 4 KiB read), validates eligibility and
/// directory integrity, and derives disjoint physical intervals from sorted `bstarts`.
pub fn parse_blosc_directory(
    prefix: &[u8],
    object_size_bytes: Option<u64>,
) -> Result<BloscParseOutcome, ZarrzuelaError> {
    let header = parse_blosc_header(prefix, object_size_bytes)?;

    if header.version != BLOSC_VERSION_FORMAT {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "unsupported Blosc format version",
            header,
        });
    }
    if header.is_memcpyed() {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "Blosc memcpyed frame does not use compressed block directory",
            header,
        });
    }
    if header.nbytes == 0 {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "empty Blosc frame",
            header,
        });
    }
    if header.compressor_code() != BLOSC_COMPRESSOR_LZ4 {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "Blosc compressor is not LZ4",
            header,
        });
    }
    if header.has_bit_shuffle() || !header.has_byte_shuffle() {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "Blosc shuffle mode is not byte shuffle",
            header,
        });
    }
    if header.typesize != 4 {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "Blosc typesize is not 4",
            header,
        });
    }
    if !(header.blocksize as usize).is_multiple_of(header.typesize as usize) {
        return Ok(BloscParseOutcome::FallbackToFullDecode {
            reason: "Blosc blocksize is not divisible by typesize",
            header,
        });
    }

    let dir_len = header.directory_len()?;
    if dir_len > header.cbytes as usize {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc directory length ({dir_len}) exceeds cbytes ({})",
            header.cbytes
        )));
    }
    if prefix.len() < dir_len {
        return Ok(BloscParseOutcome::NeedMoreDirectoryBytes {
            required_prefix_len: dir_len,
            header,
        });
    }

    let nblocks = header.nblocks();
    let cbytes_u64 = u64::from(header.cbytes);
    let dir_end_u64 = dir_len as u64;

    let mut sorted_starts: Vec<(u64, usize)> = Vec::with_capacity(nblocks);
    for logical_idx in 0..nblocks {
        let off = BLOSC_HEADER_BYTES + logical_idx * 4;
        let raw_start = i32::from_le_bytes([
            prefix[off],
            prefix[off + 1],
            prefix[off + 2],
            prefix[off + 3],
        ]);
        if raw_start < 0 {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_idx} has negative start offset {raw_start}"
            )));
        }
        let phys_start = raw_start as u64;
        if phys_start < dir_end_u64 || phys_start >= cbytes_u64 {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_idx} start offset {phys_start} outside [{dir_end_u64}, {cbytes_u64})"
            )));
        }
        sorted_starts.push((phys_start, logical_idx));
    }

    // Derive physical ends by sorting physical offsets ascending (never assume logical == physical).
    sorted_starts.sort_unstable_by_key(|&(start, _)| start);
    for pair in sorted_starts.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "overlapping Blosc block start offset {} for blocks {} and {}",
                pair[0].0, pair[0].1, pair[1].1
            )));
        }
    }

    // Confirm the first physical block starts at or after the directory and no gap exceeds cbytes.
    let mut blocks: Vec<Option<BloscBlockInfo>> = vec![None; nblocks];
    for (rank, &(phys_start, logical_idx)) in sorted_starts.iter().enumerate() {
        let phys_end = if rank + 1 < sorted_starts.len() {
            sorted_starts[rank + 1].0
        } else {
            cbytes_u64
        };
        let physical_range = ByteRange::new(phys_start, phys_end).map_err(|_| {
            ZarrzuelaError::corrupt_data(format!(
                "invalid Blosc physical block range [{phys_start}, {phys_end}) for block {logical_idx}"
            ))
        })?;
        let decoded_len = header.block_decoded_len(logical_idx)?;
        let is_leftover = decoded_len < header.blocksize as usize;
        blocks[logical_idx] = Some(BloscBlockInfo {
            logical_idx,
            physical_range,
            decoded_len,
            is_leftover,
        });
    }

    let resolved: Vec<BloscBlockInfo> = blocks
        .into_iter()
        .map(|entry| {
            entry.ok_or_else(|| ZarrzuelaError::corrupt_data("missing Blosc block entry"))
        })
        .collect::<Result<_, _>>()?;

    Ok(BloscParseOutcome::Ready(BloscDirectory {
        header,
        blocks: resolved,
    }))
}

/// Decodes a single physical Blosc 1 LZ4 byte-shuffled block into exact `expected_decoded_len`
/// little-endian bytes, enforcing split framing, bounded decompression, exact consumption,
/// and byte unshuffling.
pub fn decode_blosc_block(
    header: BloscHeader,
    logical_block_idx: usize,
    block_bytes: &[u8],
    expected_decoded_len: usize,
) -> Result<Vec<u8>, ZarrzuelaError> {
    if header.version != BLOSC_VERSION_FORMAT
        || header.is_memcpyed()
        || header.compressor_code() != BLOSC_COMPRESSOR_LZ4
        || header.has_bit_shuffle()
        || !header.has_byte_shuffle()
        || header.typesize != 4
    {
        return Err(ZarrzuelaError::unsupported_layout(
            "Blosc block is not eligible for LZ4 byte-shuffle partial decoding",
        ));
    }

    let header_expected = header.block_decoded_len(logical_block_idx)?;
    if expected_decoded_len != header_expected {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc block {logical_block_idx} expected decoded length {expected_decoded_len} disagrees with header ({header_expected})"
        )));
    }

    let typesize = header.typesize as usize;
    let is_leftover = expected_decoded_len < header.blocksize as usize;
    let dont_split = header.is_nosplit() || is_leftover || !expected_decoded_len.is_multiple_of(typesize);

    let (nsplits, split_decoded_len) = if dont_split {
        (1usize, expected_decoded_len)
    } else {
        (typesize, expected_decoded_len / typesize)
    };

    let mut shuffled = Vec::new();
    shuffled.try_reserve_exact(expected_decoded_len).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "unable to reserve {expected_decoded_len} bytes for decoded Blosc block"
        ))
    })?;

    let mut cursor = 0usize;
    for split_idx in 0..nsplits {
        let len_end = cursor.checked_add(4).ok_or_else(|| {
            ZarrzuelaError::corrupt_data("Blosc split length offset overflow")
        })?;
        if len_end > block_bytes.len() {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_block_idx} split {split_idx} header truncated"
            )));
        }
        let csize_i32 = i32::from_le_bytes([
            block_bytes[cursor],
            block_bytes[cursor + 1],
            block_bytes[cursor + 2],
            block_bytes[cursor + 3],
        ]);
        cursor = len_end;

        if csize_i32 <= 0 {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_block_idx} split {split_idx} has invalid csize {csize_i32}"
            )));
        }
        let csize = csize_i32 as usize;
        if csize > split_decoded_len {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_block_idx} split {split_idx} csize {csize} exceeds decoded split size {split_decoded_len}"
            )));
        }

        let payload_end = cursor.checked_add(csize).ok_or_else(|| {
            ZarrzuelaError::corrupt_data("Blosc split payload offset overflow")
        })?;
        if payload_end > block_bytes.len() {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "Blosc block {logical_block_idx} split {split_idx} payload truncated: need {csize} bytes, have {}",
                block_bytes.len() - cursor
            )));
        }
        let src = &block_bytes[cursor..payload_end];
        cursor = payload_end;

        if csize == split_decoded_len {
            // Raw/uncompressed split stored verbatim.
            shuffled.extend_from_slice(src);
        } else {
            let decompressed =
                lz4_flex::block::decompress(src, split_decoded_len).map_err(|err| {
                    ZarrzuelaError::corrupt_data(format!(
                        "Blosc block {logical_block_idx} split {split_idx} LZ4 decode failed: {err}"
                    ))
                })?;
            if decompressed.len() != split_decoded_len {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "Blosc block {logical_block_idx} split {split_idx} LZ4 output length {} != expected {split_decoded_len}",
                    decompressed.len()
                )));
            }
            shuffled.extend_from_slice(&decompressed);
        }
    }

    if cursor != block_bytes.len() {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc block {logical_block_idx} has {} trailing unconsumed bytes",
            block_bytes.len() - cursor
        )));
    }
    if shuffled.len() != expected_decoded_len {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc block {logical_block_idx} decoded length {} != expected {expected_decoded_len}",
            shuffled.len()
        )));
    }

    byte_unshuffle(&shuffled, typesize)
}

/// Maps requested logical decoded byte ranges to unique required Blosc blocks,
/// ordered by physical byte offset for efficient range coalescing/fetching.
pub fn required_blocks_for_byte_ranges(
    directory: &BloscDirectory,
    logical_byte_ranges: &[ByteRange],
) -> Result<Vec<LogicalBlockSelection>, ZarrzuelaError> {
    let nbytes = u64::from(directory.header.nbytes);
    let bs = u64::from(directory.header.blocksize);

    let mut per_block: BTreeMap<usize, Vec<ByteRange>> = BTreeMap::new();
    for &req in logical_byte_ranges {
        if req.end > nbytes {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "requested logical byte range {req} exceeds decoded frame length {nbytes}"
            )));
        }
        let first_block = (req.start / bs) as usize;
        let last_block = (req.last_inclusive() / bs) as usize;
        for block_idx in first_block..=last_block {
            let block_start = (block_idx as u64) * bs;
            let info = directory.block(block_idx)?;
            let block_end = block_start + info.decoded_len as u64;
            let local_start = req.start.max(block_start) - block_start;
            let local_end = req.end.min(block_end) - block_start;
            let local = ByteRange::new(local_start, local_end)?;
            per_block.entry(block_idx).or_default().push(local);
        }
    }

    let mut out = Vec::with_capacity(per_block.len());
    for (block_idx, mut locals) in per_block {
        let info = directory.block(block_idx)?;
        locals.sort_unstable_by_key(|r| (r.start, r.end));
        let mut merged: Vec<ByteRange> = Vec::with_capacity(locals.len());
        for range in locals {
            if let Some(last) = merged.last_mut()
                && range.start <= last.end
            {
                last.end = last.end.max(range.end);
            } else {
                merged.push(range);
            }
        }
        out.push(LogicalBlockSelection {
            logical_block_idx: block_idx,
            physical_range: info.physical_range,
            expected_decoded_len: info.decoded_len,
            local_ranges: merged,
        });
    }

    out.sort_unstable_by_key(|s| (s.physical_range.start, s.logical_block_idx));
    Ok(out)
}

/// Applies inverse Blosc byte shuffle for `typesize`-byte elements.
fn byte_unshuffle(shuffled: &[u8], typesize: usize) -> Result<Vec<u8>, ZarrzuelaError> {
    let total = shuffled.len();
    let nelems = total / typesize;
    let shuffled_len = nelems * typesize;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "unable to reserve {total} bytes for unshuffled Blosc block"
        ))
    })?;
    out.resize(total, 0);

    for j in 0..typesize {
        let lane = &shuffled[j * nelems..(j + 1) * nelems];
        for (i, &b) in lane.iter().enumerate() {
            out[i * typesize + j] = b;
        }
    }
    if shuffled_len < total {
        out[shuffled_len..].copy_from_slice(&shuffled[shuffled_len..]);
    }
    Ok(out)
}
