//! Independent full-decode comparison tests for validated Blosc 1 LZ4 partial block decoding (T030).

use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::api::{ArrayToBytesCodecTraits, CodecOptions};
use zarrs::array::codec::bytes_to_bytes::blosc::{
    BloscCompressionLevel, BloscCompressor, BloscShuffleMode,
};
use zarrs::array::codec::{BloscCodec, BytesCodec, CodecChain};
use zarrs::array::{ArrayBytes, DataType, FillValue};
use zarrs::metadata::Endianness;
use zarrzuela_core::codecs::blosc::{
    BLOSC_COMPRESSOR_LZ4, BLOSC_DOBITSHUFFLE, BLOSC_DOSHUFFLE, BLOSC_HEADER_BYTES, BLOSC_MEMCPYED,
    BLOSC_VERSION_FORMAT, BloscParseOutcome, decode_blosc_block, parse_blosc_directory,
    required_blocks_for_byte_ranges,
};
use zarrzuela_core::model::ErrorCode;
use zarrzuela_core::store::ByteRange;

fn blosc_f32_chain(
    compressor: BloscCompressor,
    shuffle: BloscShuffleMode,
    typesize: usize,
    blocksize: usize,
) -> CodecChain {
    let blosc = BloscCodec::new(
        compressor,
        BloscCompressionLevel::try_from(5u8).unwrap(),
        Some(blocksize),
        shuffle,
        Some(typesize),
    )
    .unwrap();
    CodecChain::new(
        vec![],
        Arc::new(BytesCodec::new(Some(Endianness::Little))),
        vec![Arc::new(blosc)],
    )
}

fn encode_with_zarrs(
    values: &[f32],
    compressor: BloscCompressor,
    shuffle: BloscShuffleMode,
    typesize: usize,
    blocksize: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let chain = blosc_f32_chain(compressor, shuffle, typesize, blocksize);
    let shape = [NonZeroU64::new(values.len() as u64).unwrap()];
    let bytes = ArrayBytes::new_flen(raw.clone());
    let opts = CodecOptions::default().with_concurrent_target(1);
    let encoded = chain
        .encode(
            bytes,
            &shape,
            &DataType::new(zarrs::array::data_type::Float32DataType),
            &FillValue::from(0.0f32),
            &opts,
        )
        .unwrap()
        .into_owned();
    (raw, encoded)
}

fn decode_with_zarrs(encoded: &[u8], num_f32: usize) -> Vec<u8> {
    let chain = blosc_f32_chain(BloscCompressor::LZ4, BloscShuffleMode::Shuffle, 4, 0);
    let shape = [NonZeroU64::new(num_f32 as u64).unwrap()];
    let opts = CodecOptions::default().with_concurrent_target(1);
    chain
        .decode(
            encoded.to_vec().into(),
            &shape,
            &DataType::new(zarrs::array::data_type::Float32DataType),
            &FillValue::from(0.0f32),
            &opts,
        )
        .unwrap()
        .into_fixed()
        .unwrap()
        .into_owned()
}

/// Builds a c-blosc v1 LZ4 byte-shuffled `typesize == 4` frame with an explicit `blocksize`
/// (since pure-Rust `blusc` inside `zarrs` overrides `blocksize` with auto-sizing on encode).
fn encode_blosc1_lz4_explicit_blocksize(raw: &[u8], blocksize: usize) -> Vec<u8> {
    let typesize = 4usize;
    assert_eq!(raw.len() % typesize, 0);
    assert_eq!(blocksize % typesize, 0);

    let nbytes = raw.len();
    let nblocks = nbytes.div_ceil(blocksize);
    let dir_len = BLOSC_HEADER_BYTES + nblocks * 4;
    let mut out = vec![0u8; dir_len];

    for b in 0..nblocks {
        let start = b * blocksize;
        let end = (start + blocksize).min(nbytes);
        let blk = &raw[start..end];
        let decoded_len = blk.len();
        let is_leftover = decoded_len < blocksize;

        // Byte-shuffle blk into 4 lane planes.
        let nelems = decoded_len / typesize;
        let mut shuffled = vec![0u8; decoded_len];
        for i in 0..nelems {
            for j in 0..typesize {
                shuffled[j * nelems + i] = blk[i * typesize + j];
            }
        }

        let bstart = out.len() as i32;
        let off = BLOSC_HEADER_BYTES + b * 4;
        out[off..off + 4].copy_from_slice(&bstart.to_le_bytes());

        let (nsplits, split_len) = if is_leftover {
            (1usize, decoded_len)
        } else {
            (typesize, decoded_len / typesize)
        };

        for s in 0..nsplits {
            let src = &shuffled[s * split_len..(s + 1) * split_len];
            let compressed = lz4_flex::block::compress(src);
            if compressed.len() < split_len {
                out.extend_from_slice(&(compressed.len() as i32).to_le_bytes());
                out.extend_from_slice(&compressed);
            } else {
                // Raw/uncompressed split stored verbatim when LZ4 does not shrink it.
                out.extend_from_slice(&(split_len as i32).to_le_bytes());
                out.extend_from_slice(src);
            }
        }
    }

    let flags = BLOSC_DOSHUFFLE | (BLOSC_COMPRESSOR_LZ4 << 5);
    out[0] = BLOSC_VERSION_FORMAT;
    out[1] = 1; // BLOSC_LZ4_VERSION_FORMAT
    out[2] = flags;
    out[3] = typesize as u8;
    out[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    out[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
    let total_cbytes = out.len() as i32;
    out[12..16].copy_from_slice(&total_cbytes.to_le_bytes());
    out
}

fn verify_all_blocks_match_full_decode(raw: &[u8], encoded: &[u8]) {
    // Independent oracle: zarrs full decode must agree with raw input.
    let zarrs_decoded = decode_with_zarrs(encoded, raw.len() / 4);
    assert_eq!(zarrs_decoded, raw, "zarrs full decode disagrees with raw input");

    let outcome = parse_blosc_directory(encoded, Some(encoded.len() as u64)).unwrap();
    let BloscParseOutcome::Ready(dir) = outcome else {
        panic!("expected BloscParseOutcome::Ready, got {outcome:?}");
    };
    assert_eq!(dir.header.nbytes as usize, raw.len());

    let mut reassembled = Vec::with_capacity(raw.len());
    for block in &dir.blocks {
        let start = block.physical_range.start as usize;
        let end = block.physical_range.end as usize;
        let decoded = decode_blosc_block(
            dir.header,
            block.logical_idx,
            &encoded[start..end],
            block.decoded_len,
        )
        .unwrap();
        assert_eq!(decoded.len(), block.decoded_len);
        reassembled.extend_from_slice(&decoded);
    }
    assert_eq!(reassembled, zarrs_decoded);
}

#[test]
fn matches_zarrs_full_decode_with_era5_short_final_blocks() {
    let blocksize = 524_288usize;

    // Case 1: 7 full 512 KiB blocks + exact 482,944-byte trailing block (ERA5 2m_temperature geometry).
    let total_bytes_1 = 7 * blocksize + 482_944;
    let raw_1: Vec<u8> = (0..(total_bytes_1 / 4))
        .flat_map(|i| (250.0f32 + ((i % 1024) as f32) * 0.03125).to_le_bytes())
        .collect();
    let encoded_1 = encode_blosc1_lz4_explicit_blocksize(&raw_1, blocksize);
    let BloscParseOutcome::Ready(dir_1) =
        parse_blosc_directory(&encoded_1, Some(encoded_1.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    assert_eq!(dir_1.blocks.len(), 8);
    assert_eq!(dir_1.blocks[7].decoded_len, 482_944);
    assert!(dir_1.blocks[7].is_leftover);
    verify_all_blocks_match_full_decode(&raw_1, &encoded_1);

    // Case 2: 3 full 512 KiB blocks + exact 43,136-byte trailing block (ERA5 temperature remainder).
    let total_bytes_2 = 3 * blocksize + 43_136;
    let raw_2: Vec<u8> = (0..(total_bytes_2 / 4))
        .flat_map(|i| {
            (210.0f32 + ((i % 721) as f32) * 0.0625 - ((i / 721) as f32) * 0.125).to_le_bytes()
        })
        .collect();
    let encoded_2 = encode_blosc1_lz4_explicit_blocksize(&raw_2, blocksize);
    let BloscParseOutcome::Ready(dir_2) =
        parse_blosc_directory(&encoded_2, Some(encoded_2.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    assert_eq!(dir_2.blocks.len(), 4);
    assert_eq!(dir_2.blocks[3].decoded_len, 43_136);
    assert!(dir_2.blocks[3].is_leftover);
    verify_all_blocks_match_full_decode(&raw_2, &encoded_2);

    // Case 3: Real zarrs/blusc-encoded multi-block chunk (with blusc's auto blocksize + leftover block).
    let values_3: Vec<f32> = (0..(total_bytes_1 / 4))
        .map(|i| 240.0 + ((i % 512) as f32) * 0.0625)
        .collect();
    let (raw_3, encoded_3) = encode_with_zarrs(
        &values_3,
        BloscCompressor::LZ4,
        BloscShuffleMode::Shuffle,
        4,
        blocksize,
    );
    let BloscParseOutcome::Ready(dir_3) =
        parse_blosc_directory(&encoded_3, Some(encoded_3.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    assert!(dir_3.blocks.len() > 1);
    assert!(dir_3.blocks.last().unwrap().is_leftover);
    verify_all_blocks_match_full_decode(&raw_3, &encoded_3);
}

#[test]
fn decodes_raw_incompressible_splits_identically() {
    let blocksize = 65_536usize;
    let total_bytes = blocksize * 2 + 4_096;
    // Construct block 0 compressible, block 1 with random low bytes so LZ4 emits raw splits
    // mixed with compressed upper-exponent splits, and leftover block 2 mixed.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut raw = Vec::with_capacity(total_bytes);
    for i in 0..(total_bytes / 4) {
        if i < blocksize / 4 {
            raw.extend_from_slice(&((i % 64) as f32 * 0.5).to_le_bytes());
        } else {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            raw.extend_from_slice(&((state as u32) & 0x3fff_ffff).to_le_bytes());
        }
    }
    let encoded = encode_blosc1_lz4_explicit_blocksize(&raw, blocksize);
    // Confirm block 1 actually contains at least one raw split (csize == split_len).
    let BloscParseOutcome::Ready(dir) =
        parse_blosc_directory(&encoded, Some(encoded.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    let b1 = dir.block(1).unwrap();
    let b1_slice = &encoded[b1.physical_range.start as usize..b1.physical_range.end as usize];
    let split_len = blocksize / 4;
    let mut cursor = 0usize;
    let mut saw_raw = false;
    for _ in 0..4 {
        let csize = i32::from_le_bytes(b1_slice[cursor..cursor + 4].try_into().unwrap()) as usize;
        if csize == split_len {
            saw_raw = true;
        }
        cursor += 4 + csize;
    }
    assert!(saw_raw, "expected at least one raw/uncompressed split in block 1");
    verify_all_blocks_match_full_decode(&raw, &encoded);
}

#[test]
fn handles_non_monotonic_physical_bstarts_and_short_prefix_retry() {
    let blocksize = 32_768usize;
    let total_bytes = blocksize * 4;
    let raw: Vec<u8> = (0..(total_bytes / 4))
        .flat_map(|i| ((i as f32) * 0.25 + ((i / 256) as f32) * 10.0).to_le_bytes())
        .collect();
    let encoded = encode_blosc1_lz4_explicit_blocksize(&raw, blocksize);
    let BloscParseOutcome::Ready(dir) =
        parse_blosc_directory(&encoded, Some(encoded.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    assert_eq!(dir.blocks.len(), 4);

    // Short prefix containing header + only 1 bstart requests exact remaining length.
    let partial = parse_blosc_directory(&encoded[..20], Some(encoded.len() as u64)).unwrap();
    match partial {
        BloscParseOutcome::NeedMoreDirectoryBytes {
            required_prefix_len,
            ..
        } => assert_eq!(required_prefix_len, BLOSC_HEADER_BYTES + 4 * 4),
        other => panic!("expected NeedMoreDirectoryBytes, got {other:?}"),
    }

    // Physically permute block order and update bstarts accordingly.
    let dir_end = dir.header.directory_len().unwrap();
    let mut permuted = encoded[..dir_end].to_vec();
    let order = [2usize, 0, 3, 1];
    for &logical_idx in &order {
        let b = dir.block(logical_idx).unwrap();
        let new_start = permuted.len() as i32;
        let off = BLOSC_HEADER_BYTES + logical_idx * 4;
        permuted[off..off + 4].copy_from_slice(&new_start.to_le_bytes());
        permuted.extend_from_slice(&encoded[b.physical_range.start as usize..b.physical_range.end as usize]);
    }
    assert_eq!(permuted.len(), encoded.len());
    verify_all_blocks_match_full_decode(&raw, &permuted);

    // Confirm required_blocks_for_byte_ranges sorts by physical offset and coalesces overlaps.
    let BloscParseOutcome::Ready(perm_dir) =
        parse_blosc_directory(&permuted, Some(permuted.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    let reqs = [
        ByteRange::new(0, 16).unwrap(),
        ByteRange::new(8, 32).unwrap(),
        ByteRange::new(blocksize as u64 * 2, blocksize as u64 * 2 + 12).unwrap(),
    ];
    let selected = required_blocks_for_byte_ranges(&perm_dir, &reqs).unwrap();
    assert_eq!(selected.len(), 2);
    assert_eq!(selected[0].logical_block_idx, 2);
    assert_eq!(selected[1].logical_block_idx, 0);
    assert_eq!(selected[1].local_ranges, vec![ByteRange::new(0, 32).unwrap()]);
}

#[test]
fn rejects_corrupt_frames_and_falls_back_for_valid_unsupported_variants() {
    let blocksize = 16_384usize;
    let raw: Vec<u8> = (0..(blocksize * 2 / 4))
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let encoded = encode_blosc1_lz4_explicit_blocksize(&raw, blocksize);

    // 1. Overlapping/duplicate bstarts -> CorruptData.
    let mut dup = encoded.clone();
    let first_start = dup[16..20].to_vec();
    dup[20..24].copy_from_slice(&first_start);
    assert_eq!(
        parse_blosc_directory(&dup, Some(dup.len() as u64)).unwrap_err().code(),
        ErrorCode::CorruptData
    );

    // 2. Out-of-bounds bstarts -> CorruptData.
    let mut oob = encoded.clone();
    oob[16..20].copy_from_slice(&((encoded.len() as i32) + 10).to_le_bytes());
    assert_eq!(
        parse_blosc_directory(&oob, Some(oob.len() as u64)).unwrap_err().code(),
        ErrorCode::CorruptData
    );

    // 3. Mismatched object size vs cbytes -> CorruptData.
    assert_eq!(
        parse_blosc_directory(&encoded, Some(encoded.len() as u64 + 1))
            .unwrap_err()
            .code(),
        ErrorCode::CorruptData
    );

    // 4. Zero blocksize -> CorruptData.
    let mut zero_bs = encoded.clone();
    zero_bs[8..12].copy_from_slice(&0i32.to_le_bytes());
    assert_eq!(
        parse_blosc_directory(&zero_bs, Some(zero_bs.len() as u64))
            .unwrap_err()
            .code(),
        ErrorCode::CorruptData
    );

    // 5. Truncated split and trailing unconsumed bytes -> CorruptData.
    let BloscParseOutcome::Ready(dir) =
        parse_blosc_directory(&encoded, Some(encoded.len() as u64)).unwrap()
    else {
        panic!("expected Ready");
    };
    let b0 = dir.block(0).unwrap();
    let b0_bytes = &encoded[b0.physical_range.start as usize..b0.physical_range.end as usize];
    assert_eq!(
        decode_blosc_block(dir.header, 0, &b0_bytes[..b0_bytes.len() - 1], b0.decoded_len)
            .unwrap_err()
            .code(),
        ErrorCode::CorruptData
    );
    let mut trailing = b0_bytes.to_vec();
    trailing.push(0xAA);
    assert_eq!(
        decode_blosc_block(dir.header, 0, &trailing, b0.decoded_len)
            .unwrap_err()
            .code(),
        ErrorCode::CorruptData
    );

    // 6. Valid unsupported variants return FallbackToFullDecode (NOT an error!).
    let values: Vec<f32> = (0..(blocksize * 2 / 4)).map(|i| i as f32).collect();
    let (_raw_zstd, enc_zstd) = encode_with_zarrs(
        &values,
        BloscCompressor::Zstd,
        BloscShuffleMode::Shuffle,
        4,
        blocksize,
    );
    assert!(matches!(
        parse_blosc_directory(&enc_zstd, Some(enc_zstd.len() as u64)).unwrap(),
        BloscParseOutcome::FallbackToFullDecode { .. }
    ));

    let (_raw_bit, enc_bit) = encode_with_zarrs(
        &values,
        BloscCompressor::LZ4,
        BloscShuffleMode::BitShuffle,
        4,
        blocksize,
    );
    assert!(matches!(
        parse_blosc_directory(&enc_bit, Some(enc_bit.len() as u64)).unwrap(),
        BloscParseOutcome::FallbackToFullDecode { .. }
    ));

    // Real zarrs/blusc BLOSC_MEMCPYED incompressible chunk returns FallbackToFullDecode.
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let uncomp_vals: Vec<f32> = (0..8192)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            f32::from_bits(rng as u32)
        })
        .collect();
    let (_raw_mc, enc_mc) = encode_with_zarrs(
        &uncomp_vals,
        BloscCompressor::LZ4,
        BloscShuffleMode::Shuffle,
        4,
        blocksize,
    );
    assert!(matches!(
        parse_blosc_directory(&enc_mc, Some(enc_mc.len() as u64)).unwrap(),
        BloscParseOutcome::FallbackToFullDecode { .. }
    ));

    // Bitshuffle flag header check + synthetic BLOSC_MEMCPYED frame check.
    let mut bit_flag = encoded.clone();
    bit_flag[2] = BLOSC_DOBITSHUFFLE | (BLOSC_COMPRESSOR_LZ4 << 5);
    assert!(matches!(
        parse_blosc_directory(&bit_flag, Some(bit_flag.len() as u64)).unwrap(),
        BloscParseOutcome::FallbackToFullDecode { .. }
    ));

    let payload_len = 64u32;
    let mut memcpy_frame = vec![0u8; BLOSC_HEADER_BYTES + payload_len as usize];
    memcpy_frame[0] = BLOSC_VERSION_FORMAT;
    memcpy_frame[1] = 1;
    memcpy_frame[2] = BLOSC_MEMCPYED | BLOSC_DOSHUFFLE;
    memcpy_frame[3] = 4;
    memcpy_frame[4..8].copy_from_slice(&payload_len.to_le_bytes());
    memcpy_frame[8..12].copy_from_slice(&payload_len.to_le_bytes());
    memcpy_frame[12..16].copy_from_slice(&(payload_len + BLOSC_HEADER_BYTES as u32).to_le_bytes());
    assert!(matches!(
        parse_blosc_directory(&memcpy_frame, Some(memcpy_frame.len() as u64)).unwrap(),
        BloscParseOutcome::FallbackToFullDecode { .. }
    ));
}
