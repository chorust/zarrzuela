//! Zarr v2/v3 numeric decode using `zarrs`, enforcing single-threaded codec execution,
//! mask-before-scale semantics, padded-edge strides, and `MemoryPool` reservations.

pub mod blosc;
pub mod shard;

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::api::{ArrayToBytesCodecTraits, CodecOptions};
use zarrs::array::codec::{CodecChain, ShardingCodec};
use zarrs::array::{Array, ArrayBytes, DataType as ZarrsDataType, FillValue as ZarrsFillValue};
use zarrs::metadata::ArrayMetadata;
use zarrs::metadata::v3::ArrayMetadataV3;
use zarrs::storage::store::MemoryStore;

use crate::layout::{ArrayDescriptor, FillValue};
use crate::model::{DType, ZarrzuelaError};
use crate::planner::cost::ReadStrategy;
use crate::planner::era5::{Era5ObjectPlan, assemble_range_from_prefix};
use crate::runtime::{MemoryCategory, MemoryPool, MemoryReservation};
use crate::store::ByteRange;

/// Returns `zarrs` codec options pinned to a single thread so `zarrs`/rayon never spawns
/// nested decoder thread pools inside our bounded worker pool.
#[must_use]
pub fn single_threaded_codec_options() -> CodecOptions {
    CodecOptions::default().with_concurrent_target(1)
}

/// Converts an IEEE 754 binary16 bit pattern to `f32`, preserving zero, subnormals,
/// infinities, and NaNs without external dependencies or `unsafe`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal binary16 value.
            let mut m = mant;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // Infinity or quiet/signaling NaN.
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        // Normal finite value.
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Typed scalar value produced after missing-value masking and optional linear unpacking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TypedScalar {
    Null,
    Bool(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
}

impl TypedScalar {
    #[must_use]
    pub const fn is_null(self) -> bool {
        matches!(self, Self::Null)
    }

    /// Converts non-null numeric scalars to `f64` (returns `None` for `Null` and `Bool`).
    #[must_use]
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::Null | Self::Bool(_) => None,
            Self::Int8(v) => Some(f64::from(v)),
            Self::Int16(v) => Some(f64::from(v)),
            Self::Int32(v) => Some(f64::from(v)),
            Self::Int64(v) => Some(v as f64),
            Self::UInt8(v) => Some(f64::from(v)),
            Self::UInt16(v) => Some(f64::from(v)),
            Self::UInt32(v) => Some(f64::from(v)),
            Self::UInt64(v) => Some(v as f64),
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
        }
    }
}

/// Typed contiguous C-order buffer holding decoded native-endian elements for one unit.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedBuffer {
    Bool(Vec<bool>),
    Int8(Vec<i8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    UInt8(Vec<u8>),
    UInt16(Vec<u16>),
    UInt32(Vec<u32>),
    UInt64(Vec<u64>),
    Float16(Vec<u16>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
}

impl TypedBuffer {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Int8(_) => DType::Int8,
            Self::Int16(_) => DType::Int16,
            Self::Int32(_) => DType::Int32,
            Self::Int64(_) => DType::Int64,
            Self::UInt8(_) => DType::UInt8,
            Self::UInt16(_) => DType::UInt16,
            Self::UInt32(_) => DType::UInt32,
            Self::UInt64(_) => DType::UInt64,
            Self::Float16(_) => DType::Float16,
            Self::Float32(_) => DType::Float32,
            Self::Float64(_) => DType::Float64,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int8(v) => v.len(),
            Self::Int16(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt8(v) => v.len(),
            Self::UInt16(v) => v.len(),
            Self::UInt32(v) => v.len(),
            Self::UInt64(v) => v.len(),
            Self::Float16(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Serializes native-endian element bytes for authorized decoded-unit caching.
    #[must_use]
    pub fn to_ne_bytes(&self) -> Vec<u8> {
        match self {
            Self::Bool(v) => v.iter().map(|&b| u8::from(b)).collect(),
            Self::Int8(v) => v.iter().map(|&x| x as u8).collect(),
            Self::Int16(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::Int32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::Int64(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::UInt8(v) => v.clone(),
            Self::UInt16(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::UInt32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::UInt64(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::Float16(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::Float32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Self::Float64(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        }
    }

    /// Parses native-endian fixed bytes returned by `zarrs` into a typed buffer.
    fn from_ne_bytes(
        dtype: DType,
        bytes: &[u8],
        expected_elements: usize,
    ) -> Result<Self, ZarrzuelaError> {
        let width = dtype.byte_width();
        let expected_bytes = expected_elements
            .checked_mul(width)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("decoded buffer byte size overflow"))?;
        if bytes.len() != expected_bytes {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "decoded buffer size mismatch: got {} bytes, expected {expected_bytes} bytes",
                bytes.len()
            )));
        }
        Ok(match dtype {
            DType::Bool => Self::Bool(bytes.iter().map(|&b| b != 0).collect()),
            DType::Int8 => Self::Int8(bytes.iter().map(|&b| b as i8).collect()),
            DType::Int16 => Self::Int16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_ne_bytes)
                    .collect(),
            ),
            DType::Int32 => Self::Int32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_ne_bytes)
                    .collect(),
            ),
            DType::Int64 => Self::Int64(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(i64::from_ne_bytes)
                    .collect(),
            ),
            DType::UInt8 => Self::UInt8(bytes.to_vec()),
            DType::UInt16 => Self::UInt16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_ne_bytes)
                    .collect(),
            ),
            DType::UInt32 => Self::UInt32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect(),
            ),
            DType::UInt64 => Self::UInt64(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(u64::from_ne_bytes)
                    .collect(),
            ),
            DType::Float16 => Self::Float16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_ne_bytes)
                    .collect(),
            ),
            DType::Float32 => Self::Float32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_ne_bytes)
                    .collect(),
            ),
            DType::Float64 => Self::Float64(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_ne_bytes)
                    .collect(),
            ),
        })
    }

    /// Allocates a buffer filled with `fill_value` (or zero when `fill_value` is `None`).
    fn filled(
        dtype: DType,
        count: usize,
        fill_value: Option<&FillValue>,
    ) -> Result<Self, ZarrzuelaError> {
        Ok(match (dtype, fill_value) {
            (DType::Bool, Some(FillValue::Bool(b))) => Self::Bool(vec![*b; count]),
            (DType::Bool, None) => Self::Bool(vec![false; count]),
            (DType::Int8, Some(FillValue::Int(v))) => {
                let x = i8::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for int8"))
                })?;
                Self::Int8(vec![x; count])
            }
            (DType::Int8, None) => Self::Int8(vec![0; count]),
            (DType::Int16, Some(FillValue::Int(v))) => {
                let x = i16::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for int16"))
                })?;
                Self::Int16(vec![x; count])
            }
            (DType::Int16, None) => Self::Int16(vec![0; count]),
            (DType::Int32, Some(FillValue::Int(v))) => {
                let x = i32::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for int32"))
                })?;
                Self::Int32(vec![x; count])
            }
            (DType::Int32, None) => Self::Int32(vec![0; count]),
            (DType::Int64, Some(FillValue::Int(v))) => Self::Int64(vec![*v; count]),
            (DType::Int64, None) => Self::Int64(vec![0; count]),
            (DType::UInt8, Some(FillValue::UInt(v))) => {
                let x = u8::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for uint8"))
                })?;
                Self::UInt8(vec![x; count])
            }
            (DType::UInt8, None) => Self::UInt8(vec![0; count]),
            (DType::UInt16, Some(FillValue::UInt(v))) => {
                let x = u16::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for uint16"))
                })?;
                Self::UInt16(vec![x; count])
            }
            (DType::UInt16, None) => Self::UInt16(vec![0; count]),
            (DType::UInt32, Some(FillValue::UInt(v))) => {
                let x = u32::try_from(*v).map_err(|_| {
                    ZarrzuelaError::corrupt_data(format!("fill_value {v} out of range for uint32"))
                })?;
                Self::UInt32(vec![x; count])
            }
            (DType::UInt32, None) => Self::UInt32(vec![0; count]),
            (DType::UInt64, Some(FillValue::UInt(v))) => Self::UInt64(vec![*v; count]),
            (DType::UInt64, None) => Self::UInt64(vec![0; count]),
            (DType::Float16, Some(FillValue::Float(v))) => {
                let bits = f32_to_f16_bits(*v as f32);
                Self::Float16(vec![bits; count])
            }
            (DType::Float16, Some(FillValue::Int(v))) => {
                Self::Float16(vec![f32_to_f16_bits(*v as f32); count])
            }
            (DType::Float16, Some(FillValue::UInt(v))) => {
                Self::Float16(vec![f32_to_f16_bits(*v as f32); count])
            }
            (DType::Float16, None) => Self::Float16(vec![0; count]),
            (DType::Float32, Some(fv)) => {
                let val = fv.as_f64().ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("invalid fill_value type for float32")
                })?;
                Self::Float32(vec![val as f32; count])
            }
            (DType::Float32, None) => Self::Float32(vec![0.0; count]),
            (DType::Float64, Some(fv)) => {
                let val = fv.as_f64().ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("invalid fill_value type for float64")
                })?;
                Self::Float64(vec![val; count])
            }
            (DType::Float64, None) => Self::Float64(vec![0.0; count]),
            (dt, Some(fv)) => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "incompatible fill_value {fv:?} for dtype {dt:?}"
                )));
            }
        })
    }

    /// Extracts one element at flat index `idx`, masking declared missing values before
    /// applying any linear packing transform (`raw * scale_factor + add_offset`).
    fn extract_at(&self, idx: usize, descriptor: &ArrayDescriptor) -> TypedScalar {
        if self.matches_missing_at(idx, &descriptor.missing_values) {
            return TypedScalar::Null;
        }
        let raw = match self {
            Self::Bool(v) => TypedScalar::Bool(v[idx]),
            Self::Int8(v) => TypedScalar::Int8(v[idx]),
            Self::Int16(v) => TypedScalar::Int16(v[idx]),
            Self::Int32(v) => TypedScalar::Int32(v[idx]),
            Self::Int64(v) => TypedScalar::Int64(v[idx]),
            Self::UInt8(v) => TypedScalar::UInt8(v[idx]),
            Self::UInt16(v) => TypedScalar::UInt16(v[idx]),
            Self::UInt32(v) => TypedScalar::UInt32(v[idx]),
            Self::UInt64(v) => TypedScalar::UInt64(v[idx]),
            Self::Float16(v) => TypedScalar::Float32(f16_to_f32(v[idx])),
            Self::Float32(v) => TypedScalar::Float32(v[idx]),
            Self::Float64(v) => TypedScalar::Float64(v[idx]),
        };
        if let Some(packing) = descriptor.packing
            && let Some(raw_f64) = raw.as_f64()
        {
            return TypedScalar::Float64(packing.unpack(raw_f64));
        }
        raw
    }

    fn matches_missing_at(&self, idx: usize, missing_values: &[FillValue]) -> bool {
        if missing_values.is_empty() {
            return false;
        }
        match self {
            Self::Bool(v) => missing_values
                .iter()
                .any(|m| matches!(m, FillValue::Bool(b) if *b == v[idx])),
            Self::Int8(v) => matches_int_missing(i64::from(v[idx]), missing_values),
            Self::Int16(v) => matches_int_missing(i64::from(v[idx]), missing_values),
            Self::Int32(v) => matches_int_missing(i64::from(v[idx]), missing_values),
            Self::Int64(v) => matches_int_missing(v[idx], missing_values),
            Self::UInt8(v) => matches_uint_missing(u64::from(v[idx]), missing_values),
            Self::UInt16(v) => matches_uint_missing(u64::from(v[idx]), missing_values),
            Self::UInt32(v) => matches_uint_missing(u64::from(v[idx]), missing_values),
            Self::UInt64(v) => matches_uint_missing(v[idx], missing_values),
            Self::Float16(v) => matches_f32_missing(f16_to_f32(v[idx]), missing_values),
            Self::Float32(v) => matches_f32_missing(v[idx], missing_values),
            Self::Float64(v) => matches_f64_missing(v[idx], missing_values),
        }
    }

    fn copy_element_into(&self, dst: &mut Self, src_idx: usize, dst_idx: usize) {
        match (self, dst) {
            (Self::Bool(s), Self::Bool(d)) => d[dst_idx] = s[src_idx],
            (Self::Int8(s), Self::Int8(d)) => d[dst_idx] = s[src_idx],
            (Self::Int16(s), Self::Int16(d)) => d[dst_idx] = s[src_idx],
            (Self::Int32(s), Self::Int32(d)) => d[dst_idx] = s[src_idx],
            (Self::Int64(s), Self::Int64(d)) => d[dst_idx] = s[src_idx],
            (Self::UInt8(s), Self::UInt8(d)) => d[dst_idx] = s[src_idx],
            (Self::UInt16(s), Self::UInt16(d)) => d[dst_idx] = s[src_idx],
            (Self::UInt32(s), Self::UInt32(d)) => d[dst_idx] = s[src_idx],
            (Self::UInt64(s), Self::UInt64(d)) => d[dst_idx] = s[src_idx],
            (Self::Float16(s), Self::Float16(d)) => d[dst_idx] = s[src_idx],
            (Self::Float32(s), Self::Float32(d)) => d[dst_idx] = s[src_idx],
            (Self::Float64(s), Self::Float64(d)) => d[dst_idx] = s[src_idx],
            _ => unreachable!("mismatched TypedBuffer variants during inner extraction"),
        }
    }

    fn empty_with_len(dtype: DType, len: usize) -> Self {
        match dtype {
            DType::Bool => Self::Bool(vec![false; len]),
            DType::Int8 => Self::Int8(vec![0; len]),
            DType::Int16 => Self::Int16(vec![0; len]),
            DType::Int32 => Self::Int32(vec![0; len]),
            DType::Int64 => Self::Int64(vec![0; len]),
            DType::UInt8 => Self::UInt8(vec![0; len]),
            DType::UInt16 => Self::UInt16(vec![0; len]),
            DType::UInt32 => Self::UInt32(vec![0; len]),
            DType::UInt64 => Self::UInt64(vec![0; len]),
            DType::Float16 => Self::Float16(vec![0; len]),
            DType::Float32 => Self::Float32(vec![0.0; len]),
            DType::Float64 => Self::Float64(vec![0.0; len]),
        }
    }
}

fn matches_int_missing(value: i64, missing_values: &[FillValue]) -> bool {
    missing_values.iter().any(|m| match m {
        FillValue::Int(mv) => *mv == value,
        FillValue::UInt(mv) => i64::try_from(*mv).is_ok_and(|x| x == value),
        FillValue::Float(mv) => !mv.is_nan() && *mv == (value as f64),
        FillValue::Bool(_) => false,
    })
}

fn matches_uint_missing(value: u64, missing_values: &[FillValue]) -> bool {
    missing_values.iter().any(|m| match m {
        FillValue::UInt(mv) => *mv == value,
        FillValue::Int(mv) => u64::try_from(*mv).is_ok_and(|x| x == value),
        FillValue::Float(mv) => !mv.is_nan() && *mv == (value as f64),
        FillValue::Bool(_) => false,
    })
}

fn matches_f32_missing(value: f32, missing_values: &[FillValue]) -> bool {
    missing_values.iter().any(|m| match m {
        FillValue::Float(mv) => (value.is_nan() && mv.is_nan()) || value == (*mv as f32),
        FillValue::Int(mv) => value == (*mv as f32),
        FillValue::UInt(mv) => value == (*mv as f32),
        FillValue::Bool(_) => false,
    })
}

fn matches_f64_missing(value: f64, missing_values: &[FillValue]) -> bool {
    missing_values.iter().any(|m| match m {
        FillValue::Float(mv) => (value.is_nan() && mv.is_nan()) || value == *mv,
        FillValue::Int(mv) => value == (*mv as f64),
        FillValue::UInt(mv) => value == (*mv as f64),
        FillValue::Bool(_) => false,
    })
}

/// Converts an `f32` to IEEE 754 binary16 bits (used for fill-value construction).
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00; // quiet NaN
        }
        return sign | 0x7c00; // infinity
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp + 13);
        return sign | (m as u16);
    }
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Computes C-order element strides for a physical/logical unit shape.
fn compute_c_strides(shape: &[u64]) -> Result<Vec<u64>, ZarrzuelaError> {
    let mut strides = vec![0_u64; shape.len()];
    let mut stride = 1_u64;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        stride = stride
            .checked_mul(shape[i])
            .ok_or_else(|| ZarrzuelaError::corrupt_data("unit stride product overflow"))?;
    }
    Ok(strides)
}

fn shape_to_nonzero(shape: &[u64]) -> Result<Vec<NonZeroU64>, ZarrzuelaError> {
    shape
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            NonZeroU64::new(d).ok_or_else(|| {
                ZarrzuelaError::corrupt_data(format!("unit dimension {i} must be positive"))
            })
        })
        .collect()
}

/// One decoded block or shard holding logical C-order native-endian values together with
/// its `MemoryCategory::DecodedBlock` reservation.
#[derive(Debug)]
pub struct DecodedUnit {
    buffer: TypedBuffer,
    shape: Vec<u64>,
    strides: Vec<u64>,
    is_sharded_full: bool,
    _reservation: MemoryReservation,
}

impl DecodedUnit {
    /// Reconstructs a [`DecodedUnit`] from cached native-endian decoded bytes without
    /// invoking any codec decoder.
    pub fn from_cached_ne_bytes(
        dtype: DType,
        bytes: &[u8],
        shape: Vec<u64>,
        is_sharded_full: bool,
        reservation: MemoryReservation,
    ) -> Result<Self, ZarrzuelaError> {
        let expected_elements = shape
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ZarrzuelaError::corrupt_data("cached unit shape overflow"))?;
        let count = usize::try_from(expected_elements)
            .map_err(|_| ZarrzuelaError::budget_exceeded("cached unit exceeds usize"))?;
        let strides = compute_c_strides(&shape)?;
        let buffer = TypedBuffer::from_ne_bytes(dtype, bytes, count)?;
        Ok(Self {
            buffer,
            shape,
            strides,
            is_sharded_full,
            _reservation: reservation,
        })
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    #[must_use]
    pub fn strides(&self) -> &[u64] {
        &self.strides
    }

    #[must_use]
    pub fn buffer(&self) -> &TypedBuffer {
        &self.buffer
    }

    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.buffer.dtype()
    }

    #[must_use]
    pub const fn is_sharded_full(&self) -> bool {
        self.is_sharded_full
    }

    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self._reservation.bytes()
    }

    /// Computes the flat C-order element offset for `local_coords` inside this unit.
    pub fn element_offset(&self, local_coords: &[u64]) -> Result<usize, ZarrzuelaError> {
        if local_coords.len() != self.shape.len() {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "local coordinates rank {} does not match unit rank {}",
                local_coords.len(),
                self.shape.len()
            )));
        }
        let mut offset = 0_u64;
        for (i, (&coord, (&dim, &stride))) in local_coords
            .iter()
            .zip(self.shape.iter().zip(self.strides.iter()))
            .enumerate()
        {
            if coord >= dim {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "local coordinate {coord} out of bounds for unit dim {dim} on axis {i}"
                )));
            }
            let term = coord
                .checked_mul(stride)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("unit offset overflow"))?;
            offset = offset
                .checked_add(term)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("unit offset overflow"))?;
        }
        usize::try_from(offset)
            .map_err(|_| ZarrzuelaError::budget_exceeded("unit element offset exceeds usize"))
    }

    /// Extracts one typed scalar at `local_coords`, masking declared missing values before
    /// applying any linear packing transform.
    pub fn extract_value(
        &self,
        descriptor: &ArrayDescriptor,
        local_coords: &[u64],
    ) -> Result<TypedScalar, ZarrzuelaError> {
        let idx = self.element_offset(local_coords)?;
        Ok(self.buffer.extract_at(idx, descriptor))
    }

    /// Copies one inner decode unit out of a decoded full shard without re-decoding.
    pub fn extract_inner_chunk(
        &self,
        descriptor: &ArrayDescriptor,
        inner_coords: &[u64],
        pool: &MemoryPool,
    ) -> Result<Self, ZarrzuelaError> {
        if !self.is_sharded_full {
            return Err(ZarrzuelaError::invalid_selection(
                "extract_inner_chunk requires a decoded full shard",
            ));
        }
        let sharding = descriptor.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout("array is not sharded")
        })?;
        let rank = descriptor.rank();
        if inner_coords.len() != rank {
            return Err(ZarrzuelaError::invalid_selection(
                "inner coordinates rank mismatch",
            ));
        }
        let mut origin = Vec::with_capacity(rank);
        for i in 0..rank {
            if inner_coords[i] >= sharding.inner_grid_shape[i] {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "inner coordinate {} out of range on axis {i}",
                    inner_coords[i]
                )));
            }
            origin.push(inner_coords[i] * sharding.inner_chunk_shape[i]);
        }

        let inner_shape = sharding.inner_chunk_shape.clone();
        let inner_strides = compute_c_strides(&inner_shape)?;
        let elem_count = usize::try_from(descriptor.decode_unit_element_count).map_err(|_| {
            ZarrzuelaError::budget_exceeded("inner decode unit element count exceeds usize")
        })?;
        let reservation =
            pool.try_reserve(descriptor.decode_unit_byte_len, MemoryCategory::DecodedBlock)?;

        let mut dst = TypedBuffer::empty_with_len(descriptor.dtype, elem_count);
        let mut rel = vec![0_u64; rank];
        let mut src_coord = vec![0_u64; rank];
        for dst_idx in 0..elem_count {
            for i in 0..rank {
                src_coord[i] = origin[i] + rel[i];
            }
            let src_idx = self.element_offset(&src_coord)?;
            self.buffer.copy_element_into(&mut dst, src_idx, dst_idx);
            for i in (0..rank).rev() {
                rel[i] += 1;
                if rel[i] < inner_shape[i] {
                    break;
                }
                rel[i] = 0;
            }
        }

        Ok(Self {
            buffer: dst,
            shape: inner_shape,
            strides: inner_strides,
            is_sharded_full: false,
            _reservation: reservation,
        })
    }
}

/// Reusable single-threaded `zarrs` codec decoder compiled once per [`ArrayDescriptor`].
pub struct ZarrsDecoder {
    codecs: Arc<CodecChain>,
    inner_codecs: Option<Arc<CodecChain>>,
    sharding_codec: Option<Arc<ShardingCodec>>,
    data_type: ZarrsDataType,
    fill_value: ZarrsFillValue,
    outer_shape: Vec<NonZeroU64>,
    inner_shape: Option<Vec<NonZeroU64>>,
    outer_byte_len: u64,
    inner_byte_len: Option<u64>,
    outer_elem_count: usize,
    inner_elem_count: Option<usize>,
    dtype: DType,
}

impl ZarrsDecoder {
    /// Constructs a validated `zarrs` codec decoder from an [`ArrayDescriptor`].
    pub fn new(descriptor: &ArrayDescriptor) -> Result<Self, ZarrzuelaError> {
        let metadata: ArrayMetadata = serde_json::from_str(&descriptor.raw_metadata_json)
            .map_err(|e| {
                ZarrzuelaError::corrupt_data(format!(
                    "failed to parse array metadata for zarrs: {e}"
                ))
            })?;

        let (inner_codecs, sharding_codec) = if let ArrayMetadata::V3(ref v3) = metadata {
            extract_sharding_codecs(v3)?
        } else {
            (None, None)
        };

        let store = Arc::new(MemoryStore::new());
        let array = Array::new_with_metadata(store, "/", metadata).map_err(|e| {
            ZarrzuelaError::unsupported_layout(format!("zarrs rejected array metadata: {e}"))
        })?;

        let outer_shape = shape_to_nonzero(&descriptor.chunk_shape)?;
        let outer_elem_count = usize::try_from(descriptor.chunk_element_count)
            .map_err(|_| ZarrzuelaError::budget_exceeded("chunk element count exceeds usize"))?;

        let (inner_shape, inner_byte_len, inner_elem_count) = match descriptor.sharding() {
            Some(sharding) => {
                let s = shape_to_nonzero(&sharding.inner_chunk_shape)?;
                let elems = usize::try_from(descriptor.decode_unit_element_count).map_err(|_| {
                    ZarrzuelaError::budget_exceeded("inner chunk element count exceeds usize")
                })?;
                (Some(s), Some(descriptor.decode_unit_byte_len), Some(elems))
            }
            None => (None, None, None),
        };

        Ok(Self {
            codecs: array.codecs(),
            inner_codecs,
            sharding_codec,
            data_type: array.data_type().clone(),
            fill_value: array.fill_value().clone(),
            outer_shape,
            inner_shape,
            outer_byte_len: descriptor.chunk_byte_len,
            inner_byte_len,
            outer_elem_count,
            inner_elem_count,
            dtype: descriptor.dtype,
        })
    }

    /// Decodes a complete encoded chunk (v2 block, unsharded v3 chunk, or full v3 shard)
    /// into a logical C-order native-endian [`DecodedUnit`].
    pub fn decode_full_chunk(
        &self,
        descriptor: &ArrayDescriptor,
        raw_bytes: &[u8],
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        let scratch_len = (raw_bytes.len() as u64).max(self.outer_byte_len);
        let _scratch = pool.try_reserve(scratch_len, MemoryCategory::CodecScratch)?;
        let decoded_res = pool.try_reserve(self.outer_byte_len, MemoryCategory::DecodedBlock)?;

        let options = single_threaded_codec_options();
        let array_bytes = self
            .codecs
            .decode(
                raw_bytes.to_vec().into(),
                &self.outer_shape,
                &self.data_type,
                &self.fill_value,
                &options,
            )
            .map_err(|e| ZarrzuelaError::corrupt_data(format!("chunk decode failed: {e}")))?;

        let buffer = array_bytes_to_buffer(self.dtype, array_bytes, self.outer_elem_count)?;
        let shape = descriptor.chunk_shape.clone();
        let strides = compute_c_strides(&shape)?;
        Ok(DecodedUnit {
            buffer,
            shape,
            strides,
            is_sharded_full: descriptor.sharding().is_some(),
            _reservation: decoded_res,
        })
    }

    /// Decodes a single already-isolated inner chunk payload of a sharded v3 array.
    pub fn decode_inner_chunk(
        &self,
        descriptor: &ArrayDescriptor,
        raw_inner_bytes: &[u8],
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        let (Some(inner_codecs), Some(inner_shape), Some(inner_byte_len), Some(inner_elem_count)) = (
            &self.inner_codecs,
            &self.inner_shape,
            self.inner_byte_len,
            self.inner_elem_count,
        ) else {
            return Err(ZarrzuelaError::unsupported_layout(
                "decode_inner_chunk called on non-sharded array",
            ));
        };

        let scratch_len = (raw_inner_bytes.len() as u64).max(inner_byte_len);
        let _scratch = pool.try_reserve(scratch_len, MemoryCategory::CodecScratch)?;
        let decoded_res = pool.try_reserve(inner_byte_len, MemoryCategory::DecodedBlock)?;

        let options = single_threaded_codec_options();
        let array_bytes = inner_codecs
            .decode(
                raw_inner_bytes.to_vec().into(),
                inner_shape,
                &self.data_type,
                &self.fill_value,
                &options,
            )
            .map_err(|e| ZarrzuelaError::corrupt_data(format!("inner chunk decode failed: {e}")))?;

        let buffer = array_bytes_to_buffer(self.dtype, array_bytes, inner_elem_count)?;
        let shape = descriptor.decode_unit_shape.clone();
        let strides = compute_c_strides(&shape)?;
        Ok(DecodedUnit {
            buffer,
            shape,
            strides,
            is_sharded_full: false,
            _reservation: decoded_res,
        })
    }

    /// Validates a shard's index (including CRC32C when configured) and decodes only the
    /// requested inner chunk from `raw_shard_bytes`. Absent inner slots return `fill_unit`.
    pub fn decode_shard_inner_chunk(
        &self,
        descriptor: &ArrayDescriptor,
        raw_shard_bytes: &[u8],
        inner_coords: &[u64],
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        let sharding = descriptor.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout(
                "decode_shard_inner_chunk called on non-sharded array",
            )
        })?;
        let sharding_codec = self.sharding_codec.as_ref().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout("missing zarrs sharding codec instance")
        })?;
        if inner_coords.len() != descriptor.rank() {
            return Err(ZarrzuelaError::invalid_selection(
                "inner coordinates rank mismatch",
            ));
        }
        let mut flat_idx = 0_usize;
        for (i, (&c, &limit)) in inner_coords
            .iter()
            .zip(sharding.inner_grid_shape.iter())
            .enumerate()
        {
            if c >= limit {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "inner coordinate {c} out of range on axis {i} (grid len {limit})"
                )));
            }
            let dim = usize::try_from(limit)
                .map_err(|_| ZarrzuelaError::budget_exceeded("inner grid dim exceeds usize"))?;
            flat_idx = flat_idx
                .checked_mul(dim)
                .and_then(|v| v.checked_add(c as usize))
                .ok_or_else(|| ZarrzuelaError::corrupt_data("inner chunk index overflow"))?;
        }

        let chunks_per_shard = sharding.inner_grid_shape.as_slice();
        let index_range = shard::shard_index_byte_range(sharding, raw_shard_bytes.len() as u64)?;
        let raw_index = &raw_shard_bytes[index_range.start as usize..index_range.end as usize];
        let validated_index =
            shard::parse_shard_index(sharding, raw_index, raw_shard_bytes.len() as u64)?;
        let _ = (sharding_codec, chunks_per_shard);

        match validated_index.slot_for_inner_coords(inner_coords)? {
            shard::ShardSlot::Empty => self.fill_unit(descriptor, pool),
            shard::ShardSlot::Present(range) => {
                let slice = &raw_shard_bytes[range.start as usize..range.end as usize];
                self.decode_inner_chunk(descriptor, slice, pool)
            }
        }
    }

    /// Computes the exact byte range of a Zarr v3 shard index inside `object_size_bytes`.
    pub fn shard_index_range(
        descriptor: &ArrayDescriptor,
        object_size_bytes: u64,
    ) -> Result<ByteRange, ZarrzuelaError> {
        let sharding = descriptor.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout("shard_index_range called on non-sharded array")
        })?;
        shard::shard_index_byte_range(sharding, object_size_bytes)
    }

    /// Validates a raw Zarr v3 shard index table (CRC32C, bounds, non-overlap, sentinel pairs).
    pub fn decode_validated_shard_index(
        descriptor: &ArrayDescriptor,
        raw_index_bytes: &[u8],
        object_size_bytes: u64,
    ) -> Result<shard::ShardIndex, ZarrzuelaError> {
        let sharding = descriptor.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout(
                "decode_validated_shard_index called on non-sharded array",
            )
        })?;
        shard::parse_shard_index(sharding, raw_index_bytes, object_size_bytes)
    }

    /// Decodes one inner chunk slot from a fetched shard byte range, returning `fill_unit`
    /// only for format-defined empty slots (`(u64::MAX, u64::MAX)`).
    pub fn decode_shard_slot_from_range(
        &self,
        descriptor: &ArrayDescriptor,
        index: &shard::ShardIndex,
        inner_coords: &[u64],
        planned: &shard::PlannedShardRange,
        fetched_bytes: &[u8],
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        match index.slot_for_inner_coords(inner_coords)? {
            shard::ShardSlot::Empty => self.fill_unit(descriptor, pool),
            shard::ShardSlot::Present(range) => {
                if range.start < planned.physical_range.start
                    || range.end > planned.physical_range.end
                {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "shard inner slot {range} lies outside planned range {}",
                        planned.physical_range
                    )));
                }
                let rel_start = (range.start - planned.physical_range.start) as usize;
                let rel_end = (range.end - planned.physical_range.start) as usize;
                if rel_end > fetched_bytes.len() {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "fetched shard range length {} shorter than inner slot end {rel_end}",
                        fetched_bytes.len()
                    )));
                }
                self.decode_inner_chunk(descriptor, &fetched_bytes[rel_start..rel_end], pool)
            }
        }
    }

    /// Handles a missing shard object, strictly rejecting absent expected WeatherNext 3 shards
    /// with `ErrorCode::Unavailable` while allowing legitimate absent v3 shards to return fill.
    pub fn handle_absent_shard_object(
        &self,
        descriptor: &ArrayDescriptor,
        is_wn3_expected_published: bool,
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        shard::classify_missing_shard_object(is_wn3_expected_published)?;
        self.fill_unit(descriptor, pool)
    }

    /// Decodes one validated Blosc 1 LZ4 byte-shuffled block into a reserved [`DecodedBloscBlock`].
    pub fn decode_blosc_block_unit(
        &self,
        descriptor: &ArrayDescriptor,
        header: blosc::BloscHeader,
        logical_block_idx: usize,
        block_bytes: &[u8],
        expected_decoded_len: usize,
        pool: &MemoryPool,
    ) -> Result<DecodedBloscBlock, ZarrzuelaError> {
        decode_blosc_block_unit(
            descriptor,
            header,
            logical_block_idx,
            block_bytes,
            expected_decoded_len,
            pool,
        )
    }

    /// Produces a legitimate absent-unit buffer filled with `descriptor.fill_value`.
    pub fn fill_unit(
        &self,
        descriptor: &ArrayDescriptor,
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        let shape = descriptor.decode_unit_shape.clone();
        let byte_len = descriptor.decode_unit_byte_len;
        let elem_count = usize::try_from(descriptor.decode_unit_element_count).map_err(|_| {
            ZarrzuelaError::budget_exceeded("decode unit element count exceeds usize")
        })?;
        fill_with_shape(descriptor, shape, elem_count, byte_len, false, pool)
    }

    /// Produces a legitimate absent full-chunk/shard buffer filled with `descriptor.fill_value`.
    pub fn fill_full_chunk(
        &self,
        descriptor: &ArrayDescriptor,
        pool: &MemoryPool,
    ) -> Result<DecodedUnit, ZarrzuelaError> {
        let shape = descriptor.chunk_shape.clone();
        let byte_len = descriptor.chunk_byte_len;
        let elem_count = usize::try_from(descriptor.chunk_element_count)
            .map_err(|_| ZarrzuelaError::budget_exceeded("chunk element count exceeds usize"))?;
        fill_with_shape(
            descriptor,
            shape,
            elem_count,
            byte_len,
            descriptor.sharding().is_some(),
            pool,
        )
    }
}

fn fill_with_shape(
    descriptor: &ArrayDescriptor,
    shape: Vec<u64>,
    elem_count: usize,
    byte_len: u64,
    is_sharded_full: bool,
    pool: &MemoryPool,
) -> Result<DecodedUnit, ZarrzuelaError> {
    let reservation = pool.try_reserve(byte_len, MemoryCategory::DecodedBlock)?;
    let buffer = TypedBuffer::filled(descriptor.dtype, elem_count, descriptor.fill_value.as_ref())?;
    let strides = compute_c_strides(&shape)?;
    Ok(DecodedUnit {
        buffer,
        shape,
        strides,
        is_sharded_full,
        _reservation: reservation,
    })
}

type ShardingCodecs = (Option<Arc<CodecChain>>, Option<Arc<ShardingCodec>>);

fn extract_sharding_codecs(v3: &ArrayMetadataV3) -> Result<ShardingCodecs, ZarrzuelaError> {
    let Some(shard_meta) = v3
        .codecs
        .iter()
        .find(|c| c.name() == "sharding_indexed")
    else {
        return Ok((None, None));
    };
    let config = shard_meta
        .configuration()
        .ok_or_else(|| ZarrzuelaError::corrupt_data("missing sharding_indexed configuration"))?;
    let typed: zarrs::metadata_ext::codec::sharding::ShardingCodecConfiguration =
        serde_json::from_value(serde_json::Value::Object(config.clone().into())).map_err(|e| {
            ZarrzuelaError::corrupt_data(format!("invalid sharding_indexed configuration: {e}"))
        })?;
    let zarrs::metadata_ext::codec::sharding::ShardingCodecConfiguration::V1(v1) = &typed else {
        return Err(ZarrzuelaError::unsupported_layout(
            "unsupported sharding_indexed configuration version",
        ));
    };
    let inner_chain = Arc::new(CodecChain::from_metadata(&v1.codecs).map_err(|e| {
        ZarrzuelaError::unsupported_layout(format!("unsupported shard inner codecs: {e}"))
    })?);
    let sharding_codec = Arc::new(ShardingCodec::new_with_configuration(&typed).map_err(|e| {
        ZarrzuelaError::unsupported_layout(format!("unsupported sharding codec: {e}"))
    })?);
    Ok((Some(inner_chain), Some(sharding_codec)))
}

fn array_bytes_to_buffer(
    dtype: DType,
    bytes: ArrayBytes<'_>,
    expected_elements: usize,
) -> Result<TypedBuffer, ZarrzuelaError> {
    let fixed = bytes.into_fixed().map_err(|e| {
        ZarrzuelaError::corrupt_data(format!("expected fixed-width numeric decoded bytes: {e}"))
    })?;
    TypedBuffer::from_ne_bytes(dtype, &fixed, expected_elements)
}

/// One decoded Blosc 1 LZ4 byte-shuffled block retained under `MemoryCategory::DecodedBlock`.
#[derive(Debug)]
pub struct DecodedBloscBlock {
    logical_block_idx: usize,
    block_start_byte: u64,
    decoded_byte_len: u64,
    values: Vec<f32>,
    _reservation: MemoryReservation,
}

impl DecodedBloscBlock {
    #[must_use]
    pub const fn logical_block_idx(&self) -> usize {
        self.logical_block_idx
    }

    #[must_use]
    pub const fn block_start_byte(&self) -> u64 {
        self.block_start_byte
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.decoded_byte_len
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Extracts one scalar from this decoded block using a chunk-level C-order byte offset,
    /// applying mask-before-scale semantics via `descriptor`.
    pub fn extract_at_chunk_byte_offset(
        &self,
        descriptor: &ArrayDescriptor,
        chunk_byte_offset: u64,
    ) -> Result<TypedScalar, ZarrzuelaError> {
        let block_end = self
            .block_start_byte
            .checked_add(self.decoded_byte_len)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("Blosc block end offset overflow"))?;
        if chunk_byte_offset < self.block_start_byte || chunk_byte_offset + 4 > block_end {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "chunk byte offset {chunk_byte_offset} outside decoded Blosc block [{}, {block_end})",
                self.block_start_byte
            )));
        }
        let rel = (chunk_byte_offset - self.block_start_byte) as usize;
        if !rel.is_multiple_of(4) {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "unaligned float32 offset {chunk_byte_offset} in Blosc block {}",
                self.logical_block_idx
            )));
        }
        let val = self.values[rel / 4];
        if matches_f32_missing(val, &descriptor.missing_values) {
            return Ok(TypedScalar::Null);
        }
        let raw = TypedScalar::Float32(val);
        if let Some(packing) = descriptor.packing
            && let Some(raw_f64) = raw.as_f64()
        {
            return Ok(TypedScalar::Float64(packing.unpack(raw_f64)));
        }
        Ok(raw)
    }

    /// Extracts one scalar using chunk-local coordinates.
    pub fn extract_at_local_coords(
        &self,
        descriptor: &ArrayDescriptor,
        local_coords: &[u64],
    ) -> Result<TypedScalar, ZarrzuelaError> {
        let byte_off = descriptor.unit_local_byte_offset(local_coords)?;
        self.extract_at_chunk_byte_offset(descriptor, byte_off)
    }
}

/// Result of dispatching an ERA5 chunk decode through either the full-object `zarrs` path
/// or the validated partial Blosc 1 LZ4 block fast path.
#[derive(Debug)]
pub enum Era5DecodedChunk {
    Full(DecodedUnit),
    PartialBlocks {
        blocks: BTreeMap<usize, DecodedBloscBlock>,
        blocksize: u32,
    },
}

impl Era5DecodedChunk {
    /// Extracts one scalar at chunk-local coordinates regardless of full vs partial decode.
    pub fn extract_value(
        &self,
        descriptor: &ArrayDescriptor,
        local_coords: &[u64],
    ) -> Result<TypedScalar, ZarrzuelaError> {
        match self {
            Self::Full(unit) => unit.extract_value(descriptor, local_coords),
            Self::PartialBlocks { blocks, blocksize } => {
                let byte_off = descriptor.unit_local_byte_offset(local_coords)?;
                let block_idx = (byte_off / u64::from(*blocksize)) as usize;
                let block = blocks.get(&block_idx).ok_or_else(|| {
                    ZarrzuelaError::invalid_selection(format!(
                        "ERA5 logical Blosc block {block_idx} was not decoded for offset {byte_off}"
                    ))
                })?;
                block.extract_at_chunk_byte_offset(descriptor, byte_off)
            }
        }
    }

    #[must_use]
    pub fn unique_decodes(&self) -> usize {
        match self {
            Self::Full(_) => 1,
            Self::PartialBlocks { blocks, .. } => blocks.len(),
        }
    }

    #[must_use]
    pub fn is_partial(&self) -> bool {
        matches!(self, Self::PartialBlocks { .. })
    }
}

/// Decodes one validated Blosc 1 LZ4 byte-shuffled float32 block into a reserved
/// [`DecodedBloscBlock`], rejecting ineligible descriptors cleanly.
pub fn decode_blosc_block_unit(
    descriptor: &ArrayDescriptor,
    header: blosc::BloscHeader,
    logical_block_idx: usize,
    block_bytes: &[u8],
    expected_decoded_len: usize,
    pool: &MemoryPool,
) -> Result<DecodedBloscBlock, ZarrzuelaError> {
    if !descriptor.is_blosc_lz4_partial_eligible() {
        return Err(ZarrzuelaError::unsupported_layout(
            "descriptor is not eligible for Blosc 1 LZ4 partial block decoding",
        ));
    }
    if !expected_decoded_len.is_multiple_of(4) {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc float32 block decoded length {expected_decoded_len} is not divisible by 4"
        )));
    }
    let block_start_byte = (logical_block_idx as u64)
        .checked_mul(u64::from(header.blocksize))
        .ok_or_else(|| ZarrzuelaError::corrupt_data("Blosc block start offset overflow"))?;
    let scratch_len = (block_bytes.len() as u64).max(expected_decoded_len as u64);
    let _scratch = pool.try_reserve(scratch_len, MemoryCategory::CodecScratch)?;
    let decoded_res = pool.try_reserve(expected_decoded_len as u64, MemoryCategory::DecodedBlock)?;

    let raw = blosc::decode_blosc_block(header, logical_block_idx, block_bytes, expected_decoded_len)?;
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();

    Ok(DecodedBloscBlock {
        logical_block_idx,
        block_start_byte,
        decoded_byte_len: expected_decoded_len as u64,
        values,
        _reservation: decoded_res,
    })
}

/// Dispatches decoding for a planned ERA5 object reusing prefix bytes across any
/// blocks overlapping `[0, prefix.len())`.
///
/// For [`ReadStrategy::FullRead`], callers pass the complete object body as `fetched_spans[0]`
/// and decoding uses `zarrs`. For [`ReadStrategy::ExactRanges`] / [`ReadStrategy::MergedRanges`],
/// `fetched_spans` must align 1:1 with `plan.range_plan.ranges`.
pub fn decode_era5_chunk_from_prefix_and_spans(
    decoder: &ZarrsDecoder,
    descriptor: &ArrayDescriptor,
    plan: &Era5ObjectPlan,
    directory: Option<&blosc::BloscDirectory>,
    prefix: &[u8],
    fetched_spans: &[Vec<u8>],
    pool: &MemoryPool,
) -> Result<Era5DecodedChunk, ZarrzuelaError> {
    match plan.strategy {
        ReadStrategy::IndexOnly => Ok(Era5DecodedChunk::PartialBlocks {
            blocks: BTreeMap::new(),
            blocksize: directory.map_or(0, |d| d.header.blocksize),
        }),
        ReadStrategy::FullRead => {
            let full_bytes = fetched_spans.first().ok_or_else(|| {
                ZarrzuelaError::corrupt_data("missing full object bytes for ERA5 FullRead dispatch")
            })?;
            let unit = decoder.decode_full_chunk(descriptor, full_bytes, pool)?;
            Ok(Era5DecodedChunk::Full(unit))
        }
        ReadStrategy::ExactRanges | ReadStrategy::MergedRanges => {
            if !descriptor.is_blosc_lz4_partial_eligible() {
                return Err(ZarrzuelaError::unsupported_layout(
                    "partial ERA5 decode plan supplied for ineligible codec pipeline",
                ));
            }
            let dir = directory.ok_or_else(|| {
                ZarrzuelaError::corrupt_data("missing BloscDirectory for partial ERA5 decode")
            })?;
            let range_plan = plan.range_plan.as_ref().ok_or_else(|| {
                ZarrzuelaError::corrupt_data("missing Era5RangePlan for partial ERA5 decode")
            })?;
            if fetched_spans.len() != range_plan.ranges.len() {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "ERA5 fetched span count ({}) != planned ranges ({})",
                    fetched_spans.len(),
                    range_plan.ranges.len()
                )));
            }

            let prefix_len = prefix.len() as u64;
            let mut blocks = BTreeMap::new();

            // 1. Blocks completely satisfied by the already-fetched prefix buffer.
            for member in &range_plan.prefix_satisfied_blocks {
                let raw_block = assemble_range_from_prefix(prefix, None, member.physical_range)?;
                let decoded = decode_blosc_block_unit(
                    descriptor,
                    dir.header,
                    member.logical_block_idx,
                    &raw_block,
                    member.expected_decoded_len,
                    pool,
                )?;
                blocks.insert(member.logical_block_idx, decoded);
            }

            // 2. Blocks spanning fetched HTTP range payloads (reusing any prefix overlap).
            for (planned, span_bytes) in range_plan.ranges.iter().zip(fetched_spans.iter()) {
                if span_bytes.len() as u64 != planned.fetch_range.len() {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "ERA5 span length mismatch for {}: got {}, expected {}",
                        planned.fetch_range,
                        span_bytes.len(),
                        planned.fetch_range.len()
                    )));
                }
                let fetch_start = planned.fetch_range.start;
                let fetch_end = planned.fetch_range.end;
                for member in &planned.members {
                    if blocks.contains_key(&member.logical_block_idx) {
                        continue;
                    }
                    let tail_start = member.physical_range.start.max(prefix_len);
                    let tail_end = member.physical_range.end;
                    let tail_slice = if tail_start < tail_end {
                        if tail_start < fetch_start || tail_end > fetch_end {
                            return Err(ZarrzuelaError::corrupt_data(format!(
                                "Blosc block {} tail [{tail_start}, {tail_end}) outside fetched range {}",
                                member.logical_block_idx, planned.fetch_range
                            )));
                        }
                        let rel_s = (tail_start - fetch_start) as usize;
                        let rel_e = (tail_end - fetch_start) as usize;
                        Some(&span_bytes[rel_s..rel_e])
                    } else {
                        None
                    };
                    let raw_block =
                        assemble_range_from_prefix(prefix, tail_slice, member.physical_range)?;
                    let decoded = decode_blosc_block_unit(
                        descriptor,
                        dir.header,
                        member.logical_block_idx,
                        &raw_block,
                        member.expected_decoded_len,
                        pool,
                    )?;
                    blocks.insert(member.logical_block_idx, decoded);
                }
            }

            Ok(Era5DecodedChunk::PartialBlocks {
                blocks,
                blocksize: dir.header.blocksize,
            })
        }
    }
}

/// Convenience dispatcher for in-memory ERA5 chunks: falls back to full `zarrs` decode
/// for ineligible pipelines, whole-object integrity requirements, or non-LZ4 Blosc frames;
/// otherwise decodes only the required physical Blosc blocks.
pub fn decode_era5_full_or_partial_bytes(
    decoder: &ZarrsDecoder,
    descriptor: &ArrayDescriptor,
    raw_object: &[u8],
    logical_byte_ranges: &[ByteRange],
    require_whole_object_integrity: bool,
    pool: &MemoryPool,
) -> Result<Era5DecodedChunk, ZarrzuelaError> {
    if require_whole_object_integrity || !descriptor.is_blosc_lz4_partial_eligible() {
        return Ok(Era5DecodedChunk::Full(
            decoder.decode_full_chunk(descriptor, raw_object, pool)?,
        ));
    }
    let dir = match blosc::parse_blosc_directory(raw_object, Some(raw_object.len() as u64))? {
        blosc::BloscParseOutcome::Ready(d) => d,
        blosc::BloscParseOutcome::FallbackToFullDecode { .. }
        | blosc::BloscParseOutcome::NeedMoreDirectoryBytes { .. } => {
            return Ok(Era5DecodedChunk::Full(
                decoder.decode_full_chunk(descriptor, raw_object, pool)?,
            ));
        }
    };
    let selected = blosc::required_blocks_for_byte_ranges(&dir, logical_byte_ranges)?;
    let mut blocks = BTreeMap::new();
    for sel in selected {
        let s = sel.physical_range.start as usize;
        let e = sel.physical_range.end as usize;
        let decoded = decode_blosc_block_unit(
            descriptor,
            dir.header,
            sel.logical_block_idx,
            &raw_object[s..e],
            sel.expected_decoded_len,
            pool,
        )?;
        blocks.insert(sel.logical_block_idx, decoded);
    }
    Ok(Era5DecodedChunk::PartialBlocks {
        blocks,
        blocksize: dir.header.blocksize,
    })
}

/// Decodes a complete encoded chunk or shard using `zarrs` with single-threaded execution.
pub fn decode_full_chunk(
    descriptor: &ArrayDescriptor,
    raw_bytes: &[u8],
    pool: &MemoryPool,
) -> Result<DecodedUnit, ZarrzuelaError> {
    ZarrsDecoder::new(descriptor)?.decode_full_chunk(descriptor, raw_bytes, pool)
}

/// Decodes a single already-isolated inner chunk payload of a sharded v3 array.
pub fn decode_inner_chunk(
    descriptor: &ArrayDescriptor,
    raw_inner_bytes: &[u8],
    pool: &MemoryPool,
) -> Result<DecodedUnit, ZarrzuelaError> {
    ZarrsDecoder::new(descriptor)?.decode_inner_chunk(descriptor, raw_inner_bytes, pool)
}

/// Allocates a decode unit filled with `descriptor.fill_value` for a legitimate absent block.
pub fn fill_unit(
    descriptor: &ArrayDescriptor,
    pool: &MemoryPool,
) -> Result<DecodedUnit, ZarrzuelaError> {
    let shape = descriptor.decode_unit_shape.clone();
    let byte_len = descriptor.decode_unit_byte_len;
    let elem_count = usize::try_from(descriptor.decode_unit_element_count).map_err(|_| {
        ZarrzuelaError::budget_exceeded("decode unit element count exceeds usize")
    })?;
    fill_with_shape(descriptor, shape, elem_count, byte_len, false, pool)
}

/// Extracts a typed scalar from a [`DecodedUnit`] with mask-before-scale semantics.
pub fn extract_value(
    unit: &DecodedUnit,
    descriptor: &ArrayDescriptor,
    local_coords: &[u64],
) -> Result<TypedScalar, ZarrzuelaError> {
    unit.extract_value(descriptor, local_coords)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArrayPath, ErrorCode, MemoryBudget};
    use serde_json::Value;
    use std::path::{Path, PathBuf};
    use zarrs::array::codec::array_to_bytes::bytes::BytesCodec;
    use zarrs::array::codec::array_to_array::transpose::TransposeCodec;
    use zarrs::array::codec::bytes_to_bytes::crc32c::Crc32cCodec;
    use zarrs::array::codec::bytes_to_bytes::zstd::ZstdCodec;
    use zarrs::metadata_ext::codec::transpose::TransposeOrder;
    use zarrs::array::codec::api::{ArrayToArrayCodecTraits, BytesToBytesCodecTraits};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
    }

    fn load_fixture_v2(store_dir: &Path, array_name: &str) -> ArrayDescriptor {
        let dir = store_dir.join(array_name);
        let zarray = std::fs::read_to_string(dir.join(".zarray")).unwrap();
        let zattrs = std::fs::read_to_string(dir.join(".zattrs")).ok();
        ArrayDescriptor::from_v2(
            ArrayPath::parse(array_name).unwrap(),
            &zarray,
            zattrs.as_deref(),
        )
        .unwrap()
    }

    fn load_fixture_v3(store_dir: &Path, array_name: &str) -> ArrayDescriptor {
        let dir = store_dir.join(array_name);
        let zarr_json = std::fs::read_to_string(dir.join("zarr.json")).unwrap();
        ArrayDescriptor::from_v3(ArrayPath::parse(array_name).unwrap(), &zarr_json).unwrap()
    }

    fn load_truth() -> Value {
        let path = repo_root().join("build/fixtures/grid_truth.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn f16_to_f32_handles_normal_subnormal_zero_inf_nan() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        // Smallest positive subnormal: 2^-24.
        let sub = f16_to_f32(0x0001);
        assert!((sub - 2.0_f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn fixture_v2_and_v3_match_truth_for_temperature_packed_valid_fill_and_absent_missing() {
        let root = repo_root();
        let v2_dir = root.join("build/fixtures/grid.zarr");
        let v3_dir = root.join("build/fixtures/grid_v3.zarr");
        if !v2_dir.exists() || !v3_dir.exists() {
            panic!("missing fixtures at {}", v2_dir.display());
        }
        let truth = load_truth();
        let pool = MemoryPool::with_default_budget();

        // 1. Packed int16 -> DOUBLE with mask-before-scale check on stations_72.
        let v2_packed = load_fixture_v2(&v2_dir, "packed_temp");
        let v3_packed = load_fixture_v3(&v3_dir, "packed_temp");
        let dec_v2_packed = ZarrsDecoder::new(&v2_packed).unwrap();
        let dec_v3_packed = ZarrsDecoder::new(&v3_packed).unwrap();

        let stations = truth["cases"]["packed_stations_72"]["rows"]
            .as_array()
            .unwrap();
        assert_eq!(stations.len(), 72);
        for row in stations {
            let t = row["time_idx"].as_u64().unwrap();
            let lat = row["lat_idx"].as_u64().unwrap();
            let lon = row["lon_idx"].as_u64().unwrap();

            // V2 chunk decode.
            let c_v2 = [t / 6, lat / 3, lon / 4];
            let raw_v2 = std::fs::read(v2_dir.join(v2_packed.chunk_object_key(&c_v2).unwrap()))
                .unwrap();
            let unit_v2 = dec_v2_packed
                .decode_full_chunk(&v2_packed, &raw_v2, &pool)
                .unwrap();
            let val_v2 = extract_value(&unit_v2, &v2_packed, &[t % 6, lat % 3, lon % 4]).unwrap();

            // V3 shard decode via decode_shard_inner_chunk AND full shard decode + extract_inner_chunk.
            let shard_v3 = [t / 12, lat / 6, lon / 8];
            let inner_v3 = [(t % 12) / 6, (lat % 6) / 3, (lon % 8) / 4];
            let raw_v3 = std::fs::read(v3_dir.join(v3_packed.chunk_object_key(&shard_v3).unwrap()))
                .unwrap();
            let unit_v3_inner = dec_v3_packed
                .decode_shard_inner_chunk(&v3_packed, &raw_v3, &inner_v3, &pool)
                .unwrap();
            let val_v3_inner =
                extract_value(&unit_v3_inner, &v3_packed, &[t % 6, lat % 3, lon % 4]).unwrap();

            let full_shard_v3 = dec_v3_packed
                .decode_full_chunk(&v3_packed, &raw_v3, &pool)
                .unwrap();
            let val_v3_full =
                extract_value(&full_shard_v3, &v3_packed, &[t % 12, lat % 6, lon % 8]).unwrap();
            let extracted_inner = full_shard_v3
                .extract_inner_chunk(&v3_packed, &inner_v3, &pool)
                .unwrap();
            let val_v3_extracted =
                extract_value(&extracted_inner, &v3_packed, &[t % 6, lat % 3, lon % 4]).unwrap();

            assert_eq!(val_v3_inner, val_v3_full);
            assert_eq!(val_v3_inner, val_v3_extracted);

            let is_missing = row["is_missing"].as_bool().unwrap();
            if is_missing {
                assert_eq!(val_v2, TypedScalar::Null, "v2 t={t} lat={lat} lon={lon}");
                assert_eq!(
                    val_v3_inner,
                    TypedScalar::Null,
                    "v3 t={t} lat={lat} lon={lon}"
                );
            } else {
                let exp = row["value"].as_f64().unwrap();
                assert!(matches!(val_v2, TypedScalar::Float64(_)));
                assert!(matches!(val_v3_inner, TypedScalar::Float64(_)));
                assert!(
                    (val_v2.as_f64().unwrap() - exp).abs() < 1e-9,
                    "v2 packed mismatch at t={t} lat={lat} lon={lon}: got {:?}, exp {exp}",
                    val_v2
                );
                assert!(
                    (val_v3_inner.as_f64().unwrap() - exp).abs() < 1e-9,
                    "v3 packed mismatch at t={t} lat={lat} lon={lon}: got {:?}, exp {exp}",
                    val_v3_inner
                );
            }
        }

        // 2. Clipped edge window [0,1) x [3,5) x [4,7) on temperature (both v2 and v3).
        let v2_temp = load_fixture_v2(&v2_dir, "temperature");
        let v3_temp = load_fixture_v3(&v3_dir, "temperature");
        let v2_edge_raw =
            std::fs::read(v2_dir.join(v2_temp.chunk_object_key(&[0, 1, 1]).unwrap())).unwrap();
        let v2_edge_unit = decode_full_chunk(&v2_temp, &v2_edge_raw, &pool).unwrap();
        let v3_edge_raw =
            std::fs::read(v3_dir.join(v3_temp.chunk_object_key(&[0, 0, 0]).unwrap())).unwrap();
        let v3_edge_unit = decode_full_chunk(&v3_temp, &v3_edge_raw, &pool).unwrap();

        for row in truth["cases"]["edge_window_6"]["rows"].as_array().unwrap() {
            let t = row["time_idx"].as_u64().unwrap();
            let lat = row["lat_idx"].as_u64().unwrap();
            let lon = row["lon_idx"].as_u64().unwrap();
            let got_v2 = extract_value(&v2_edge_unit, &v2_temp, &[t, lat % 3, lon % 4]).unwrap();
            let got_v3 = extract_value(&v3_edge_unit, &v3_temp, &[t, lat, lon]).unwrap();
            assert_eq!(got_v2, got_v3);
            if row["is_missing"].as_bool().unwrap() {
                assert_eq!(got_v2, TypedScalar::Null);
            } else {
                let exp = row["value"].as_f64().unwrap() as f32;
                assert_eq!(got_v2, TypedScalar::Float32(exp));
            }
        }

        // 3. Valid fill (42.5 non-NULL) vs absent missing (-9999.0 NULL) on absent blocks (t=12).
        let v2_valid = load_fixture_v2(&v2_dir, "valid_fill");
        let v2_absent = load_fixture_v2(&v2_dir, "absent_missing");
        let filled_valid = fill_unit(&v2_valid, &pool).unwrap();
        let filled_absent = fill_unit(&v2_absent, &pool).unwrap();
        assert_eq!(
            extract_value(&filled_valid, &v2_valid, &[0, 0, 0]).unwrap(),
            TypedScalar::Float32(42.5)
        );
        assert_eq!(
            extract_value(&filled_absent, &v2_absent, &[0, 0, 0]).unwrap(),
            TypedScalar::Null
        );

        // V3 absent inner chunk slot inside present shard [1,0,0] returns fill value (42.5 vs Null).
        let v3_valid = load_fixture_v3(&v3_dir, "valid_fill");
        let v3_absent = load_fixture_v3(&v3_dir, "absent_missing");
        let dec_v3_valid = ZarrsDecoder::new(&v3_valid).unwrap();
        let dec_v3_absent = ZarrsDecoder::new(&v3_absent).unwrap();
        let absent_key = v3_valid.chunk_object_key(&[1, 0, 0]).unwrap();
        if let Ok(raw) = std::fs::read(v3_dir.join(&absent_key)) {
            let u_valid = dec_v3_valid
                .decode_shard_inner_chunk(&v3_valid, &raw, &[0, 0, 0], &pool)
                .unwrap();
            assert_eq!(
                extract_value(&u_valid, &v3_valid, &[0, 0, 0]).unwrap(),
                TypedScalar::Float32(42.5)
            );
        } else {
            let u_valid = dec_v3_valid.fill_unit(&v3_valid, &pool).unwrap();
            assert_eq!(
                extract_value(&u_valid, &v3_valid, &[0, 0, 0]).unwrap(),
                TypedScalar::Float32(42.5)
            );
        }
        let absent_missing_key = v3_absent.chunk_object_key(&[1, 0, 0]).unwrap();
        if let Ok(raw) = std::fs::read(v3_dir.join(&absent_missing_key)) {
            let u_abs = dec_v3_absent
                .decode_shard_inner_chunk(&v3_absent, &raw, &[0, 0, 0], &pool)
                .unwrap();
            assert_eq!(
                extract_value(&u_abs, &v3_absent, &[0, 0, 0]).unwrap(),
                TypedScalar::Null
            );
        } else {
            let u_abs = dec_v3_absent.fill_unit(&v3_absent, &pool).unwrap();
            assert_eq!(
                extract_value(&u_abs, &v3_absent, &[0, 0, 0]).unwrap(),
                TypedScalar::Null
            );
        }

        drop((v2_edge_unit, v3_edge_unit, filled_valid, filled_absent));
        assert_eq!(pool.snapshot().current_bytes, 0);
    }

    #[test]
    fn v2_fortran_order_and_v3_transpose_decode_to_logical_c_order() {
        let pool = MemoryPool::with_default_budget();

        // Synthetic v2 Fortran-order 2x3 float32 chunk: logical [r, c] = r * 10 + c.
        let zarray_f = r#"{
            "zarr_format": 2,
            "shape": [2, 3],
            "chunks": [2, 3],
            "dtype": "<f4",
            "fill_value": null,
            "order": "F",
            "filters": null,
            "compressor": null
        }"#;
        let desc_f =
            ArrayDescriptor::from_v2(ArrayPath::parse("f_arr").unwrap(), zarray_f, None).unwrap();
        // Column-major wire layout: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2).
        let f_values: [f32; 6] = [0.0, 10.0, 1.0, 11.0, 2.0, 12.0];
        let mut f_bytes = Vec::with_capacity(24);
        for v in f_values {
            f_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let unit_f = decode_full_chunk(&desc_f, &f_bytes, &pool).unwrap();
        for r in 0..2_u64 {
            for c in 0..3_u64 {
                assert_eq!(
                    extract_value(&unit_f, &desc_f, &[r, c]).unwrap(),
                    TypedScalar::Float32((r * 10 + c) as f32)
                );
            }
        }
        drop(unit_f);

        // Synthetic v3 transposed [1, 0] + big-endian bytes + zstd + crc32c.
        let zarr_v3 = r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 3],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0.0,
            "codecs": [
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "big"}},
                {"name": "zstd", "configuration": {"level": 1, "checksum": false}},
                {"name": "crc32c"}
            ]
        }"#;
        let desc_t = ArrayDescriptor::from_v3(ArrayPath::parse("t_arr").unwrap(), zarr_v3).unwrap();
        let shape = [NonZeroU64::new(2).unwrap(), NonZeroU64::new(3).unwrap()];
        let dt = ZarrsDataType::new(zarrs::array::data_type::Float32DataType);
        let fv = ZarrsFillValue::from(0.0_f32);
        let logical_bytes: Vec<u8> = [0.0_f32, 1.0, 2.0, 10.0, 11.0, 12.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        let opts = single_threaded_codec_options();
        let transpose = TransposeCodec::new(TransposeOrder::new(&[1, 0]).unwrap());
        let transposed = transpose
            .encode(logical_bytes.into(), &shape, &dt, &fv, &opts)
            .unwrap();
        let bytes_codec = BytesCodec::big();
        let t_shape = [NonZeroU64::new(3).unwrap(), NonZeroU64::new(2).unwrap()];
        let encoded_bytes = bytes_codec
            .encode(transposed, &t_shape, &dt, &fv, &opts)
            .unwrap();
        let zstd = ZstdCodec::new(1, false);
        let compressed = zstd.encode(encoded_bytes, &opts).unwrap();
        let crc = Crc32cCodec::new();
        let framed = crc.encode(compressed, &opts).unwrap();

        let unit_t = decode_full_chunk(&desc_t, &framed, &pool).unwrap();
        for r in 0..2_u64 {
            for c in 0..3_u64 {
                assert_eq!(
                    extract_value(&unit_t, &desc_t, &[r, c]).unwrap(),
                    TypedScalar::Float32((r * 10 + c) as f32)
                );
            }
        }

        // Corrupt CRC byte -> MUST return ErrorCode::CorruptData and release pool memory!
        let mut bad_crc = framed.to_vec();
        *bad_crc.last_mut().unwrap() ^= 0xff;
        assert_eq!(
            decode_full_chunk(&desc_t, &bad_crc, &pool)
                .unwrap_err()
                .code(),
            ErrorCode::CorruptData
        );

        // Truncated payload -> ErrorCode::CorruptData.
        assert_eq!(
            decode_full_chunk(&desc_t, &framed[..framed.len() / 2], &pool)
                .unwrap_err()
                .code(),
            ErrorCode::CorruptData
        );

        // Tiny memory budget rejects decode cleanly without leaking reservations.
        let tiny_pool = MemoryPool::new(MemoryBudget::new(8).unwrap());
        assert_eq!(
            decode_full_chunk(&desc_t, &framed, &tiny_pool)
                .unwrap_err()
                .code(),
            ErrorCode::BudgetExceeded
        );
        assert_eq!(tiny_pool.snapshot().current_bytes, 0);

        drop(unit_t);
        assert_eq!(pool.snapshot().current_bytes, 0);
    }

    #[test]
    fn corrupt_shard_index_crc_returns_corrupt_data() {
        let root = repo_root();
        let v3_dir = root.join("build/fixtures/grid_v3.zarr");
        let v3_temp = load_fixture_v3(&v3_dir, "temperature");
        let dec = ZarrsDecoder::new(&v3_temp).unwrap();
        let pool = MemoryPool::with_default_budget();

        let key = v3_temp.chunk_object_key(&[0, 0, 0]).unwrap();
        let mut raw = std::fs::read(v3_dir.join(&key)).unwrap();
        // Flip the final byte of the trailing CRC32C index checksum.
        *raw.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            dec.decode_shard_inner_chunk(&v3_temp, &raw, &[0, 0, 0], &pool)
                .unwrap_err()
                .code(),
            ErrorCode::CorruptData
        );
        assert_eq!(pool.snapshot().current_bytes, 0);
    }

    #[test]
    fn dispatches_era5_blosc_partial_vs_full_fallback_and_wn3_absent_shard() {
        let pool = MemoryPool::with_default_budget();

        // 1. Eligible Blosc 1 LZ4 byte-shuffle float32 frame with a short trailing block (>= 128 B for c-blosc).
        let desc = ArrayDescriptor::from_v2(
            ArrayPath::parse("2m_temperature").unwrap(),
            r#"{"zarr_format":2,"shape":[1,16,16],"chunks":[1,16,16],"dtype":"<f4","order":"C","fill_value":null,"filters":null,"compressor":{"id":"blosc","cname":"lz4","clevel":5,"shuffle":1,"blocksize":0}}"#,
            Some(r#"{"_ARRAY_DIMENSIONS":["time","latitude","longitude"],"units":"K"}"#),
        )
        .unwrap();
        let values: Vec<f32> = (0..256).map(|i| 270.0 + i as f32 * 0.25).collect();
        let mut raw_le = Vec::with_capacity(values.len() * 4);
        for &v in &values {
            raw_le.extend_from_slice(&v.to_le_bytes());
        }
        // Build a valid 2-block Blosc 1 LZ4 byte-shuffled frame (blocksize=576 B -> 576 B + leftover 448 B).
        let blocksize = 576usize;
        let nbytes = raw_le.len();
        let nblocks = nbytes.div_ceil(blocksize);
        let dir_len = blosc::BLOSC_HEADER_BYTES + nblocks * 4;
        let mut frame = vec![0u8; dir_len];
        for b in 0..nblocks {
            let start = b * blocksize;
            let end = (start + blocksize).min(nbytes);
            let slice = &raw_le[start..end];
            let blen = slice.len();
            let nelems = blen / 4;
            let mut shuffled = vec![0u8; blen];
            for i in 0..nelems {
                for j in 0..4 {
                    shuffled[j * nelems + i] = slice[i * 4 + j];
                }
            }
            let is_leftover = blen < blocksize;
            let (nsplits, split_len) = if is_leftover { (1, blen) } else { (4, blen / 4) };
            let bstart = frame.len() as i32;
            let off = blosc::BLOSC_HEADER_BYTES + b * 4;
            frame[off..off + 4].copy_from_slice(&bstart.to_le_bytes());
            for s in 0..nsplits {
                let sp = &shuffled[s * split_len..(s + 1) * split_len];
                let comp = lz4_flex::block::compress(sp);
                let payload = if comp.len() < split_len { comp.as_slice() } else { sp };
                frame.extend_from_slice(&(payload.len() as i32).to_le_bytes());
                frame.extend_from_slice(payload);
            }
        }
        let cbytes = frame.len() as i32;
        frame[0] = blosc::BLOSC_VERSION_FORMAT;
        frame[1] = 1;
        frame[2] = (blosc::BLOSC_COMPRESSOR_LZ4 << 5) | blosc::BLOSC_DOSHUFFLE;
        frame[3] = 4;
        frame[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
        frame[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
        frame[12..16].copy_from_slice(&cbytes.to_le_bytes());

        let dec = ZarrsDecoder::new(&desc).unwrap();
        // Partial decode only the short leftover block containing element (0, 15, 10) -> flat 250 -> byte offset 1000.
        let target_range = ByteRange::from_offset_len(1000, 4).unwrap();
        let partial = decode_era5_full_or_partial_bytes(
            &dec,
            &desc,
            &frame,
            &[target_range],
            false,
            &pool,
        )
        .unwrap();
        assert!(partial.is_partial());
        assert_eq!(partial.unique_decodes(), 1);
        assert_eq!(
            partial.extract_value(&desc, &[0, 15, 10]).unwrap(),
            TypedScalar::Float32(values[250])
        );

        // Whole-object integrity forces full zarrs decode and matches identically.
        let full = decode_era5_full_or_partial_bytes(
            &dec,
            &desc,
            &frame,
            &[target_range],
            true,
            &pool,
        )
        .unwrap();
        assert!(!full.is_partial());
        assert_eq!(
            full.extract_value(&desc, &[0, 15, 10]).unwrap(),
            TypedScalar::Float32(values[250])
        );
        drop((partial, full));

        // 2. Absent expected WN3 shard returns Unavailable; generic absent shard returns fill.
        let wn3_dir = repo_root().join("build/fixtures/wn3/res_0p1/temperature_2m_mean");
        let wn3_desc = ArrayDescriptor::from_v3(
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
            &std::fs::read_to_string(wn3_dir.join("zarr.json")).unwrap(),
        )
        .unwrap();
        let wn3_dec = ZarrsDecoder::new(&wn3_desc).unwrap();
        assert_eq!(
            wn3_dec
                .handle_absent_shard_object(&wn3_desc, true, &pool)
                .unwrap_err()
                .code(),
            ErrorCode::Unavailable
        );
        let fill_ok = wn3_dec
            .handle_absent_shard_object(&wn3_desc, false, &pool)
            .unwrap();
        assert_eq!(fill_ok.byte_len(), wn3_desc.decode_unit_byte_len);
        drop(fill_ok);

        assert_eq!(pool.snapshot().current_bytes, 0);
    }
}
