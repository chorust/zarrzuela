//! Checked Zarr v2 and v3 array descriptors, physical layouts, codecs, and chunk addressing.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::{ArrayPath, ColumnType, DType, ZarrzuelaError};

/// Supported Zarr metadata specification versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZarrFormat {
    V2,
    V3,
}

/// Byte order of multi-byte scalar values inside an encoded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Endianness {
    Little,
    Big,
    None,
}

/// Logical array memory ordering within a chunk (before any Zarr v3 transpose).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum StorageOrder {
    C,
    F,
}

/// Chunk-key separator character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChunkSeparator {
    Dot,
    Slash,
}

impl ChunkSeparator {
    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::Dot => '.',
            Self::Slash => '/',
        }
    }

    fn parse(raw: &str) -> Result<Self, ZarrzuelaError> {
        match raw {
            "." => Ok(Self::Dot),
            "/" => Ok(Self::Slash),
            other => Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported chunk key separator '{other}'"
            ))),
        }
    }
}

/// Chunk key encoding rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChunkKeyEncoding {
    /// Zarr v3 default encoding: `c/<i0>/<i1>/...` (or configured separator).
    Default { separator: ChunkSeparator },
    /// Zarr v2 encoding: `<i0>.<i1>...` (or configured separator).
    V2 { separator: ChunkSeparator },
}

impl ChunkKeyEncoding {
    /// Formats a chunk coordinate tuple into a store-relative key relative to the array path.
    pub fn format_key(self, coords: &[u64]) -> Result<String, ZarrzuelaError> {
        if coords.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "chunk coordinates must not be empty",
            ));
        }
        let sep = match self {
            Self::Default { separator } | Self::V2 { separator } => separator.as_char(),
        };
        let mut out = match self {
            Self::Default { .. } => {
                let mut s = String::from("c");
                s.push(sep);
                s
            }
            Self::V2 { .. } => String::new(),
        };
        for (i, c) in coords.iter().enumerate() {
            if i > 0 {
                out.push(sep);
            }
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{c}");
        }
        Ok(out)
    }
}

/// Position of the shard index table inside a `sharding_indexed` object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardIndexLocation {
    Start,
    End,
}

/// Blosc shuffle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BloscShuffle {
    NoShuffle,
    ByteShuffle,
    BitShuffle,
}

/// Parsed Blosc 1 codec metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BloscConfig {
    pub cname: String,
    pub clevel: u8,
    pub shuffle: BloscShuffle,
    pub typesize: usize,
    pub blocksize: usize,
}

/// Parsed Zstd codec metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZstdConfig {
    pub level: i32,
    pub checksum: bool,
}

/// Parsed Gzip / Zlib codec metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GzipConfig {
    pub level: u8,
}

/// Parsed bytes-to-bytes or array-to-bytes codec step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "name", rename_all = "snake_case")]
pub enum CodecSpec {
    Bytes { endian: Endianness },
    Transpose { order: Vec<usize> },
    Blosc(BloscConfig),
    Zstd(ZstdConfig),
    Gzip(GzipConfig),
    Zlib(GzipConfig),
    Crc32c,
}

/// Parsed Zarr v3 `sharding_indexed` configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardingSpec {
    pub inner_chunk_shape: Vec<u64>,
    pub inner_grid_shape: Vec<u64>,
    pub inner_chunk_count: u64,
    pub inner_codecs: Vec<CodecSpec>,
    pub index_codecs: Vec<CodecSpec>,
    pub index_location: ShardIndexLocation,
    /// Fixed index byte size when `index_codecs` is `[bytes, (crc32c)?]`.
    pub index_byte_len: Option<u64>,
}

/// Complete validated codec pipeline for an array.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodecPipeline {
    pub sharding: Option<ShardingSpec>,
    pub codecs: Vec<CodecSpec>,
    pub has_filters: bool,
}

impl CodecPipeline {
    /// Returns the effective endianness declared by the `bytes` codec (or `None` for 1-byte dtypes).
    #[must_use]
    pub fn endianness(&self) -> Option<Endianness> {
        let slice = match &self.sharding {
            Some(s) => &s.inner_codecs,
            None => &self.codecs,
        };
        slice.iter().find_map(|c| match c {
            CodecSpec::Bytes { endian } => Some(*endian),
            _ => None,
        })
    }

    /// Returns the `transpose` permutation if present.
    #[must_use]
    pub fn transpose_order(&self) -> Option<&[usize]> {
        let slice = match &self.sharding {
            Some(s) => &s.inner_codecs,
            None => &self.codecs,
        };
        slice.iter().find_map(|c| match c {
            CodecSpec::Transpose { order } => Some(order.as_slice()),
            _ => None,
        })
    }

    /// Returns the Blosc configuration when using a single Blosc compression codec.
    #[must_use]
    pub fn blosc_config(&self) -> Option<&BloscConfig> {
        if self.sharding.is_some() {
            return None;
        }
        let bloscs: Vec<&BloscConfig> = self
            .codecs
            .iter()
            .filter_map(|c| match c {
                CodecSpec::Blosc(cfg) => Some(cfg),
                _ => None,
            })
            .collect();
        if bloscs.len() == 1 {
            Some(bloscs[0])
        } else {
            None
        }
    }
}

/// Typed fill or declared-missing marker value preserved from metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum FillValue {
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
}

impl FillValue {
    /// Compares two fill values treating `NaN == NaN` for missing-value matching.
    #[must_use]
    pub fn matches_value(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::UInt(a), Self::UInt(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => (a.is_nan() && b.is_nan()) || a == b,
            _ => false,
        }
    }

    /// Interprets this marker as `f64` for floating or packed comparisons.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Bool(_) => None,
            Self::Int(v) => Some(*v as f64),
            Self::UInt(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
        }
    }
}

/// Linear packing transform: `decoded = raw * scale_factor + add_offset` (after masking missing values).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PackingParams {
    pub scale_factor: f64,
    pub add_offset: f64,
}

impl PackingParams {
    pub fn new(scale_factor: f64, add_offset: f64) -> Result<Self, ZarrzuelaError> {
        if !scale_factor.is_finite() || !add_offset.is_finite() {
            return Err(ZarrzuelaError::corrupt_data(
                "scale_factor and add_offset must be finite",
            ));
        }
        Ok(Self {
            scale_factor,
            add_offset,
        })
    }

    #[must_use]
    pub fn unpack(self, raw: f64) -> f64 {
        raw * self.scale_factor + self.add_offset
    }
}

/// Axis descriptor linking dimension name, logical size, and chunk/inner-chunk sizes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisSpec {
    pub index: usize,
    pub name: String,
    pub len: u64,
    pub chunk_len: u64,
    pub inner_chunk_len: Option<u64>,
    pub outer_grid_len: u64,
}

/// Valid logical extent of one block along a single axis after edge clipping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockExtent {
    pub logical_start: u64,
    pub valid_len: u64,
    pub physical_len: u64,
}

impl BlockExtent {
    #[must_use]
    pub const fn is_padded(self) -> bool {
        self.valid_len < self.physical_len
    }
}

/// Fully validated Zarr v2 or v3 array descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrayDescriptor {
    pub zarr_format: ZarrFormat,
    pub array_path: ArrayPath,
    pub metadata_digest: String,
    pub axes: Vec<AxisSpec>,
    pub shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    pub outer_grid_shape: Vec<u64>,
    pub element_count: u64,
    pub chunk_element_count: u64,
    pub chunk_byte_len: u64,
    pub decode_unit_shape: Vec<u64>,
    pub decode_unit_element_count: u64,
    pub decode_unit_byte_len: u64,
    pub dtype: DType,
    pub endianness: Endianness,
    pub storage_order: StorageOrder,
    pub physical_order: Vec<usize>,
    pub physical_element_strides: Vec<u64>,
    pub physical_byte_strides: Vec<u64>,
    pub chunk_key_encoding: ChunkKeyEncoding,
    pub codec_pipeline: CodecPipeline,
    pub fill_value: Option<FillValue>,
    pub missing_values: Vec<FillValue>,
    pub packing: Option<PackingParams>,
    pub units: Option<String>,
    pub raw_metadata_json: String,
    pub raw_attrs_json: Option<String>,
}

impl ArrayDescriptor {
    /// Parses a Zarr v2 array from `.zarray` and optional `.zattrs` JSON strings.
    pub fn from_v2(
        array_path: ArrayPath,
        zarray_json: &str,
        zattrs_json: Option<&str>,
    ) -> Result<Self, ZarrzuelaError> {
        let meta: Value = serde_json::from_str(zarray_json)
            .map_err(|e| ZarrzuelaError::corrupt_data(format!("invalid .zarray JSON: {e}")))?;
        let obj = meta
            .as_object()
            .ok_or_else(|| ZarrzuelaError::corrupt_data(".zarray must be a JSON object"))?;

        let zarr_format = obj
            .get("zarr_format")
            .and_then(Value::as_u64)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid zarr_format"))?;
        if zarr_format != 2 {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "expected zarr_format 2 in .zarray, got {zarr_format}"
            )));
        }

        let attrs_val: Option<Value> = match zattrs_json {
            Some(raw) => {
                let v: Value = serde_json::from_str(raw).map_err(|e| {
                    ZarrzuelaError::corrupt_data(format!("invalid .zattrs JSON: {e}"))
                })?;
                if !v.is_object() {
                    return Err(ZarrzuelaError::corrupt_data(
                        ".zattrs must be a JSON object",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        let attrs = attrs_val.as_ref().and_then(Value::as_object);

        let shape = parse_u64_array(obj.get("shape"), "shape")?;
        let chunk_shape = parse_u64_array(obj.get("chunks"), "chunks")?;
        if shape.is_empty() {
            return Err(ZarrzuelaError::unsupported_layout(
                "rank-0 arrays are unsupported",
            ));
        }
        if shape.len() != chunk_shape.len() {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "shape rank ({}) does not match chunks rank ({})",
                shape.len(),
                chunk_shape.len()
            )));
        }

        let dtype_str = obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid v2 dtype"))?;
        let (dtype, endianness) = parse_v2_dtype(dtype_str)?;

        let storage_order = match obj.get("order").and_then(Value::as_str) {
            Some("C") => StorageOrder::C,
            Some("F") => StorageOrder::F,
            Some(other) => {
                return Err(ZarrzuelaError::unsupported_layout(format!(
                    "unsupported v2 array order '{other}'"
                )));
            }
            None => return Err(ZarrzuelaError::corrupt_data("missing v2 array order")),
        };

        let separator = match obj.get("dimension_separator") {
            None | Some(Value::Null) => ChunkSeparator::Dot,
            Some(Value::String(s)) => ChunkSeparator::parse(s)?,
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "dimension_separator must be a string",
                ));
            }
        };
        let chunk_key_encoding = ChunkKeyEncoding::V2 { separator };

        let has_filters = match obj.get("filters") {
            None | Some(Value::Null) => false,
            Some(Value::Array(arr)) if arr.is_empty() => false,
            Some(Value::Array(_)) => {
                return Err(ZarrzuelaError::unsupported_layout(
                    "external v2 filters are unsupported",
                ));
            }
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "v2 filters must be null or an array",
                ));
            }
        };

        let mut codecs = vec![CodecSpec::Bytes { endian: endianness }];
        match obj.get("compressor") {
            None | Some(Value::Null) => {}
            Some(comp) => codecs.push(parse_v2_compressor(comp, dtype)?),
        }
        let codec_pipeline = CodecPipeline {
            sharding: None,
            codecs,
            has_filters,
        };

        let dim_names = match attrs.and_then(|a| a.get("_ARRAY_DIMENSIONS")) {
            None | Some(Value::Null) => vec![None; shape.len()],
            Some(Value::Array(arr)) => {
                if arr.len() != shape.len() {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "_ARRAY_DIMENSIONS length ({}) does not match rank ({})",
                        arr.len(),
                        shape.len()
                    )));
                }
                arr.iter()
                    .map(|v| match v {
                        Value::Null => Ok(None),
                        Value::String(s) => Ok(Some(s.clone())),
                        _ => Err(ZarrzuelaError::corrupt_data(
                            "_ARRAY_DIMENSIONS entries must be strings or null",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "_ARRAY_DIMENSIONS must be an array",
                ));
            }
        };

        let fill_value = parse_fill_value(obj.get("fill_value"), dtype)?;
        let missing_values = parse_missing_values(attrs, dtype, false)?;
        let packing = parse_packing_params(attrs)?;
        let units = parse_units(attrs)?;
        let digest = compute_metadata_digest(ZarrFormat::V2, zarray_json, zattrs_json);

        Self::build(BuildParams {
            zarr_format: ZarrFormat::V2,
            array_path,
            metadata_digest: digest,
            dim_names,
            shape,
            chunk_shape,
            dtype,
            endianness,
            storage_order,
            chunk_key_encoding,
            codec_pipeline,
            fill_value,
            missing_values,
            packing,
            units,
            raw_metadata_json: zarray_json.to_owned(),
            raw_attrs_json: zattrs_json.map(ToOwned::to_owned),
        })
    }

    /// Parses a Zarr v3 array from `zarr.json`.
    pub fn from_v3(array_path: ArrayPath, zarr_json: &str) -> Result<Self, ZarrzuelaError> {
        let meta: Value = serde_json::from_str(zarr_json)
            .map_err(|e| ZarrzuelaError::corrupt_data(format!("invalid zarr.json: {e}")))?;
        let obj = meta
            .as_object()
            .ok_or_else(|| ZarrzuelaError::corrupt_data("zarr.json must be a JSON object"))?;

        let zarr_format = obj
            .get("zarr_format")
            .and_then(Value::as_u64)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid zarr_format"))?;
        if zarr_format != 3 {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "expected zarr_format 3 in zarr.json, got {zarr_format}"
            )));
        }

        match obj.get("node_type").and_then(Value::as_str) {
            Some("array") => {}
            Some("group") => {
                return Err(ZarrzuelaError::unsupported_layout(
                    "path resolves to a Zarr group, not a numeric array",
                ));
            }
            Some(other) => {
                return Err(ZarrzuelaError::unsupported_layout(format!(
                    "unsupported Zarr node_type '{other}'"
                )));
            }
            None => return Err(ZarrzuelaError::corrupt_data("missing node_type in zarr.json")),
        }

        if let Some(st) = obj.get("storage_transformers") {
            match st {
                Value::Null => {}
                Value::Array(arr) if arr.is_empty() => {}
                Value::Array(_) => {
                    return Err(ZarrzuelaError::unsupported_layout(
                        "storage_transformers are unsupported",
                    ));
                }
                _ => {
                    return Err(ZarrzuelaError::corrupt_data(
                        "storage_transformers must be an array",
                    ));
                }
            }
        }

        let shape = parse_u64_array(obj.get("shape"), "shape")?;
        if shape.is_empty() {
            return Err(ZarrzuelaError::unsupported_layout(
                "rank-0 arrays are unsupported",
            ));
        }

        let dtype_str = obj
            .get("data_type")
            .and_then(Value::as_str)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid v3 data_type"))?;
        let dtype = parse_v3_dtype(dtype_str)?;

        let chunk_shape = parse_v3_chunk_grid(obj.get("chunk_grid"), shape.len())?;
        let chunk_key_encoding = parse_v3_chunk_key_encoding(obj.get("chunk_key_encoding"))?;
        let codec_pipeline = parse_v3_codecs(obj.get("codecs"), &chunk_shape, dtype)?;

        let endianness = if dtype.byte_width() == 1 {
            Endianness::None
        } else {
            codec_pipeline.endianness().unwrap_or(Endianness::Little)
        };

        let dim_names = match obj.get("dimension_names") {
            None | Some(Value::Null) => vec![None; shape.len()],
            Some(Value::Array(arr)) => {
                if arr.len() != shape.len() {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "dimension_names length ({}) does not match rank ({})",
                        arr.len(),
                        shape.len()
                    )));
                }
                arr.iter()
                    .map(|v| match v {
                        Value::Null => Ok(None),
                        Value::String(s) => Ok(Some(s.clone())),
                        _ => Err(ZarrzuelaError::corrupt_data(
                            "dimension_names entries must be strings or null",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "dimension_names must be an array or null",
                ));
            }
        };

        let attrs = match obj.get("attributes") {
            None | Some(Value::Null) => None,
            Some(Value::Object(map)) => Some(map),
            Some(_) => {
                return Err(ZarrzuelaError::corrupt_data(
                    "attributes must be a JSON object",
                ));
            }
        };
        let fill_value = parse_fill_value(obj.get("fill_value"), dtype)?;
        let missing_values = parse_missing_values(attrs, dtype, true)?;
        let packing = parse_packing_params(attrs)?;
        let units = parse_units(attrs)?;
        let digest = compute_metadata_digest(ZarrFormat::V3, zarr_json, None);

        Self::build(BuildParams {
            zarr_format: ZarrFormat::V3,
            array_path,
            metadata_digest: digest,
            dim_names,
            shape,
            chunk_shape,
            dtype,
            endianness,
            storage_order: StorageOrder::C,
            chunk_key_encoding,
            codec_pipeline,
            fill_value,
            missing_values,
            packing,
            units,
            raw_metadata_json: zarr_json.to_owned(),
            raw_attrs_json: None,
        })
    }

    fn build(p: BuildParams) -> Result<Self, ZarrzuelaError> {
        let rank = p.shape.len();
        let mut seen_names = BTreeSet::new();
        let mut axes = Vec::with_capacity(rank);
        let mut outer_grid_shape = Vec::with_capacity(rank);

        let inner_shape = p
            .codec_pipeline
            .sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice());

        for i in 0..rank {
            let chunk_len = p.chunk_shape[i];
            if chunk_len == 0 {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "chunk dimension {i} must be positive"
                )));
            }
            let raw_name = p.dim_names[i].as_deref();
            let name = match raw_name {
                Some("") => {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "axis {i} name must not be empty"
                    )));
                }
                Some(n) => n.to_owned(),
                None => format!("dim_{i}"),
            };
            if !seen_names.insert(name.clone()) {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "duplicate axis name '{name}'"
                )));
            }
            let outer_grid_len = if p.shape[i] == 0 {
                0
            } else {
                p.shape[i].div_ceil(chunk_len)
            };
            let inner_chunk_len = inner_shape.map(|s| s[i]);
            axes.push(AxisSpec {
                index: i,
                name,
                len: p.shape[i],
                chunk_len,
                inner_chunk_len,
                outer_grid_len,
            });
            outer_grid_shape.push(outer_grid_len);
        }

        let element_count = checked_product(&p.shape, "array shape product overflow")?;
        let chunk_element_count = checked_product(&p.chunk_shape, "chunk shape product overflow")?;
        let byte_width = p.dtype.byte_width() as u64;
        let chunk_byte_len = chunk_element_count
            .checked_mul(byte_width)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("chunk byte length overflow"))?;

        let decode_unit_shape = inner_shape
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| p.chunk_shape.clone());
        let decode_unit_element_count =
            checked_product(&decode_unit_shape, "decode unit shape product overflow")?;
        let decode_unit_byte_len = decode_unit_element_count
            .checked_mul(byte_width)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("decode unit byte length overflow"))?;

        // Determine physical axis order and strides inside one decoded unit.
        let physical_order: Vec<usize> = match p.codec_pipeline.transpose_order() {
            Some(perm) => perm.to_vec(),
            None => match p.storage_order {
                StorageOrder::C => (0..rank).collect(),
                StorageOrder::F => (0..rank).rev().collect(),
            },
        };
        let mut physical_element_strides = vec![0u64; rank];
        let mut physical_byte_strides = vec![0u64; rank];
        let mut stride = 1u64;
        for &axis in physical_order.iter().rev() {
            physical_element_strides[axis] = stride;
            physical_byte_strides[axis] = stride
                .checked_mul(byte_width)
                .ok_or_else(|| ZarrzuelaError::corrupt_data("physical byte stride overflow"))?;
            stride = stride
                .checked_mul(decode_unit_shape[axis])
                .ok_or_else(|| ZarrzuelaError::corrupt_data("physical stride product overflow"))?;
        }

        Ok(Self {
            zarr_format: p.zarr_format,
            array_path: p.array_path,
            metadata_digest: p.metadata_digest,
            axes,
            shape: p.shape,
            chunk_shape: p.chunk_shape,
            outer_grid_shape,
            element_count,
            chunk_element_count,
            chunk_byte_len,
            decode_unit_shape,
            decode_unit_element_count,
            decode_unit_byte_len,
            dtype: p.dtype,
            endianness: p.endianness,
            storage_order: p.storage_order,
            physical_order,
            physical_element_strides,
            physical_byte_strides,
            chunk_key_encoding: p.chunk_key_encoding,
            codec_pipeline: p.codec_pipeline,
            fill_value: p.fill_value,
            missing_values: p.missing_values,
            packing: p.packing,
            units: p.units,
            raw_metadata_json: p.raw_metadata_json,
            raw_attrs_json: p.raw_attrs_json,
        })
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    #[must_use]
    pub fn is_packed(&self) -> bool {
        self.packing.is_some()
    }

    /// Output DuckDB column type for the measurement value (packed always promotes to `DOUBLE`).
    #[must_use]
    pub fn value_column_type(&self) -> ColumnType {
        self.dtype.column_type(self.is_packed())
    }

    /// Looks up an axis index by exact name (case-sensitive).
    #[must_use]
    pub fn axis_index(&self, name: &str) -> Option<usize> {
        self.axes.iter().find(|a| a.name == name).map(|a| a.index)
    }

    /// Returns the sharding metadata if this array uses Zarr v3 `sharding_indexed`.
    #[must_use]
    pub fn sharding(&self) -> Option<&ShardingSpec> {
        self.codec_pipeline.sharding.as_ref()
    }

    /// Returns `true` when this array matches the validated ERA5 Blosc 1 LZ4
    /// byte-shuffled little-endian C-order float32 partial-block decode fast path
    /// with no external filters or extra codecs.
    #[must_use]
    pub fn is_blosc_lz4_partial_eligible(&self) -> bool {
        if self.dtype != DType::Float32
            || self.endianness != Endianness::Little
            || self.storage_order != StorageOrder::C
            || self.codec_pipeline.has_filters
            || self.codec_pipeline.sharding.is_some()
            || self.codec_pipeline.transpose_order().is_some()
        {
            return false;
        }
        matches!(
            self.codec_pipeline.codecs.as_slice(),
            [CodecSpec::Bytes { endian: Endianness::Little }, CodecSpec::Blosc(cfg)]
                if cfg.cname == "lz4"
                    && cfg.shuffle == BloscShuffle::ByteShuffle
                    && cfg.typesize == 4
        )
    }

    /// Formats a full store-relative object key (`<array_path>/<encoded_coords>`).
    pub fn chunk_object_key(&self, outer_coords: &[u64]) -> Result<String, ZarrzuelaError> {
        if outer_coords.len() != self.rank() {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "chunk coordinates rank {} does not match array rank {}",
                outer_coords.len(),
                self.rank()
            )));
        }
        for (i, (&c, &limit)) in outer_coords
            .iter()
            .zip(self.outer_grid_shape.iter())
            .enumerate()
        {
            if c >= limit {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "chunk coordinate {c} out of range on axis {i} (grid len {limit})"
                )));
            }
        }
        let encoded = self.chunk_key_encoding.format_key(outer_coords)?;
        Ok(format!("{}/{encoded}", self.array_path.as_str()))
    }

    /// Computes clipped logical extents for an outer chunk (or unsharded block).
    pub fn clipped_outer_extent(
        &self,
        outer_coords: &[u64],
    ) -> Result<Vec<BlockExtent>, ZarrzuelaError> {
        self.clipped_extent_for(outer_coords, &self.chunk_shape, &self.outer_grid_shape)
    }

    /// Computes clipped logical extents for an inner decode unit given outer and inner coordinates.
    pub fn clipped_unit_extent(
        &self,
        outer_coords: &[u64],
        inner_coords: Option<&[u64]>,
    ) -> Result<Vec<BlockExtent>, ZarrzuelaError> {
        let Some(sharding) = &self.codec_pipeline.sharding else {
            if inner_coords.is_some() {
                return Err(ZarrzuelaError::invalid_selection(
                    "inner coordinates supplied for non-sharded array",
                ));
            }
            return self.clipped_outer_extent(outer_coords);
        };
        let inner = inner_coords.ok_or_else(|| {
            ZarrzuelaError::invalid_selection("inner coordinates required for sharded array")
        })?;
        if outer_coords.len() != self.rank() || inner.len() != self.rank() {
            return Err(ZarrzuelaError::invalid_selection(
                "coordinate rank mismatch for sharded unit extent",
            ));
        }
        let mut out = Vec::with_capacity(self.rank());
        for i in 0..self.rank() {
            if outer_coords[i] >= self.outer_grid_shape[i] {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "outer coordinate out of range on axis {i}"
                )));
            }
            if inner[i] >= sharding.inner_grid_shape[i] {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "inner coordinate out of range on axis {i}"
                )));
            }
            let shard_base = outer_coords[i]
                .checked_mul(self.chunk_shape[i])
                .ok_or_else(|| ZarrzuelaError::invalid_selection("shard offset overflow"))?;
            let inner_off = inner[i]
                .checked_mul(sharding.inner_chunk_shape[i])
                .ok_or_else(|| ZarrzuelaError::invalid_selection("inner offset overflow"))?;
            let logical_start = shard_base
                .checked_add(inner_off)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("unit offset overflow"))?;
            let physical_len = sharding.inner_chunk_shape[i];
            let valid_len = self.shape[i].saturating_sub(logical_start).min(physical_len);
            out.push(BlockExtent {
                logical_start,
                valid_len,
                physical_len,
            });
        }
        Ok(out)
    }

    /// Computes physical byte offset inside a decoded unit for unit-local coordinates.
    pub fn unit_local_byte_offset(&self, local_coords: &[u64]) -> Result<u64, ZarrzuelaError> {
        if local_coords.len() != self.rank() {
            return Err(ZarrzuelaError::invalid_selection(
                "local coordinates rank mismatch",
            ));
        }
        let mut offset = 0u64;
        for i in 0..self.rank() {
            if local_coords[i] >= self.decode_unit_shape[i] {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "local coordinate {} out of unit bounds {} on axis {i}",
                    local_coords[i], self.decode_unit_shape[i]
                )));
            }
            let term = local_coords[i]
                .checked_mul(self.physical_byte_strides[i])
                .ok_or_else(|| ZarrzuelaError::invalid_selection("byte offset overflow"))?;
            offset = offset
                .checked_add(term)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("byte offset overflow"))?;
        }
        Ok(offset)
    }

    /// Returns `true` if `candidate` matches a declared missing marker (distinct from valid fill).
    #[must_use]
    pub fn is_declared_missing(&self, candidate: &FillValue) -> bool {
        self.missing_values.iter().any(|m| m.matches_value(candidate))
    }

    fn clipped_extent_for(
        &self,
        coords: &[u64],
        block_shape: &[u64],
        grid_shape: &[u64],
    ) -> Result<Vec<BlockExtent>, ZarrzuelaError> {
        if coords.len() != self.rank() {
            return Err(ZarrzuelaError::invalid_selection(
                "block coordinate rank mismatch",
            ));
        }
        let mut out = Vec::with_capacity(self.rank());
        for i in 0..self.rank() {
            if coords[i] >= grid_shape[i] {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "block coordinate out of range on axis {i}"
                )));
            }
            let logical_start = coords[i]
                .checked_mul(block_shape[i])
                .ok_or_else(|| ZarrzuelaError::invalid_selection("block offset overflow"))?;
            let physical_len = block_shape[i];
            let valid_len = self.shape[i].saturating_sub(logical_start).min(physical_len);
            out.push(BlockExtent {
                logical_start,
                valid_len,
                physical_len,
            });
        }
        Ok(out)
    }
}

struct BuildParams {
    zarr_format: ZarrFormat,
    array_path: ArrayPath,
    metadata_digest: String,
    dim_names: Vec<Option<String>>,
    shape: Vec<u64>,
    chunk_shape: Vec<u64>,
    dtype: DType,
    endianness: Endianness,
    storage_order: StorageOrder,
    chunk_key_encoding: ChunkKeyEncoding,
    codec_pipeline: CodecPipeline,
    fill_value: Option<FillValue>,
    missing_values: Vec<FillValue>,
    packing: Option<PackingParams>,
    units: Option<String>,
    raw_metadata_json: String,
    raw_attrs_json: Option<String>,
}

fn checked_product(dims: &[u64], msg: &str) -> Result<u64, ZarrzuelaError> {
    let mut prod = 1u64;
    for &d in dims {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| ZarrzuelaError::corrupt_data(msg))?;
    }
    Ok(prod)
}

fn compute_metadata_digest(
    format: ZarrFormat,
    meta_json: &str,
    attrs_json: Option<&str>,
) -> String {
    let mut hasher = Sha256::new();
    match format {
        ZarrFormat::V2 => hasher.update(b"zarr-v2\0"),
        ZarrFormat::V3 => hasher.update(b"zarr-v3\0"),
    }
    hasher.update((meta_json.len() as u64).to_le_bytes());
    hasher.update(meta_json.as_bytes());
    match attrs_json {
        Some(attrs) => {
            hasher.update([1u8]);
            hasher.update((attrs.len() as u64).to_le_bytes());
            hasher.update(attrs.as_bytes());
        }
        None => hasher.update([0u8]),
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn parse_u64_array(val: Option<&Value>, field: &str) -> Result<Vec<u64>, ZarrzuelaError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| ZarrzuelaError::corrupt_data(format!("missing or invalid '{field}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_u64().ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!("'{field}' entries must be non-negative integers"))
        })?;
        out.push(n);
    }
    Ok(out)
}

fn parse_v2_dtype(raw: &str) -> Result<(DType, Endianness), ZarrzuelaError> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "invalid v2 dtype '{raw}'"
        )));
    }
    let endian = match bytes[0] {
        b'<' => Endianness::Little,
        b'>' => Endianness::Big,
        b'|' => Endianness::None,
        _ => {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported v2 dtype endianness '{raw}'"
            )));
        }
    };
    let kind = &raw[1..];
    let dtype = match kind {
        "b1" => DType::Bool,
        "i1" => DType::Int8,
        "i2" => DType::Int16,
        "i4" => DType::Int32,
        "i8" => DType::Int64,
        "u1" => DType::UInt8,
        "u2" => DType::UInt16,
        "u4" => DType::UInt32,
        "u8" => DType::UInt64,
        "f2" => DType::Float16,
        "f4" => DType::Float32,
        "f8" => DType::Float64,
        _ => {
            return Err(ZarrzuelaError::unsupported_layout(format!(
                "unsupported v2 numeric dtype '{raw}'"
            )));
        }
    };
    let resolved_endian = if dtype.byte_width() == 1 {
        Endianness::None
    } else if endian == Endianness::None {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "multi-byte v2 dtype '{raw}' must declare endianness"
        )));
    } else {
        endian
    };
    Ok((dtype, resolved_endian))
}

fn parse_v3_dtype(raw: &str) -> Result<DType, ZarrzuelaError> {
    match raw {
        "bool" => Ok(DType::Bool),
        "int8" => Ok(DType::Int8),
        "int16" => Ok(DType::Int16),
        "int32" => Ok(DType::Int32),
        "int64" => Ok(DType::Int64),
        "uint8" => Ok(DType::UInt8),
        "uint16" => Ok(DType::UInt16),
        "uint32" => Ok(DType::UInt32),
        "uint64" => Ok(DType::UInt64),
        "float16" => Ok(DType::Float16),
        "float32" => Ok(DType::Float32),
        "float64" => Ok(DType::Float64),
        other => Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported v3 data_type '{other}'"
        ))),
    }
}

fn parse_v2_compressor(comp: &Value, dtype: DType) -> Result<CodecSpec, ZarrzuelaError> {
    let obj = comp
        .as_object()
        .ok_or_else(|| ZarrzuelaError::corrupt_data("v2 compressor must be an object or null"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("v2 compressor missing 'id'"))?;
    match id {
        "blosc" => {
            let cname = obj
                .get("cname")
                .and_then(Value::as_str)
                .ok_or_else(|| ZarrzuelaError::corrupt_data("blosc compressor missing 'cname'"))?
                .to_owned();
            let clevel = obj
                .get("clevel")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .min(9) as u8;
            let shuffle = match obj.get("shuffle").and_then(Value::as_i64).unwrap_or(-1) {
                0 => BloscShuffle::NoShuffle,
                1 => BloscShuffle::ByteShuffle,
                2 => BloscShuffle::BitShuffle,
                -1 => {
                    if dtype.byte_width() == 1 {
                        BloscShuffle::NoShuffle
                    } else {
                        BloscShuffle::ByteShuffle
                    }
                }
                other => {
                    return Err(ZarrzuelaError::unsupported_layout(format!(
                        "unsupported blosc shuffle mode {other}"
                    )));
                }
            };
            let blocksize = obj
                .get("blocksize")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            Ok(CodecSpec::Blosc(BloscConfig {
                cname,
                clevel,
                shuffle,
                typesize: dtype.byte_width(),
                blocksize,
            }))
        }
        "zstd" => {
            let level = obj.get("level").and_then(Value::as_i64).unwrap_or(0) as i32;
            Ok(CodecSpec::Zstd(ZstdConfig {
                level,
                checksum: false,
            }))
        }
        "gzip" => {
            let level = obj.get("level").and_then(Value::as_u64).unwrap_or(5) as u8;
            Ok(CodecSpec::Gzip(GzipConfig { level }))
        }
        "zlib" => {
            let level = obj.get("level").and_then(Value::as_u64).unwrap_or(5) as u8;
            Ok(CodecSpec::Zlib(GzipConfig { level }))
        }
        other => Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported v2 compressor '{other}'"
        ))),
    }
}

fn parse_v3_chunk_grid(val: Option<&Value>, rank: usize) -> Result<Vec<u64>, ZarrzuelaError> {
    let obj = val
        .and_then(Value::as_object)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid v3 chunk_grid"))?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("chunk_grid missing 'name'"))?;
    if name != "regular" {
        return Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported v3 chunk_grid '{name}'"
        )));
    }
    let cfg = obj
        .get("configuration")
        .and_then(Value::as_object)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("chunk_grid missing 'configuration'"))?;
    let chunk_shape = parse_u64_array(cfg.get("chunk_shape"), "chunk_shape")?;
    if chunk_shape.len() != rank {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "chunk_shape rank ({}) does not match shape rank ({rank})",
            chunk_shape.len()
        )));
    }
    Ok(chunk_shape)
}

fn parse_v3_chunk_key_encoding(val: Option<&Value>) -> Result<ChunkKeyEncoding, ZarrzuelaError> {
    let obj = val.and_then(Value::as_object).ok_or_else(|| {
        ZarrzuelaError::corrupt_data("missing or invalid v3 chunk_key_encoding")
    })?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("chunk_key_encoding missing 'name'"))?;
    let sep_opt = obj
        .get("configuration")
        .and_then(Value::as_object)
        .and_then(|c| c.get("separator"))
        .and_then(Value::as_str);
    match name {
        "default" => {
            let separator = match sep_opt {
                Some(s) => ChunkSeparator::parse(s)?,
                None => ChunkSeparator::Slash,
            };
            Ok(ChunkKeyEncoding::Default { separator })
        }
        "v2" => {
            let separator = match sep_opt {
                Some(s) => ChunkSeparator::parse(s)?,
                None => ChunkSeparator::Dot,
            };
            Ok(ChunkKeyEncoding::V2 { separator })
        }
        other => Err(ZarrzuelaError::unsupported_layout(format!(
            "unsupported v3 chunk_key_encoding '{other}'"
        ))),
    }
}

fn parse_v3_codecs(
    val: Option<&Value>,
    outer_chunk_shape: &[u64],
    dtype: DType,
) -> Result<CodecPipeline, ZarrzuelaError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("missing or invalid v3 codecs"))?;
    if arr.is_empty() {
        return Err(ZarrzuelaError::corrupt_data("v3 codecs must not be empty"));
    }

    if let Some(first_name) = arr[0].get("name").and_then(Value::as_str)
        && first_name == "sharding_indexed"
    {
        if arr.len() != 1 {
            return Err(ZarrzuelaError::unsupported_layout(
                "outer codecs alongside sharding_indexed are unsupported",
            ));
        }
        let cfg = arr[0]
            .get("configuration")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ZarrzuelaError::corrupt_data("sharding_indexed missing 'configuration'")
            })?;
        let inner_chunk_shape = parse_u64_array(cfg.get("chunk_shape"), "inner chunk_shape")?;
        if inner_chunk_shape.len() != outer_chunk_shape.len() {
            return Err(ZarrzuelaError::corrupt_data(
                "sharding inner chunk_shape rank mismatch",
            ));
        }
        let mut inner_grid_shape = Vec::with_capacity(inner_chunk_shape.len());
        for (i, (&outer, &inner)) in outer_chunk_shape
            .iter()
            .zip(inner_chunk_shape.iter())
            .enumerate()
        {
            if inner == 0 {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "sharding inner chunk dimension {i} must be positive"
                )));
            }
            if outer == 0 || !outer.is_multiple_of(inner) {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "shard dimension {i} ({outer}) is not evenly divisible by inner chunk ({inner})"
                )));
            }
            inner_grid_shape.push(outer / inner);
        }
        let inner_chunk_count =
            checked_product(&inner_grid_shape, "sharding inner grid product overflow")?;

        let inner_codecs = parse_v3_codec_list(cfg.get("codecs"), outer_chunk_shape.len(), dtype)?;
        let index_codecs =
            parse_v3_codec_list(cfg.get("index_codecs"), outer_chunk_shape.len(), dtype)?;
        let index_location = match cfg.get("index_location").and_then(Value::as_str) {
            None | Some("end") => ShardIndexLocation::End,
            Some("start") => ShardIndexLocation::Start,
            Some(other) => {
                return Err(ZarrzuelaError::corrupt_data(format!(
                    "invalid sharding index_location '{other}'"
                )));
            }
        };
        let index_byte_len = compute_fixed_shard_index_bytes(inner_chunk_count, &index_codecs)?;

        return Ok(CodecPipeline {
            sharding: Some(ShardingSpec {
                inner_chunk_shape,
                inner_grid_shape,
                inner_chunk_count,
                inner_codecs,
                index_codecs,
                index_location,
                index_byte_len,
            }),
            codecs: Vec::new(),
            has_filters: false,
        });
    }

    let codecs = parse_v3_codec_list(val, outer_chunk_shape.len(), dtype)?;
    Ok(CodecPipeline {
        sharding: None,
        codecs,
        has_filters: false,
    })
}

fn compute_fixed_shard_index_bytes(
    inner_chunk_count: u64,
    index_codecs: &[CodecSpec],
) -> Result<Option<u64>, ZarrzuelaError> {
    let payload = inner_chunk_count
        .checked_mul(16)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("shard index size overflow"))?;
    match index_codecs {
        [CodecSpec::Bytes { .. }] => Ok(Some(payload)),
        [CodecSpec::Bytes { .. }, CodecSpec::Crc32c] => payload
            .checked_add(4)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("shard index size overflow"))
            .map(Some),
        _ => Ok(None),
    }
}

fn parse_v3_codec_list(
    val: Option<&Value>,
    rank: usize,
    dtype: DType,
) -> Result<Vec<CodecSpec>, ZarrzuelaError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("codec list must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let obj = entry
            .as_object()
            .ok_or_else(|| ZarrzuelaError::corrupt_data("codec entry must be an object"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("codec entry missing 'name'"))?;
        let cfg = obj.get("configuration").and_then(Value::as_object);
        let spec = match name {
            "bytes" => {
                let endian = match cfg
                    .and_then(|c| c.get("endian"))
                    .and_then(Value::as_str)
                {
                    None => {
                        if dtype.byte_width() == 1 {
                            Endianness::None
                        } else {
                            Endianness::Little
                        }
                    }
                    Some("little") => Endianness::Little,
                    Some("big") => Endianness::Big,
                    Some(other) => {
                        return Err(ZarrzuelaError::corrupt_data(format!(
                            "invalid bytes codec endian '{other}'"
                        )));
                    }
                };
                CodecSpec::Bytes { endian }
            }
            "transpose" => {
                let raw_order = parse_u64_array(cfg.and_then(|c| c.get("order")), "transpose order")?;
                if raw_order.len() != rank {
                    return Err(ZarrzuelaError::corrupt_data(
                        "transpose order length does not match array rank",
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut order = Vec::with_capacity(rank);
                for axis in raw_order {
                    let idx = axis as usize;
                    if idx >= rank || !seen.insert(idx) {
                        return Err(ZarrzuelaError::corrupt_data(
                            "transpose order must be a valid permutation of axes",
                        ));
                    }
                    order.push(idx);
                }
                CodecSpec::Transpose { order }
            }
            "blosc" => {
                let c = cfg.ok_or_else(|| {
                    ZarrzuelaError::corrupt_data("v3 blosc codec missing 'configuration'")
                })?;
                let cname = c
                    .get("cname")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ZarrzuelaError::corrupt_data("blosc missing 'cname'"))?
                    .to_owned();
                let clevel = c.get("clevel").and_then(Value::as_u64).unwrap_or(5).min(9) as u8;
                let shuffle = match c.get("shuffle").and_then(Value::as_str) {
                    Some("noshuffle") => BloscShuffle::NoShuffle,
                    Some("shuffle") => BloscShuffle::ByteShuffle,
                    Some("bitshuffle") => BloscShuffle::BitShuffle,
                    Some(other) => {
                        return Err(ZarrzuelaError::unsupported_layout(format!(
                            "unsupported v3 blosc shuffle '{other}'"
                        )));
                    }
                    None => {
                        return Err(ZarrzuelaError::corrupt_data("blosc missing 'shuffle'"));
                    }
                };
                let typesize = c
                    .get("typesize")
                    .and_then(Value::as_u64)
                    .unwrap_or(dtype.byte_width() as u64) as usize;
                let blocksize = c.get("blocksize").and_then(Value::as_u64).unwrap_or(0) as usize;
                CodecSpec::Blosc(BloscConfig {
                    cname,
                    clevel,
                    shuffle,
                    typesize,
                    blocksize,
                })
            }
            "zstd" => {
                let level = cfg
                    .and_then(|c| c.get("level"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as i32;
                let checksum = cfg
                    .and_then(|c| c.get("checksum"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                CodecSpec::Zstd(ZstdConfig { level, checksum })
            }
            "gzip" => {
                let level = cfg
                    .and_then(|c| c.get("level"))
                    .and_then(Value::as_u64)
                    .unwrap_or(5) as u8;
                CodecSpec::Gzip(GzipConfig { level })
            }
            "crc32c" => CodecSpec::Crc32c,
            other => {
                return Err(ZarrzuelaError::unsupported_layout(format!(
                    "unsupported v3 codec '{other}'"
                )));
            }
        };
        out.push(spec);
    }
    Ok(out)
}

fn parse_fill_value(val: Option<&Value>, dtype: DType) -> Result<Option<FillValue>, ZarrzuelaError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(v) => parse_typed_scalar(v, dtype).map(Some),
    }
}

fn parse_typed_scalar(val: &Value, dtype: DType) -> Result<FillValue, ZarrzuelaError> {
    if dtype == DType::Bool {
        return val
            .as_bool()
            .map(FillValue::Bool)
            .ok_or_else(|| ZarrzuelaError::corrupt_data("expected boolean fill/missing value"));
    }
    if dtype.is_float() {
        let f = match val {
            Value::Number(n) => n.as_f64().ok_or_else(|| {
                ZarrzuelaError::corrupt_data("non-representable float fill/missing value")
            })?,
            Value::String(s) => match s.as_str() {
                "NaN" => f64::NAN,
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                _ => {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "invalid float fill/missing string '{s}'"
                    )));
                }
            },
            _ => {
                return Err(ZarrzuelaError::corrupt_data(
                    "expected numeric or special float string for fill/missing value",
                ));
            }
        };
        return Ok(FillValue::Float(f));
    }
    if dtype.is_signed() {
        if let Some(i) = val.as_i64() {
            return Ok(FillValue::Int(i));
        }
        return Err(ZarrzuelaError::corrupt_data(
            "expected signed integer fill/missing value",
        ));
    }
    val.as_u64()
        .map(FillValue::UInt)
        .ok_or_else(|| ZarrzuelaError::corrupt_data("expected unsigned integer fill/missing value"))
}

fn parse_missing_values(
    attrs: Option<&serde_json::Map<String, Value>>,
    dtype: DType,
    v3: bool,
) -> Result<Vec<FillValue>, ZarrzuelaError> {
    let Some(map) = attrs else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for key in ["missing_value", "_FillValue"] {
        let Some(val) = map.get(key) else {
            continue;
        };
        if val.is_null() {
            continue;
        }
        match val {
            Value::Array(arr) => {
                for item in arr {
                    let parsed = parse_typed_scalar(item, dtype)?;
                    if !out.iter().any(|existing: &FillValue| existing.matches_value(&parsed)) {
                        out.push(parsed);
                    }
                }
            }
            // xarray stores floating-point _FillValue as a base64 little-endian double in v3.
            Value::String(encoded) if v3 && key == "_FillValue" && dtype.is_float() && encoded.len() == 12 => {
                use base64::Engine;
                let mut bytes = [0; 8];
                if base64::engine::general_purpose::STANDARD.decode_slice(encoded, &mut bytes) != Ok(8) {
                    return Err(ZarrzuelaError::corrupt_data("invalid encoded float _FillValue"));
                }
                let parsed = FillValue::Float(f64::from_le_bytes(bytes));
                if !out.iter().any(|existing| existing.matches_value(&parsed)) {
                    out.push(parsed);
                }
            }
            scalar => {
                let parsed = parse_typed_scalar(scalar, dtype)?;
                if !out.iter().any(|existing: &FillValue| existing.matches_value(&parsed)) {
                    out.push(parsed);
                }
            }
        }
    }
    Ok(out)
}

fn parse_packing_params(
    attrs: Option<&serde_json::Map<String, Value>>,
) -> Result<Option<PackingParams>, ZarrzuelaError> {
    let Some(map) = attrs else {
        return Ok(None);
    };
    let scale = map.get("scale_factor");
    let offset = map.get("add_offset");
    if scale.is_none() && offset.is_none() {
        return Ok(None);
    }
    let scale_factor = match scale {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| ZarrzuelaError::corrupt_data("scale_factor must be numeric"))?,
        None => 1.0,
    };
    let add_offset = match offset {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| ZarrzuelaError::corrupt_data("add_offset must be numeric"))?,
        None => 0.0,
    };
    PackingParams::new(scale_factor, add_offset).map(Some)
}

fn parse_units(
    attrs: Option<&serde_json::Map<String, Value>>,
) -> Result<Option<String>, ZarrzuelaError> {
    let Some(map) = attrs else {
        return Ok(None);
    };
    match map.get("units") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ZarrzuelaError::corrupt_data("units attribute must be a string")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V2_ERA5_LIKE: &str = r#"{
        "shape": [24, 5, 7],
        "chunks": [6, 3, 4],
        "dtype": "<f4",
        "fill_value": -9999.0,
        "order": "C",
        "filters": null,
        "dimension_separator": ".",
        "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
        "zarr_format": 2
    }"#;

    const V2_ATTRS: &str = r#"{
        "units": "K",
        "missing_value": -9999.0,
        "_ARRAY_DIMENSIONS": ["time", "lat", "lon"]
    }"#;

    #[test]
    fn parses_v2_blosc_and_clips_padded_edges() {
        let desc =
            ArrayDescriptor::from_v2(ArrayPath::parse("temperature").unwrap(), V2_ERA5_LIKE, Some(V2_ATTRS))
                .unwrap();
        assert_eq!(desc.zarr_format, ZarrFormat::V2);
        assert_eq!(desc.rank(), 3);
        assert_eq!(desc.outer_grid_shape, vec![4, 2, 2]);
        assert_eq!(desc.dtype, DType::Float32);
        assert_eq!(desc.endianness, Endianness::Little);
        assert_eq!(desc.storage_order, StorageOrder::C);
        assert_eq!(desc.value_column_type(), ColumnType::Float);
        assert_eq!(desc.units.as_deref(), Some("K"));
        assert!(desc.is_blosc_lz4_partial_eligible());
        assert_eq!(desc.chunk_object_key(&[3, 1, 1]).unwrap(), "temperature/3.1.1");
        assert!(desc.is_declared_missing(&FillValue::Float(-9999.0)));
        assert!(!desc.is_declared_missing(&FillValue::Float(42.5)));

        // Edge chunk [0, 1, 1] covers t=[0,6), lat=[3,5) (padded to 3), lon=[4,7) (padded to 4).
        let ext = desc.clipped_outer_extent(&[0, 1, 1]).unwrap();
        assert_eq!(ext[0].valid_len, 6);
        assert!(!ext[0].is_padded());
        assert_eq!(ext[1].logical_start, 3);
        assert_eq!(ext[1].valid_len, 2);
        assert_eq!(ext[1].physical_len, 3);
        assert!(ext[1].is_padded());
        assert_eq!(ext[2].logical_start, 4);
        assert_eq!(ext[2].valid_len, 3);
        assert_eq!(ext[2].physical_len, 4);
        assert!(ext[2].is_padded());
        assert_eq!(desc.physical_byte_strides, vec![48, 16, 4]);
        assert_eq!(desc.unit_local_byte_offset(&[1, 2, 3]).unwrap(), 48 + 32 + 12);
        assert_eq!(desc.metadata_digest.len(), 64);
    }

    #[test]
    fn parses_v2_packed_fortran_unnamed_and_slash_separator() {
        let zarray = r#"{
            "shape": [10, 4],
            "chunks": [5, 2],
            "dtype": ">i2",
            "fill_value": -32768,
            "order": "F",
            "filters": null,
            "dimension_separator": "/",
            "compressor": {"id": "gzip", "level": 4},
            "zarr_format": 2
        }"#;
        let zattrs = r#"{
            "units": "K",
            "missing_value": -32768,
            "scale_factor": 0.01,
            "add_offset": 273.15
        }"#;
        let desc =
            ArrayDescriptor::from_v2(ArrayPath::parse("packed").unwrap(), zarray, Some(zattrs))
                .unwrap();
        assert_eq!(desc.axes[0].name, "dim_0");
        assert_eq!(desc.axes[1].name, "dim_1");
        assert_eq!(desc.endianness, Endianness::Big);
        assert_eq!(desc.storage_order, StorageOrder::F);
        assert_eq!(desc.physical_byte_strides, vec![2, 10]);
        assert_eq!(desc.chunk_object_key(&[1, 0]).unwrap(), "packed/1/0");
        assert!(desc.is_packed());
        assert_eq!(desc.value_column_type(), ColumnType::Double);
        assert!(!desc.is_blosc_lz4_partial_eligible());
        assert!((desc.packing.unwrap().unpack(100.0) - 274.15).abs() < 1e-9);
    }

    #[test]
    fn parses_v3_sharded_end_and_start_index_and_unnamed_dims() {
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
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
                    ],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"}
                    ],
                    "index_location": "end"
                }
            }],
            "attributes": {"units": "K", "missing_value": -9999.0},
            "zarr_format": 3,
            "node_type": "array",
            "storage_transformers": []
        }"#;
        let desc = ArrayDescriptor::from_v3(ArrayPath::parse("unnamed").unwrap(), zarr_json).unwrap();
        assert_eq!(desc.zarr_format, ZarrFormat::V3);
        assert_eq!(desc.axes[0].name, "dim_0");
        assert_eq!(desc.axes[1].name, "dim_1");
        assert_eq!(desc.axes[2].name, "dim_2");
        assert_eq!(desc.outer_grid_shape, vec![2, 1, 1]);
        let shard = desc.sharding().unwrap();
        assert_eq!(shard.index_location, ShardIndexLocation::End);
        assert_eq!(shard.inner_grid_shape, vec![2, 2, 2]);
        assert_eq!(shard.inner_chunk_count, 8);
        assert_eq!(shard.index_byte_len, Some(8 * 16 + 4));
        assert_eq!(desc.chunk_object_key(&[1, 0, 0]).unwrap(), "unnamed/c/1/0/0");
        let ext = desc.clipped_unit_extent(&[0, 0, 0], Some(&[0, 1, 1])).unwrap();
        assert_eq!(ext[1].logical_start, 3);
        assert_eq!(ext[1].valid_len, 2);
        assert_eq!(ext[2].logical_start, 4);
        assert_eq!(ext[2].valid_len, 3);

        let start_json = zarr_json.replace("\"index_location\": \"end\"", "\"index_location\": \"start\"");
        let start_desc = ArrayDescriptor::from_v3(ArrayPath::parse("unnamed").unwrap(), &start_json).unwrap();
        assert_eq!(start_desc.sharding().unwrap().index_location, ShardIndexLocation::Start);
    }

    #[test]
    fn parses_v3_transpose_permutation_and_nan_fill() {
        let zarr_json = r#"{
            "shape": [4, 6],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
            "chunk_key_encoding": {"name": "v2", "configuration": {"separator": "."}},
            "fill_value": "NaN",
            "codecs": [
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zstd", "configuration": {"level": 1}}
            ],
            "dimension_names": ["lat", null],
            "attributes": {"missing_value": "NaN"},
            "zarr_format": 3,
            "node_type": "array"
        }"#;
        let desc = ArrayDescriptor::from_v3(ArrayPath::parse("t").unwrap(), zarr_json).unwrap();
        assert_eq!(desc.axes[0].name, "lat");
        assert_eq!(desc.axes[1].name, "dim_1");
        assert_eq!(desc.physical_order, vec![1, 0]);
        assert_eq!(desc.physical_byte_strides, vec![4, 16]);
        assert!(desc.is_declared_missing(&FillValue::Float(f64::NAN)));
        assert_eq!(desc.chunk_object_key(&[0, 0]).unwrap(), "t/0.0");
    }

    #[test]
    fn rejects_invalid_overflow_group_and_unsupported_layouts() {
        let overflow_v2 = r#"{
            "shape": [10000000000, 10000000000],
            "chunks": [10, 10],
            "dtype": "<f4",
            "fill_value": 0.0,
            "order": "C",
            "filters": null,
            "compressor": null,
            "zarr_format": 2
        }"#;
        assert_eq!(
            ArrayDescriptor::from_v2(ArrayPath::parse("ovf").unwrap(), overflow_v2, None)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::CorruptData
        );

        let zero_chunk = V2_ERA5_LIKE.replace("[6, 3, 4]", "[0, 3, 4]");
        assert_eq!(
            ArrayDescriptor::from_v2(ArrayPath::parse("zc").unwrap(), &zero_chunk, None)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::CorruptData
        );

        let bad_json = "{not json";
        assert_eq!(
            ArrayDescriptor::from_v2(ArrayPath::parse("bad").unwrap(), bad_json, None)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::CorruptData
        );

        let group_v3 = r#"{"zarr_format": 3, "node_type": "group"}"#;
        assert_eq!(
            ArrayDescriptor::from_v3(ArrayPath::parse("grp").unwrap(), group_v3)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::UnsupportedLayout
        );

        let bad_codec_v3 = r#"{
            "shape": [4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0.0,
            "codecs": [{"name": "bytes"}, {"name": "pcodec"}],
            "zarr_format": 3,
            "node_type": "array"
        }"#;
        assert_eq!(
            ArrayDescriptor::from_v3(ArrayPath::parse("pc").unwrap(), bad_codec_v3)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::UnsupportedLayout
        );

        let bad_dtype_v3 = bad_codec_v3.replace("float32", "complex64").replace("pcodec", "zstd");
        assert_eq!(
            ArrayDescriptor::from_v3(ArrayPath::parse("dt").unwrap(), &bad_dtype_v3)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::UnsupportedLayout
        );

        let with_filters = V2_ERA5_LIKE.replace("\"filters\": null", "\"filters\": [{\"id\": \"delta\"}]");
        assert_eq!(
            ArrayDescriptor::from_v2(ArrayPath::parse("flt").unwrap(), &with_filters, None)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::UnsupportedLayout
        );

        let dup_axes = V2_ATTRS.replace(r#"["time", "lat", "lon"]"#, r#"["lat", "lat", "lon"]"#);
        assert_eq!(
            ArrayDescriptor::from_v2(ArrayPath::parse("dup").unwrap(), V2_ERA5_LIKE, Some(&dup_axes))
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::CorruptData
        );

        let non_div_shard = r#"{
            "shape": [10],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0.0,
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [4],
                    "codecs": [{"name": "bytes"}],
                    "index_codecs": [{"name": "bytes"}]
                }
            }],
            "zarr_format": 3,
            "node_type": "array"
        }"#;
        assert_eq!(
            ArrayDescriptor::from_v3(ArrayPath::parse("nd").unwrap(), non_div_shard)
                .unwrap_err()
                .code(),
            crate::model::ErrorCode::CorruptData
        );

        let big_endian_blosc = V2_ERA5_LIKE.replace("\"<f4\"", "\">f4\"");
        let be_desc = ArrayDescriptor::from_v2(
            ArrayPath::parse("be").unwrap(),
            &big_endian_blosc,
            Some(V2_ATTRS),
        )
        .unwrap();
        assert!(!be_desc.is_blosc_lz4_partial_eligible());

        let blosc_with_crc = r#"{
            "shape": [4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": 0.0,
            "codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "shuffle", "typesize": 4, "blocksize": 0}},
                {"name": "crc32c"}
            ],
            "zarr_format": 3,
            "node_type": "array"
        }"#;
        let crc_desc =
            ArrayDescriptor::from_v3(ArrayPath::parse("crc").unwrap(), blosc_with_crc).unwrap();
        assert!(!crc_desc.is_blosc_lz4_partial_eligible());
    }
}
