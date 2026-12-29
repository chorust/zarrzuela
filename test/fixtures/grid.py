#!/usr/bin/env python3
"""Deterministic Zarr v2 and v3 fixture generator and independent truth builder (T012).

Uses numpy, zarr-python, and numcodecs independently of Zarrzuela.

Usage:
    .venv/bin/python test/fixtures/grid.py --output-dir build/fixtures --verify
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys
from typing import Any

import numcodecs
import numpy as np
import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, ZstdCodec

SHAPE = (24, 5, 7)
DIMS = ("time", "lat", "lon")
CHUNKS = (6, 3, 4)
SHARDS = (12, 6, 8)

PERMUTED_ORDER = (2, 0, 1)  # (lon, time, lat)
PERMUTED_DIMS = ("lon", "time", "lat")
PERMUTED_SHAPE = (7, 24, 5)
PERMUTED_CHUNKS = (4, 6, 3)
PERMUTED_SHARDS = (8, 12, 6)

FILL_MISSING_F32 = np.float32(-9999.0)
FILL_VALID_F32 = np.float32(42.5)
FILL_MISSING_I16 = np.int16(-32768)
SCALE_FACTOR = 0.01
ADD_OFFSET = 273.15
UNITS_TEMP = "K"

MISSING_CELLS = [(0, 3, 4), (2, 1, 2)]
ABSENT_TIME_START = 12

STATIONS = [[1, 2], [3, 4], [1, 2]]
EDGE_WINDOW = {"time": [0, 1], "lat": [3, 5], "lon": [4, 7]}
DUPLICATE_POINT = [1, 2]
DUPLICATE_COUNT = 2500


def _make_base_temperature() -> np.ndarray:
    """Create exact integer-valued float32 array with distinct values by index."""
    t = np.arange(SHAPE[0], dtype=np.int32)[:, None, None]
    lat = np.arange(SHAPE[1], dtype=np.int32)[None, :, None]
    lon = np.arange(SHAPE[2], dtype=np.int32)[None, None, :]
    data = (1000 + t * 100 + lat * 10 + lon).astype(np.float32)
    for ti, la, lo in MISSING_CELLS:
        data[ti, la, lo] = FILL_MISSING_F32
    return data


def _make_packed_temperature() -> np.ndarray:
    """Create int16 packed array with declared missing value matching MISSING_CELLS."""
    t = np.arange(SHAPE[0], dtype=np.int32)[:, None, None]
    lat = np.arange(SHAPE[1], dtype=np.int32)[None, :, None]
    lon = np.arange(SHAPE[2], dtype=np.int32)[None, None, :]
    data = (t * 100 + lat * 10 + lon).astype(np.int16)
    for ti, la, lo in MISSING_CELLS:
        data[ti, la, lo] = FILL_MISSING_I16
    return data


def _v2_compressor() -> numcodecs.Blosc:
    return numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)


def _v3_shard_codec(inner_chunks: tuple[int, ...]) -> ShardingCodec:
    return ShardingCodec(
        chunk_shape=inner_chunks,
        codecs=[BytesCodec(endian="little"), ZstdCodec(level=3)],
        index_codecs=[BytesCodec(endian="little"), Crc32cCodec()],
    )


def _create_array(
    group: zarr.Group,
    name: str,
    *,
    fmt: int,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
    dtype: np.dtype[Any] | type[np.floating[Any]] | type[np.signedinteger[Any]],
    fill_value: Any,
    dimension_names: tuple[str, ...] | None,
    attributes: dict[str, Any],
) -> zarr.Array:
    attrs = dict(attributes)
    if fmt == 2:
        if dimension_names is not None:
            attrs["_ARRAY_DIMENSIONS"] = list(dimension_names)
        return group.create_array(
            name=name,
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            compressors=_v2_compressor(),
            fill_value=fill_value,
            attributes=attrs,
        )
    if fmt == 3:
        assert shards is not None
        return group.create_array(
            name=name,
            shape=shape,
            chunks=shards,
            dtype=dtype,
            serializer=_v3_shard_codec(chunks),
            compressors=None,
            fill_value=fill_value,
            dimension_names=dimension_names,
            attributes=attrs,
        )
    raise ValueError(f"Unsupported Zarr format: {fmt}")


def _remove_v2_array_dimensions_if_none(store_path: pathlib.Path, array_name: str) -> None:
    zattrs = store_path / array_name / ".zattrs"
    if zattrs.exists():
        meta = json.loads(zattrs.read_text(encoding="utf-8"))
        if "_ARRAY_DIMENSIONS" in meta:
            del meta["_ARRAY_DIMENSIONS"]
            zattrs.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _write_store(store_path: pathlib.Path, fmt: int) -> None:
    if store_path.exists():
        shutil.rmtree(store_path)

    root = zarr.open_group(store=store_path, mode="w", zarr_format=fmt)
    temp = _make_base_temperature()
    packed = _make_packed_temperature()

    # 1. Primary 24 x 5 x 7 temperature array with declared missing cells
    arr_temp = _create_array(
        root,
        "temperature",
        fmt=fmt,
        shape=SHAPE,
        chunks=CHUNKS,
        shards=SHARDS,
        dtype=np.float32,
        fill_value=FILL_MISSING_F32,
        dimension_names=DIMS,
        attributes={
            "units": UNITS_TEMP,
            "missing_value": float(FILL_MISSING_F32),
            "long_name": "synthetic temperature",
        },
    )
    arr_temp[:] = temp

    # 2. Permuted axes (lon, time, lat) with identical logical cell values
    arr_perm = _create_array(
        root,
        "permuted",
        fmt=fmt,
        shape=PERMUTED_SHAPE,
        chunks=PERMUTED_CHUNKS,
        shards=PERMUTED_SHARDS,
        dtype=np.float32,
        fill_value=FILL_MISSING_F32,
        dimension_names=PERMUTED_DIMS,
        attributes={
            "units": UNITS_TEMP,
            "missing_value": float(FILL_MISSING_F32),
            "long_name": "permuted synthetic temperature",
        },
    )
    arr_perm[:] = np.transpose(temp, PERMUTED_ORDER)

    # 3. Unnamed dimensions (no _ARRAY_DIMENSIONS / dimension_names -> dim_0, dim_1, dim_2)
    arr_unnamed = _create_array(
        root,
        "unnamed",
        fmt=fmt,
        shape=SHAPE,
        chunks=CHUNKS,
        shards=SHARDS,
        dtype=np.float32,
        fill_value=FILL_MISSING_F32,
        dimension_names=None,
        attributes={
            "units": UNITS_TEMP,
            "missing_value": float(FILL_MISSING_F32),
        },
    )
    arr_unnamed[:] = temp
    if fmt == 2:
        _remove_v2_array_dimensions_if_none(store_path, "unnamed")

    # 4. Valid numeric fill with absent chunks/shards for t in [12, 24)
    arr_valid_fill = _create_array(
        root,
        "valid_fill",
        fmt=fmt,
        shape=SHAPE,
        chunks=CHUNKS,
        shards=SHARDS,
        dtype=np.float32,
        fill_value=FILL_VALID_F32,
        dimension_names=DIMS,
        attributes={
            "units": UNITS_TEMP,
            "long_name": "valid numeric fill on absent blocks",
        },
    )
    arr_valid_fill[:ABSENT_TIME_START, :, :] = temp[:ABSENT_TIME_START, :, :]

    # 5. Declared missing fill with absent chunks/shards for t in [12, 24)
    arr_absent_missing = _create_array(
        root,
        "absent_missing",
        fmt=fmt,
        shape=SHAPE,
        chunks=CHUNKS,
        shards=SHARDS,
        dtype=np.float32,
        fill_value=FILL_MISSING_F32,
        dimension_names=DIMS,
        attributes={
            "units": UNITS_TEMP,
            "missing_value": float(FILL_MISSING_F32),
            "long_name": "declared missing fill on absent blocks",
        },
    )
    arr_absent_missing[:ABSENT_TIME_START, :, :] = temp[:ABSENT_TIME_START, :, :]

    # 6. Packed int16 data with scale_factor + add_offset; missing must mask BEFORE scaling
    arr_packed = _create_array(
        root,
        "packed_temp",
        fmt=fmt,
        shape=SHAPE,
        chunks=CHUNKS,
        shards=SHARDS,
        dtype=np.int16,
        fill_value=FILL_MISSING_I16,
        dimension_names=DIMS,
        attributes={
            "units": UNITS_TEMP,
            "missing_value": int(FILL_MISSING_I16),
            "scale_factor": SCALE_FACTOR,
            "add_offset": ADD_OFFSET,
            "long_name": "packed int16 synthetic temperature",
        },
    )
    arr_packed[:] = packed


def _write_malformed_fixtures(output_dir: pathlib.Path) -> None:
    mal_v2 = output_dir / "malformed_v2.zarr"
    mal_v3 = output_dir / "malformed_v3.zarr"
    for p in (mal_v2, mal_v3):
        if p.exists():
            shutil.rmtree(p)

    # Malformed Zarr v2: unparseable .zarray JSON and invalid zero chunk length
    (mal_v2 / "temperature").mkdir(parents=True)
    (mal_v2 / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    (mal_v2 / "temperature" / ".zarray").write_text("{not valid json\n", encoding="utf-8")

    (mal_v2 / "bad_chunks").mkdir(parents=True)
    (mal_v2 / "bad_chunks" / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [24, 5, 7],
                "chunks": [0, 3, 4],
                "dtype": "<f4",
                "compressor": None,
                "fill_value": None,
                "order": "C",
                "filters": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Malformed Zarr v3: unparseable zarr.json and unsupported dtype
    (mal_v3 / "temperature").mkdir(parents=True)
    (mal_v3 / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}\n', encoding="utf-8")
    (mal_v3 / "temperature" / "zarr.json").write_text("{not valid json\n", encoding="utf-8")

    (mal_v3 / "bad_dtype").mkdir(parents=True)
    (mal_v3 / "bad_dtype" / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [24, 5, 7],
                "data_type": "bogus_dtype_999",
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [6, 3, 4]},
                },
                "chunk_key_encoding": {
                    "name": "default",
                    "configuration": {"separator": "/"},
                },
                "fill_value": 0.0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _float_or_none(val: float, missing_val: float | None) -> tuple[float | None, bool]:
    if math.isnan(val):
        return None, True
    if missing_val is not None and val == missing_val:
        return None, True
    return float(val), False


def compute_truth(output_dir: pathlib.Path) -> dict[str, Any]:
    """Read generated stores back via zarr-python + numpy and build independent truth."""
    v2_group = zarr.open_group(output_dir / "grid.zarr", mode="r")
    v3_group = zarr.open_group(output_dir / "grid_v3.zarr", mode="r")

    temp_v2 = np.asarray(v2_group["temperature"][:])
    temp_v3 = np.asarray(v3_group["temperature"][:])
    if not np.array_equal(temp_v2, temp_v3):
        raise AssertionError("v2 and v3 temperature arrays diverge")

    perm_v2 = np.asarray(v2_group["permuted"][:])
    perm_v3 = np.asarray(v3_group["permuted"][:])
    if not np.array_equal(perm_v2, perm_v3):
        raise AssertionError("v2 and v3 permuted arrays diverge")

    unnamed_v2 = np.asarray(v2_group["unnamed"][:])
    unnamed_v3 = np.asarray(v3_group["unnamed"][:])
    if not np.array_equal(unnamed_v2, unnamed_v3):
        raise AssertionError("v2 and v3 unnamed arrays diverge")

    valid_fill_v2 = np.asarray(v2_group["valid_fill"][:])
    valid_fill_v3 = np.asarray(v3_group["valid_fill"][:])
    if not np.array_equal(valid_fill_v2, valid_fill_v3):
        raise AssertionError("v2 and v3 valid_fill arrays diverge")

    absent_missing_v2 = np.asarray(v2_group["absent_missing"][:])
    absent_missing_v3 = np.asarray(v3_group["absent_missing"][:])
    if not np.array_equal(absent_missing_v2, absent_missing_v3):
        raise AssertionError("v2 and v3 absent_missing arrays diverge")

    packed_v2 = np.asarray(v2_group["packed_temp"][:])
    packed_v3 = np.asarray(v3_group["packed_temp"][:])
    if not np.array_equal(packed_v2, packed_v3):
        raise AssertionError("v2 and v3 packed_temp arrays diverge")

    # 72-row paired-point station history
    stations_72: list[dict[str, Any]] = []
    for pid, (lat_i, lon_i) in enumerate(STATIONS):
        for t_i in range(SHAPE[0]):
            val, is_missing = _float_or_none(float(temp_v2[t_i, lat_i, lon_i]), float(FILL_MISSING_F32))
            stations_72.append(
                {
                    "point_id": pid,
                    "time_idx": t_i,
                    "lat_idx": lat_i,
                    "lon_idx": lon_i,
                    "value": val,
                    "is_missing": is_missing,
                }
            )

    # 6-cell clipped edge window [0,1) x [3,5) x [4,7)
    edge_window_6: list[dict[str, Any]] = []
    for t_i in range(*EDGE_WINDOW["time"]):
        for lat_i in range(*EDGE_WINDOW["lat"]):
            for lon_i in range(*EDGE_WINDOW["lon"]):
                val, is_missing = _float_or_none(float(temp_v2[t_i, lat_i, lon_i]), float(FILL_MISSING_F32))
                edge_window_6.append(
                    {
                        "time_idx": t_i,
                        "lat_idx": lat_i,
                        "lon_idx": lon_i,
                        "value": val,
                        "is_missing": is_missing,
                    }
                )

    # Packed int16 station history (mask before scaling)
    packed_stations_72: list[dict[str, Any]] = []
    for pid, (lat_i, lon_i) in enumerate(STATIONS):
        for t_i in range(SHAPE[0]):
            raw = int(packed_v2[t_i, lat_i, lon_i])
            if raw == int(FILL_MISSING_I16):
                val = None
                is_missing = True
            else:
                val = float(np.float64(raw) * np.float64(SCALE_FACTOR) + np.float64(ADD_OFFSET))
                is_missing = False
            packed_stations_72.append(
                {
                    "point_id": pid,
                    "time_idx": t_i,
                    "lat_idx": lat_i,
                    "lon_idx": lon_i,
                    "raw_value": raw,
                    "value": val,
                    "is_missing": is_missing,
                }
            )

    # Valid fill on absent block window [12,14) x [3,5) x [4,7)
    valid_fill_absent_edge: list[dict[str, Any]] = []
    for t_i in range(ABSENT_TIME_START, ABSENT_TIME_START + 2):
        for lat_i in range(3, 5):
            for lon_i in range(4, 7):
                valid_fill_absent_edge.append(
                    {
                        "time_idx": t_i,
                        "lat_idx": lat_i,
                        "lon_idx": lon_i,
                        "value": float(valid_fill_v2[t_i, lat_i, lon_i]),
                        "is_missing": False,
                    }
                )

    # Declared missing fill on absent block window [12,14) x [3,5) x [4,7)
    absent_missing_edge: list[dict[str, Any]] = []
    for t_i in range(ABSENT_TIME_START, ABSENT_TIME_START + 2):
        for lat_i in range(3, 5):
            for lon_i in range(4, 7):
                val, is_missing = _float_or_none(
                    float(absent_missing_v2[t_i, lat_i, lon_i]), float(FILL_MISSING_F32)
                )
                absent_missing_edge.append(
                    {
                        "time_idx": t_i,
                        "lat_idx": lat_i,
                        "lon_idx": lon_i,
                        "value": val,
                        "is_missing": is_missing,
                    }
                )

    dup_val, dup_missing = _float_or_none(
        float(temp_v2[0, DUPLICATE_POINT[0], DUPLICATE_POINT[1]]), float(FILL_MISSING_F32)
    )
    assert not dup_missing and dup_val is not None

    return {
        "schema_version": 1,
        "stores": {
            "v2": "grid.zarr",
            "v3": "grid_v3.zarr",
            "malformed_v2": "malformed_v2.zarr",
            "malformed_v3": "malformed_v3.zarr",
        },
        "geometry": {
            "shape": list(SHAPE),
            "dims": list(DIMS),
            "chunks": list(CHUNKS),
            "shards_v3": list(SHARDS),
            "permuted_dims": list(PERMUTED_DIMS),
            "permuted_shape": list(PERMUTED_SHAPE),
            "permuted_chunks": list(PERMUTED_CHUNKS),
            "permuted_shards_v3": list(PERMUTED_SHARDS),
            "unnamed_dims": ["dim_0", "dim_1", "dim_2"],
            "absent_time_start": ABSENT_TIME_START,
            "missing_cells": [list(c) for c in MISSING_CELLS],
            "fill_missing_f32": float(FILL_MISSING_F32),
            "fill_valid_f32": float(FILL_VALID_F32),
            "fill_missing_i16": int(FILL_MISSING_I16),
            "scale_factor": SCALE_FACTOR,
            "add_offset": ADD_OFFSET,
            "units": UNITS_TEMP,
        },
        "cases": {
            "stations_72": {
                "array": "temperature",
                "slices": {"time": [0, 24]},
                "point_axes": ["lat", "lon"],
                "points": STATIONS,
                "row_count": len(stations_72),
                "rows": stations_72,
            },
            "edge_window_6": {
                "array": "temperature",
                "slices": EDGE_WINDOW,
                "row_count": len(edge_window_6),
                "rows": edge_window_6,
            },
            "duplicate_across_vectors": {
                "array": "temperature",
                "slices": {"time": [0, 1]},
                "point_axes": ["lat", "lon"],
                "point": DUPLICATE_POINT,
                "repeat_count": DUPLICATE_COUNT,
                "expected_unique_decodes": 1,
                "value_per_row": dup_val,
                "sum_value": dup_val * DUPLICATE_COUNT,
                "point_id_min": 0,
                "point_id_max": DUPLICATE_COUNT - 1,
            },
            "packed_stations_72": {
                "array": "packed_temp",
                "slices": {"time": [0, 24]},
                "point_axes": ["lat", "lon"],
                "points": STATIONS,
                "row_count": len(packed_stations_72),
                "wrong_unmasked_missing_value": float(
                    np.float64(FILL_MISSING_I16) * np.float64(SCALE_FACTOR) + np.float64(ADD_OFFSET)
                ),
                "rows": packed_stations_72,
            },
            "valid_fill_absent_edge": {
                "array": "valid_fill",
                "slices": {"time": [ABSENT_TIME_START, ABSENT_TIME_START + 2], "lat": [3, 5], "lon": [4, 7]},
                "row_count": len(valid_fill_absent_edge),
                "rows": valid_fill_absent_edge,
            },
            "absent_missing_edge": {
                "array": "absent_missing",
                "slices": {"time": [ABSENT_TIME_START, ABSENT_TIME_START + 2], "lat": [3, 5], "lon": [4, 7]},
                "row_count": len(absent_missing_edge),
                "rows": absent_missing_edge,
            },
            "permuted_stations_72": {
                "array": "permuted",
                "dims": list(PERMUTED_DIMS),
                "matches": "stations_72",
            },
            "unnamed_edge_6": {
                "array": "unnamed",
                "dims": ["dim_0", "dim_1", "dim_2"],
                "matches": "edge_window_6",
            },
        },
    }


def generate_all(output_dir: pathlib.Path) -> dict[str, Any]:
    """Generate all US1 v2/v3/malformed fixtures and write grid_truth.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_store(output_dir / "grid.zarr", fmt=2)
    _write_store(output_dir / "grid_v3.zarr", fmt=3)
    _write_malformed_fixtures(output_dir)
    truth = compute_truth(output_dir)
    truth_path = output_dir / "grid_truth.json"
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def load_truth(output_dir: pathlib.Path) -> dict[str, Any]:
    return json.loads((output_dir / "grid_truth.json").read_text(encoding="utf-8"))


def verify_fixtures(output_dir: pathlib.Path) -> None:
    """Independently verify generated stores, codecs, absent blocks, and truth JSON."""
    truth = load_truth(output_dir)

    for label, store_name, expected_fmt in (
        ("v2", "grid.zarr", 2),
        ("v3", "grid_v3.zarr", 3),
    ):
        store_path = output_dir / store_name
        grp = zarr.open_group(store_path, mode="r")

        for arr_name in ("temperature", "permuted", "unnamed", "valid_fill", "absent_missing", "packed_temp"):
            arr = grp[arr_name]
            assert arr.metadata.zarr_format == expected_fmt, (label, arr_name, arr.metadata.zarr_format)

        # Verify v2 metadata specifics
        if expected_fmt == 2:
            temp_meta = json.loads((store_path / "temperature" / ".zarray").read_text(encoding="utf-8"))
            assert temp_meta["compressor"]["id"] == "blosc"
            assert temp_meta["compressor"]["cname"] == "lz4"
            assert temp_meta["shape"] == list(SHAPE)
            assert temp_meta["chunks"] == list(CHUNKS)
            unnamed_zattrs = store_path / "unnamed" / ".zattrs"
            if unnamed_zattrs.exists():
                assert "_ARRAY_DIMENSIONS" not in json.loads(unnamed_zattrs.read_text(encoding="utf-8"))
            # Verify absent chunks on disk (default v2 '.' separator) for valid_fill and absent_missing
            for name in ("valid_fill", "absent_missing"):
                arr_dir = store_path / name
                assert (arr_dir / "0.0.0").is_file()
                assert (arr_dir / "1.1.1").is_file()
                assert not any(arr_dir.glob("2.*")), f"Unexpected chunk 2.* in {arr_dir}"
                assert not any(arr_dir.glob("3.*")), f"Unexpected chunk 3.* in {arr_dir}"
        else:
            temp_meta = json.loads((store_path / "temperature" / "zarr.json").read_text(encoding="utf-8"))
            assert temp_meta["shape"] == list(SHAPE)
            assert temp_meta["chunk_grid"]["configuration"]["chunk_shape"] == list(SHARDS)
            assert temp_meta["dimension_names"] == list(DIMS)
            assert [c["name"] for c in temp_meta["codecs"]] == ["sharding_indexed"]
            sc = temp_meta["codecs"][0]["configuration"]
            assert sc["chunk_shape"] == list(CHUNKS)
            assert [c["name"] for c in sc["codecs"]] == ["bytes", "zstd"]
            assert [c["name"] for c in sc["index_codecs"]] == ["bytes", "crc32c"]
            unnamed_meta = json.loads((store_path / "unnamed" / "zarr.json").read_text(encoding="utf-8"))
            assert unnamed_meta.get("dimension_names") is None
            # Verify outer shard 1 is absent on disk for valid_fill and absent_missing
            for name in ("valid_fill", "absent_missing"):
                assert (store_path / name / "c" / "0" / "0" / "0").is_file()
                assert not (store_path / name / "c" / "1" / "0" / "0").exists()

        # Verify permuted array matches temperature after transpose
        temp = np.asarray(grp["temperature"][:])
        perm = np.asarray(grp["permuted"][:])
        assert np.array_equal(perm, np.transpose(temp, PERMUTED_ORDER))

        # Verify valid_fill returns 42.5 on absent region and absent_missing returns -9999.0
        vf = np.asarray(grp["valid_fill"][:])
        assert np.all(vf[ABSENT_TIME_START:, :, :] == FILL_VALID_F32)
        assert "missing_value" not in dict(grp["valid_fill"].attrs)

        am = np.asarray(grp["absent_missing"][:])
        assert np.all(am[ABSENT_TIME_START:, :, :] == FILL_MISSING_F32)
        assert dict(grp["absent_missing"].attrs)["missing_value"] == float(FILL_MISSING_F32)

        # Verify packed_temp metadata and raw missing cells
        pk = np.asarray(grp["packed_temp"][:])
        pk_attrs = dict(grp["packed_temp"].attrs)
        assert pk.dtype == np.int16
        assert pk_attrs["scale_factor"] == SCALE_FACTOR
        assert pk_attrs["add_offset"] == ADD_OFFSET
        assert pk_attrs["missing_value"] == int(FILL_MISSING_I16)
        for ti, la, lo in MISSING_CELLS:
            assert pk[ti, la, lo] == FILL_MISSING_I16

    # Recompute truth and assert byte-for-byte equality with truth JSON
    recomputed = compute_truth(output_dir)
    assert recomputed == truth, "grid_truth.json does not match recomputed truth"

    # Sanity-check exact case counts and duplicate invariants
    st_rows = truth["cases"]["stations_72"]["rows"]
    assert len(st_rows) == 72
    p0 = [(r["time_idx"], r["value"], r["is_missing"]) for r in st_rows if r["point_id"] == 0]
    p2 = [(r["time_idx"], r["value"], r["is_missing"]) for r in st_rows if r["point_id"] == 2]
    assert p0 == p2
    assert sum(1 for r in st_rows if r["is_missing"]) == 3  # (2,1,2) x2 + (0,3,4) x1

    edge_rows = truth["cases"]["edge_window_6"]["rows"]
    assert len(edge_rows) == 6
    assert sum(1 for r in edge_rows if r["is_missing"]) == 1  # (0,3,4)

    dup = truth["cases"]["duplicate_across_vectors"]
    assert dup["repeat_count"] == DUPLICATE_COUNT and dup["repeat_count"] > 2048
    assert dup["sum_value"] == 2500 * 1012.0

    # Verify packed missing is masked to None (not -54.53)
    pk_rows = truth["cases"]["packed_stations_72"]["rows"]
    assert len(pk_rows) == 72
    assert all(r["value"] is None for r in pk_rows if r["is_missing"])
    assert sum(1 for r in pk_rows if r["is_missing"]) == 3  # (2,1,2) x2 + (0,3,4) x1

    # Verify malformed fixtures actually fail zarr-python open
    for mal_path in (
        output_dir / "malformed_v2.zarr" / "temperature",
        output_dir / "malformed_v3.zarr" / "temperature",
    ):
        failed = False
        try:
            zarr.open_array(mal_path, mode="r")
        except Exception:
            failed = True
        assert failed, f"Expected malformed fixture to fail open: {mal_path}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate US1 Zarr v2/v3 grid fixtures and truth JSON.")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("build/fixtures"),
        help="Destination directory for generated fixtures (default: build/fixtures)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify generated fixtures and recomputed truth after generation.",
    )
    args = parser.parse_args(argv)

    truth = generate_all(args.output_dir)
    if args.verify:
        verify_fixtures(args.output_dir)

    print(
        f"Generated fixtures in {args.output_dir}: "
        f"grid.zarr (v2, Blosc LZ4), grid_v3.zarr (v3, sharding_indexed+Zstd+CRC32C), "
        f"malformed_v2.zarr, malformed_v3.zarr, grid_truth.json "
        f"(stations={truth['cases']['stations_72']['row_count']}, "
        f"edge={truth['cases']['edge_window_6']['row_count']}, "
        f"dup={truth['cases']['duplicate_across_vectors']['repeat_count']})"
    )
    if args.verify:
        print("Verification PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
