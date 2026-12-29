#!/usr/bin/env python3
"""Deterministic equivalent-layout & cost-input fixtures for US4 planning tests (T043).

Generates under `build/fixtures/layouts/` (default):
  - `stores/temporal.zarr`: Zarr v3 `(8736, 18, 36)` float32, chunks `(8736, 3, 6)`,
    uncompressed (`BytesCodec(endian="little")`), `zarrzuela:equivalence` revision `rev-1`.
  - `stores/spatial.zarr`: Zarr v3 `(8736, 18, 36)` float32, chunks `(1, 18, 36)`,
    uncompressed, IDENTICAL values/units/fill/revision `rev-1` across all 5,660,928 cells.
  - `stores/conflicting_rev.zarr`: Zarr v3 `(8736, 18, 36)` float32, single compressed
    chunk `(8736, 18, 36)` (cheaper!), incompatible revision `rev-2-incompatible` & units `C`.
  - STAC 1.1 test catalogs matching `crates/zarrzuela-core/src/catalog.rs` verbatim:
    - `catalog_with_primary.json` (`zarrzuela:primary_asset: "temporal"`)
    - `catalog_no_primary.json` (no primary declared)
    - `catalog_reversed.json` (reversed asset declaration order)
    - `catalog_missing_primary.json` (nonexistent primary -> rejected by catalog loader)
    - `catalog_ineligible_primary.json` (primary points to `conflicting_rev`)
    - `catalog_sole_asset.json` (single eligible asset, no primary needed)
  - `layouts_truth.json`: exact chunk/byte counts for both contrasting workloads plus
    the quickstart fixed-latency example (`50 ms` vs `1 ms` at `100 MiB/s`).

Usage:
    .venv/bin/python test/fixtures/layouts.py --output-dir build/fixtures/layouts --verify
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Any

import numpy as np
import zarr
from zarr.codecs import BytesCodec, ZstdCodec

SHAPE = (8736, 18, 36)
DIMS = ("time", "lat", "lon")
TEMPORAL_CHUNKS = (8736, 3, 6)
SPATIAL_CHUNKS = (1, 18, 36)
CONFLICT_CHUNKS = (8736, 18, 36)

FILL_VALUE = np.float32(273.15)
SAMPLED_HOURS = (0, 1, 24, 168, 4368, 8735)
EQ_GROUP = "era5-layout-pair-v1"
EQ_REV_MATCH = "rev-1"
EQ_REV_CONFLICT = "rev-2-incompatible"


def _make_hour_field(t_idx: int) -> np.ndarray:
    """Exact dyadic float32 field for a populated hour."""
    lat_i = np.arange(SHAPE[1], dtype=np.float32)[:, None]
    lon_i = np.arange(SHAPE[2], dtype=np.float32)[None, :]
    return (
        np.float32(273.15)
        + np.float32(t_idx * 0.015625)
        + lat_i * np.float32(0.5)
        + lon_i * np.float32(0.125)
    ).astype(np.float32)


def _write_array(
    store_path: pathlib.Path,
    *,
    chunks: tuple[int, int, int],
    compressors: Any,
    units: str,
    revision: str,
    populate_all_temporal: bool,
    celsius_offset: bool = False,
) -> None:
    if store_path.exists():
        shutil.rmtree(store_path)

    root = zarr.open_group(store=store_path, mode="w", zarr_format=3)
    arr = root.create_array(
        "temperature",
        shape=SHAPE,
        chunks=chunks,
        dtype=np.float32,
        serializer=BytesCodec(endian="little"),
        compressors=compressors,
        fill_value=np.float32(0.0) if celsius_offset else FILL_VALUE,
        dimension_names=DIMS,
        attributes={
            "units": units,
            "revision": revision,
            "long_name": "synthetic 2m temperature layout control",
        },
    )

    offset = np.float32(-273.15) if celsius_offset else np.float32(0.0)
    if populate_all_temporal:
        full = np.full(SHAPE, np.float32(0.0) if celsius_offset else FILL_VALUE, dtype=np.float32)
        for t in SAMPLED_HOURS:
            full[t, :, :] = _make_hour_field(t) + offset
        arr[:] = full
    else:
        for t in SAMPLED_HOURS:
            arr[t, :, :] = _make_hour_field(t) + offset


def _make_collection(
    collection_id: str,
    assets: dict[str, dict[str, Any]],
    *,
    primary_asset: str | None = None,
) -> dict[str, Any]:
    col: dict[str, Any] = {
        "stac_version": "1.1.0",
        "type": "Collection",
        "id": collection_id,
        "title": f"Layout test collection ({collection_id})",
        "description": "Controlled equivalent-layout test collection for US4 planning.",
        "license": "Apache-2.0",
        "extent": {
            "spatial": {"bbox": [[-180, -90, 180, 90]]},
            "temporal": {"interval": [["2025-01-01T00:00:00Z", "2025-12-31T00:00:00Z"]]},
        },
        "links": [
            {"rel": "root", "href": "./catalog.json", "type": "application/json"},
            {"rel": "parent", "href": "./catalog.json", "type": "application/json"},
        ],
        "assets": assets,
    }
    if primary_asset is not None:
        col["zarrzuela:primary_asset"] = primary_asset
    return col


def _write_catalog_variant(
    output_dir: pathlib.Path,
    variant_name: str,
    collection_doc: dict[str, Any],
) -> tuple[str, str]:
    cat_file = f"catalog_{variant_name}.json"
    col_file = f"collection_{variant_name}.json"
    collection_doc["links"] = [
        {"rel": "root", "href": f"./{cat_file}", "type": "application/json"},
        {"rel": "parent", "href": f"./{cat_file}", "type": "application/json"},
    ]
    cat_doc = {
        "stac_version": "1.1.0",
        "type": "Catalog",
        "id": f"layouts-{variant_name}",
        "description": f"US4 equivalent layout test catalog ({variant_name}).",
        "links": [
            {"rel": "root", "href": f"./{cat_file}", "type": "application/json"},
            {"rel": "child", "href": f"./{col_file}", "type": "application/json"},
        ],
    }
    (output_dir / col_file).write_text(json.dumps(collection_doc, indent=2) + "\n", encoding="utf-8")
    (output_dir / cat_file).write_text(json.dumps(cat_doc, indent=2) + "\n", encoding="utf-8")
    return cat_file, col_file


def _base_assets(*, reversed_order: bool = False) -> dict[str, dict[str, Any]]:
    temporal = {
        "href": "./stores/temporal.zarr",
        "title": "Time-oriented layout [8736,3,6]",
        "type": "application/vnd+zarr",
        "roles": ["data"],
        "zarrzuela:equivalence": {"revision": EQ_REV_MATCH, "group": EQ_GROUP},
    }
    spatial = {
        "href": "./stores/spatial.zarr",
        "title": "Spatial layout [1,18,36]",
        "type": "application/vnd+zarr",
        "roles": ["data"],
        "zarrzuela:equivalence": {"revision": EQ_REV_MATCH, "group": EQ_GROUP},
    }
    conflict = {
        "href": "./stores/conflicting_rev.zarr",
        "title": "Cheaper incompatible revision",
        "type": "application/vnd+zarr",
        "roles": ["data"],
        "zarrzuela:equivalence": {"revision": EQ_REV_CONFLICT, "group": EQ_GROUP},
    }
    if reversed_order:
        return {"spatial": spatial, "temporal": temporal, "conflicting_rev": conflict}
    return {"temporal": temporal, "spatial": spatial, "conflicting_rev": conflict}


def compute_truth(output_dir: pathlib.Path) -> dict[str, Any]:
    elem_bytes = 4  # float32
    t_chunk_bytes = TEMPORAL_CHUNKS[0] * TEMPORAL_CHUNKS[1] * TEMPORAL_CHUNKS[2] * elem_bytes
    s_chunk_bytes = SPATIAL_CHUNKS[0] * SPATIAL_CHUNKS[1] * SPATIAL_CHUNKS[2] * elem_bytes
    map_chunks_temporal = (SHAPE[1] // TEMPORAL_CHUNKS[1]) * (SHAPE[2] // TEMPORAL_CHUNKS[2])

    # Read actual values back from both equivalent stores on sampled checks
    temp_arr = zarr.open_group(output_dir / "stores" / "temporal.zarr", mode="r")["temperature"]
    spat_arr = zarr.open_group(output_dir / "stores" / "spatial.zarr", mode="r")["temperature"]
    conf_arr = zarr.open_group(output_dir / "stores" / "conflicting_rev.zarr", mode="r")["temperature"]

    point_t = np.asarray(temp_arr[:, 0, 0])
    point_s = np.asarray(spat_arr[:, 0, 0])
    assert np.array_equal(point_t, point_s)

    map_t = np.asarray(temp_arr[0, :, :])
    map_s = np.asarray(spat_arr[0, :, :])
    assert np.array_equal(map_t, map_s)

    # Confirm conflicting revision genuinely disagrees
    map_c = np.asarray(conf_arr[0, :, :])
    assert not np.array_equal(map_t, map_c)

    # Quickstart fixed-latency example: 1 x 2 MiB vs 2 x 128 KiB (256 KiB total) at 100 MiB/s
    mib = 1024 * 1024
    whole_bytes = 2 * mib
    partial_bytes = 256 * 1024
    bw_bps = 100.0 * mib

    def est_ms(requests: int, wire_bytes: int, latency_ms: float) -> float:
        return requests * latency_ms + (wire_bytes / bw_bps) * 1000.0

    return {
        "schema_version": 1,
        "stores": {
            "temporal": "stores/temporal.zarr",
            "spatial": "stores/spatial.zarr",
            "conflicting_rev": "stores/conflicting_rev.zarr",
        },
        "equivalence": {
            "group": EQ_GROUP,
            "matching_revision": EQ_REV_MATCH,
            "conflicting_revision": EQ_REV_CONFLICT,
        },
        "geometry": {
            "shape": list(SHAPE),
            "dims": list(DIMS),
            "temporal_chunks": list(TEMPORAL_CHUNKS),
            "spatial_chunks": list(SPATIAL_CHUNKS),
            "conflict_chunks": list(CONFLICT_CHUNKS),
            "temporal_chunk_bytes": t_chunk_bytes,
            "spatial_chunk_bytes": s_chunk_bytes,
            "sampled_hours": list(SAMPLED_HOURS),
        },
        "workloads": {
            "point_8736h": {
                "slices": {"time": [0, 8736]},
                "point_axes": ["lat", "lon"],
                "points": [[0, 0]],
                "row_count": SHAPE[0],
                "sum_value": float(np.sum(point_t, dtype=np.float64)),
                "temporal_chunks_touched": 1,
                "temporal_wire_bytes": t_chunk_bytes,
                "spatial_chunks_touched": SHAPE[0],
                "spatial_wire_bytes": SHAPE[0] * s_chunk_bytes,
                "expected_winner": "temporal",
                "expected_excluded": ["conflicting_rev"],
            },
            "global_map_1h": {
                "slices": {"time": [0, 1], "lat": [0, 18], "lon": [0, 36]},
                "row_count": SHAPE[1] * SHAPE[2],
                "sum_value": float(np.sum(map_t, dtype=np.float64)),
                "temporal_chunks_touched": map_chunks_temporal,
                "temporal_wire_bytes": map_chunks_temporal * t_chunk_bytes,
                "spatial_chunks_touched": 1,
                "spatial_wire_bytes": s_chunk_bytes,
                "expected_winner": "spatial",
                "expected_excluded": ["conflicting_rev"],
            },
        },
        "latency_examples": {
            "bandwidth_bytes_per_sec": bw_bps,
            "whole_requests": 1,
            "whole_bytes": whole_bytes,
            "partial_requests": 2,
            "partial_bytes": partial_bytes,
            "at_50ms_latency": {
                "whole_ms": est_ms(1, whole_bytes, 50.0),
                "partial_ms": est_ms(2, partial_bytes, 50.0),
                "auto_winner": "whole",
                "bandwidth_winner": "partial",
            },
            "at_1ms_latency": {
                "whole_ms": est_ms(1, whole_bytes, 1.0),
                "partial_ms": est_ms(2, partial_bytes, 1.0),
                "auto_winner": "partial",
                "bandwidth_winner": "partial",
            },
        },
        "catalogs": {
            "with_primary": "catalog_with_primary.json",
            "no_primary": "catalog_no_primary.json",
            "reversed": "catalog_reversed.json",
            "missing_primary": "catalog_missing_primary.json",
            "ineligible_primary": "catalog_ineligible_primary.json",
            "sole_asset": "catalog_sole_asset.json",
        },
    }


def generate_all(output_dir: pathlib.Path) -> dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "stores").mkdir(parents=True, exist_ok=True)

    _write_array(
        output_dir / "stores" / "temporal.zarr",
        chunks=TEMPORAL_CHUNKS,
        compressors=None,
        units="K",
        revision=EQ_REV_MATCH,
        populate_all_temporal=True,
    )
    _write_array(
        output_dir / "stores" / "spatial.zarr",
        chunks=SPATIAL_CHUNKS,
        compressors=None,
        units="K",
        revision=EQ_REV_MATCH,
        populate_all_temporal=False,
    )
    _write_array(
        output_dir / "stores" / "conflicting_rev.zarr",
        chunks=CONFLICT_CHUNKS,
        compressors=ZstdCodec(level=3),
        units="C",
        revision=EQ_REV_CONFLICT,
        populate_all_temporal=False,
        celsius_offset=True,
    )

    _write_catalog_variant(
        output_dir,
        "with_primary",
        _make_collection("layouts", _base_assets(), primary_asset="temporal"),
    )
    _write_catalog_variant(
        output_dir,
        "no_primary",
        _make_collection("layouts", _base_assets(), primary_asset=None),
    )
    _write_catalog_variant(
        output_dir,
        "reversed",
        _make_collection("layouts", _base_assets(reversed_order=True), primary_asset=None),
    )
    _write_catalog_variant(
        output_dir,
        "missing_primary",
        _make_collection("layouts", _base_assets(), primary_asset="nonexistent"),
    )
    _write_catalog_variant(
        output_dir,
        "ineligible_primary",
        _make_collection("layouts", _base_assets(), primary_asset="conflicting_rev"),
    )
    _write_catalog_variant(
        output_dir,
        "sole_asset",
        _make_collection("layouts", {"temporal": _base_assets()["temporal"]}, primary_asset=None),
    )

    truth = compute_truth(output_dir)
    (output_dir / "layouts_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def verify_fixtures(output_dir: pathlib.Path) -> None:
    truth = json.loads((output_dir / "layouts_truth.json").read_text(encoding="utf-8"))
    recomputed = compute_truth(output_dir)
    assert recomputed == truth, "layouts_truth.json does not match recomputed truth"

    # Verify temporal and spatial match identically across every sampled hour and full point history
    t_arr = zarr.open_group(output_dir / "stores" / "temporal.zarr", mode="r")["temperature"]
    s_arr = zarr.open_group(output_dir / "stores" / "spatial.zarr", mode="r")["temperature"]
    for h in SAMPLED_HOURS:
        assert np.array_equal(np.asarray(t_arr[h, :, :]), np.asarray(s_arr[h, :, :])), f"Mismatch at hour {h}"

    # Verify opposite winners by exact chunk & byte counts
    pt = truth["workloads"]["point_8736h"]
    mp = truth["workloads"]["global_map_1h"]
    assert pt["temporal_chunks_touched"] == 1 and pt["spatial_chunks_touched"] == 8736
    assert pt["temporal_wire_bytes"] < pt["spatial_wire_bytes"]
    assert mp["spatial_chunks_touched"] == 1 and mp["temporal_chunks_touched"] == 36
    assert mp["spatial_wire_bytes"] < mp["temporal_wire_bytes"]

    # Verify quickstart latency contrast math
    lat = truth["latency_examples"]
    assert lat["at_50ms_latency"]["whole_ms"] < lat["at_50ms_latency"]["partial_ms"]
    assert lat["at_1ms_latency"]["partial_ms"] < lat["at_1ms_latency"]["whole_ms"]

    # Verify every catalog JSON parses and uses exact zarrzuela:equivalence schema
    for name, cat_rel in truth["catalogs"].items():
        cat = json.loads((output_dir / cat_rel).read_text(encoding="utf-8"))
        assert cat["stac_version"] == "1.1.0" and cat["type"] == "Catalog"
        child_rel = cat["links"][1]["href"]
        assert ".." not in child_rel
        col = json.loads((output_dir / child_rel.lstrip("./")).read_text(encoding="utf-8"))
        assert col["stac_version"] == "1.1.0" and col["type"] == "Collection"
        for aid, asset in col["assets"].items():
            assert ".." not in asset["href"], (name, aid, asset["href"])
            eq = asset["zarrzuela:equivalence"]
            assert isinstance(eq["revision"], str) and eq["revision"]
            assert isinstance(eq["group"], str) and eq["group"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate US4 equivalent layout fixtures.")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("build/fixtures/layouts"),
        help="Destination directory (default: build/fixtures/layouts)",
    )
    parser.add_argument("--verify", action="store_true", help="Verify generated fixtures and truth JSON.")
    args = parser.parse_args(argv)

    truth = generate_all(args.output_dir)
    if args.verify:
        verify_fixtures(args.output_dir)

    pt = truth["workloads"]["point_8736h"]
    mp = truth["workloads"]["global_map_1h"]
    print(
        f"Generated layout fixtures in {args.output_dir}: "
        f"point_8736h(temporal={pt['temporal_chunks_touched']}ch/{pt['temporal_wire_bytes']}B "
        f"vs spatial={pt['spatial_chunks_touched']}ch/{pt['spatial_wire_bytes']}B), "
        f"global_map_1h(spatial={mp['spatial_chunks_touched']}ch/{mp['spatial_wire_bytes']}B "
        f"vs temporal={mp['temporal_chunks_touched']}ch/{mp['temporal_wire_bytes']}B), "
        f"catalogs={list(truth['catalogs'].keys())}"
    )
    if args.verify:
        print("Verification PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
