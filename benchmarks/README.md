# Comparison Benchmarks

`benchmarks/bench.py` runs matched selections across up to four backends in a fresh process per iteration and verifies numeric summary parity (`row_count`, `sum`, `min`, `max`) against independent NumPy ground truth on local workloads:

- **`zarrzuela`**: DuckDB 2.0 + `zarrzuela.duckdb_extension` (exposes per-scan engine latency, requests, wire bytes, unique decodes, and 5-layer cache telemetry via `zarrzuela_reports()`)
- **`community_zarr`**: DuckDB 2.0 + DuckDB Community `zarr` extension (`LOAD zarr`)
- **`xarray_zarr`**: Python `xarray.open_zarr(..., chunks=None)` + `zarr`
- **`xarray_dask`**: Python `xarray.open_zarr(..., chunks={})` + `dask`

Missing Python libraries or unconfigured credentials are reported explicitly as `unavailable`; missing semantic support (for example direct `gs://` ARCO ERA5 Blosc partial-range scans in `community_zarr`, or WN3 publication gating) is reported as `unsupported`. No metrics are invented.

## Workloads

| Workload | What it measures | Focus metrics |
| --- | --- | --- |
| `single_station_timeseries` | 1 station across the time axis (`--era5-hours 8760` for full year online) | Requests, wire bytes, latency |
| `paired_100_stations` | 100 discrete stations (preserving duplicates) across multiple steps | Chunk reuse, unique decodes |
| `regional_box` | Contiguous spatial bounding box across multiple steps | Throughput (cells/s), peak RSS |
| `global_single_field` | 1 full global spatial field | Wall/engine latency, throughput |
| `wn3_forecast` | Sharded Zarr v3 forecast points across `cold` / `metadata_warm` / `data_warm` states | Cold vs warm latency, requests, p50/p95 |

## Setup

Core DuckDB tests stay in `test/requirements.txt`. Benchmark-only Python dependencies (`xarray`, `dask`, `gcsfs`) live separately in [`benchmarks/requirements.txt`](requirements.txt):

```bash
uv venv .venv-bench
uv pip install --python .venv-bench/bin/python -r benchmarks/requirements.txt
```

(If `xarray` or `dask` is not installed, `bench.py` still runs `zarrzuela` and `community_zarr` and marks the missing Python backends `unavailable`.)

## Running

### 1. Controlled local profile (deterministic, offline, seconds)

Generates two deterministic local stores under `build/bench-fixtures/` (`era5_mini.zarr` in Zarr v2 with Blosc LZ4 `(1, 90, 180)` chunks, and `wn3_mini.zarr` in sharded Zarr v3 `(24, 30, 40)` shards / `(12, 15, 20)` inner chunks):

```bash
.venv-bench/bin/python benchmarks/bench.py \
  --profile local \
  --duckdb-version 2.0.1 \
  --iterations 3 \
  --json-report build/reports/bench-local.json \
  --markdown-report build/reports/bench-local.md
```

### 2. Public ARCO ERA5 profile (GCS anonymous, no credentials)

Defaults to a bounded 24-hour window (`--era5-hours 24`) to avoid unexpected egress/runtime cost. Pass `--era5-hours 8760` for a full-year single-station time series:

```bash
# Quick bounded smoke (4 hours)
.venv-bench/bin/python benchmarks/bench.py \
  --profile online-era5 \
  --duckdb-version 2.0.1 \
  --iterations 1 \
  --era5-hours 4 \
  --json-report build/reports/bench-era5-smoke.json \
  --markdown-report build/reports/bench-era5-smoke.md

# Full-year single-station time series + 100 stations + regional box + global field
.venv-bench/bin/python benchmarks/bench.py \
  --profile online-era5 \
  --duckdb-version 2.0.1 \
  --iterations 3 \
  --era5-hours 8760 \
  --json-report build/reports/bench-era5-full.json \
  --markdown-report build/reports/bench-era5-full.md
```

### 3. WeatherNext 3 profile (approved user ADC required)

Defaults to 24 lead hours (`--wn3-leads 24`); pass `--wn3-leads 360` for the full 15-day horizon:

```bash
.venv-bench/bin/python benchmarks/bench.py \
  --profile online-wn3 \
  --duckdb-version 2.0.1 \
  --iterations 3 \
  --wn3-leads 24 \
  --json-report build/reports/bench-wn3.json \
  --markdown-report build/reports/bench-wn3.md
```

## Recorded Measurements (`linux_arm64`, DuckDB `2.0.1`)

Measured on `Linux 6.17.0-1029-nvidia (linux_arm64)`, 20 CPUs, DuckDB `2.0.1`, Community `zarr v0.2.2`, `numpy 2.6.0`, `zarr 3.5.0`, `xarray 2026.12.0`, `dask 2026.11.0`, `gcsfs 2026.12.0`, `fsspec 2026.9.0`, `numcodecs 0.18.0`.

### Local profile (`--profile local --iterations 3`, all 4 backends, all 5 workloads, NumPy parity verified)

| Workload | Cache | Backend | Rows | Wall p50 (ms) | Engine p50 (ms) | Peak RSS (MiB) | Requests | Wire (B) | Unique decodes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_station_timeseries` | `cold` | `zarrzuela` | 180 | 44.0 | 4.6 | 73.4 | 183 | 6,743,019 | 180 |
| `single_station_timeseries` | `cold` | `community_zarr` | 180 | 525.5 | 525.5 | 55.1 | n/a | n/a | n/a |
| `single_station_timeseries` | `cold` | `xarray_zarr` | 180 | 351.1 | 65.8 | 94.5 | n/a | n/a | n/a |
| `single_station_timeseries` | `cold` | `xarray_dask` | 180 | 579.6 | 166.0 | 110.5 | n/a | n/a | n/a |
| `paired_100_stations` | `cold` | `zarrzuela` | 2,400 | 35.2 | 2.1 | 58.7 | 27 | 899,829 | 24 |
| `paired_100_stations` | `cold` | `community_zarr` | 2,400 | 593.0 | 593.0 | 78.9 | n/a | n/a | n/a |
| `paired_100_stations` | `cold` | `xarray_zarr` | 2,400 | 316.2 | 11.2 | 94.3 | n/a | n/a | n/a |
| `paired_100_stations` | `cold` | `xarray_dask` | 2,400 | 391.5 | 33.6 | 102.8 | n/a | n/a | n/a |
| `regional_box` | `cold` | `zarrzuela` | 14,400 | 40.4 | 2.4 | 57.6 | 27 | 899,829 | 24 |
| `regional_box` | `cold` | `community_zarr` | 14,400 | 528.6 | 528.6 | 55.3 | n/a | n/a | n/a |
| `regional_box` | `cold` | `xarray_zarr` | 14,400 | 310.5 | 7.7 | 93.7 | n/a | n/a | n/a |
| `regional_box` | `cold` | `xarray_dask` | 14,400 | 390.4 | 23.8 | 101.2 | n/a | n/a | n/a |
| `global_single_field` | `cold` | `zarrzuela` | 16,200 | 36.7 | 2.3 | 53.8 | 4 | 37,793 | 1 |
| `global_single_field` | `cold` | `community_zarr` | 16,200 | 325.9 | 325.9 | 53.2 | n/a | n/a | n/a |
| `global_single_field` | `cold` | `xarray_zarr` | 16,200 | 281.9 | 0.8 | 91.4 | n/a | n/a | n/a |
| `global_single_field` | `cold` | `xarray_dask` | 16,200 | 338.3 | 3.7 | 97.8 | n/a | n/a | n/a |
| `wn3_forecast` | `cold` | `zarrzuela` | 2,400 | 40.9 | 2.4 | 57.7 | 25 | 727,807 | 64 |
| `wn3_forecast` | `cold` | `community_zarr` | 2,400 | 113.0 | 113.0 | 65.8 | n/a | n/a | n/a |
| `wn3_forecast` | `cold` | `xarray_zarr` | 2,400 | 344.8 | 14.3 | 95.2 | n/a | n/a | n/a |
| `wn3_forecast` | `cold` | `xarray_dask` | 2,400 | 369.2 | 27.2 | 102.9 | n/a | n/a | n/a |
| `wn3_forecast` | `metadata_warm` | `zarrzuela` | 2,400 | 51.8 | 2.7 | 56.9 | 24 | 726,540 | 64 |
| `wn3_forecast` | `metadata_warm` | `community_zarr` | 2,400 | 122.9 | 122.9 | 64.8 | n/a | n/a | n/a |
| `wn3_forecast` | `metadata_warm` | `xarray_zarr` | 2,400 | 317.5 | 15.0 | 94.6 | n/a | n/a | n/a |
| `wn3_forecast` | `metadata_warm` | `xarray_dask` | 2,400 | 393.2 | 23.5 | 102.6 | n/a | n/a | n/a |
| `wn3_forecast` | `data_warm` | `zarrzuela` | 2,400 | 39.8 | 0.8 | 57.1 | 16 | 725,484 | 64 |
| `wn3_forecast` | `data_warm` | `community_zarr` | 2,400 | 180.2 | 180.2 | 74.3 | n/a | n/a | n/a |
| `wn3_forecast` | `data_warm` | `xarray_zarr` | 2,400 | 341.2 | 15.2 | 96.0 | n/a | n/a | n/a |
| `wn3_forecast` | `data_warm` | `xarray_dask` | 2,400 | 404.2 | 26.1 | 103.9 | n/a | n/a | n/a |

Note: `Wall p50` includes fresh process startup and store/extension load (plus warmup when `metadata_warm` / `data_warm`); `Engine p50` is Zarrzuela's in-engine `elapsed_ms` or xarray's post-open selection + compute time.

### Bounded Online Smoke (`--iterations 1`, GCS)

#### `online-era5` (`--era5-hours 4`, `cold`; `community_zarr` is `unsupported`)

| Workload | Backend | Rows | Wall (ms) | Engine (ms) | Peak RSS (MiB) | Requests | Wire (B) | Unique decodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_station_timeseries` | `zarrzuela` | 4 | 2,556.4 | 1,788.4 | 74.1 | 14 | 1,261,872 | 4 |
| `single_station_timeseries` | `xarray_zarr` | 4 | 5,560.0 | 1,384.3 | 196.1 | n/a | n/a | n/a |
| `single_station_timeseries` | `xarray_dask` | 4 | 37,817.3 | 1,568.9 | 17,156.1 | n/a | n/a | n/a |
| `paired_100_stations` | `zarrzuela` | 400 | 2,858.9 | 2,141.1 | 79.2 | 14 | 6,055,595 | 20 |
| `paired_100_stations` | `xarray_zarr` | 400 | 3,712.6 | 702.0 | 208.6 | n/a | n/a | n/a |
| `paired_100_stations` | `xarray_dask` | 400 | 38,271.7 | 1,675.6 | 17,156.5 | n/a | n/a | n/a |
| `regional_box` | `zarrzuela` | 6,400 | 2,572.8 | 1,781.3 | 74.2 | 14 | 1,261,872 | 4 |
| `regional_box` | `xarray_zarr` | 6,400 | 3,505.9 | 450.9 | 197.2 | n/a | n/a | n/a |
| `regional_box` | `xarray_dask` | 6,400 | 39,248.0 | 2,437.0 | 17,156.2 | n/a | n/a | n/a |
| `global_single_field` | `zarrzuela` | 1,038,240 | 2,714.5 | 1,966.6 | 74.4 | 7 | 2,355,759 | 1 |
| `global_single_field` | `xarray_zarr` | 1,038,240 | 3,179.5 | 310.1 | 197.8 | n/a | n/a | n/a |
| `global_single_field` | `xarray_dask` | 1,038,240 | 37,982.0 | 1,373.3 | 17,156.6 | n/a | n/a | n/a |

#### `online-wn3` (`--wn3-leads 24`, `zarrzuela`; other backends `unsupported` due to missing WN3 publication gating)

| Workload | Cache | Rows | Wall (ms) | Engine (ms) | Peak RSS (MiB) | Requests | Wire (B) | Unique decodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wn3_forecast` | `cold` | 1,200 | 14,215.6 | 2,428.0 | 73.5 | 23 | 978,405 | 4 |
| `wn3_forecast` | `metadata_warm` | 1,200 | 15,313.3 | 2,995.6 | 77.4 | 7 | 845,158 | 4 |

Network latency and cold store-open overhead dominate single-trial online GCS wall time (note also `xarray_dask`'s ~17.2 GiB peak RSS when building the Dask graph over the full ARCO ERA5 745k+ time axis with `chunks={}`); these smoke numbers verify end-to-end execution, memory footprint, and request/byte accounting rather than general cloud throughput claims.
