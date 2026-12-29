-- Optional non-destructive macro installer for Zarrzuela.
-- Installs `zarrzuela.read_zarr` forwarding to the native `zarrzuela_scan`
-- table function without replacing any existing object and without registering
-- bare `read_zarr` or intercepting `.zarr` paths.

CREATE SCHEMA IF NOT EXISTS zarrzuela;

CREATE MACRO zarrzuela.read_zarr(
    source,
    array_path,
    catalog := NULL,
    asset := NULL,
    slices := NULL,
    point_axes := NULL,
    points := NULL,
    locations := NULL,
    bbox := NULL,
    time_range := NULL,
    level := NULL,
    allow_preliminary := false,
    init_time := NULL,
    lead_range := NULL,
    memory_bytes := NULL,
    objective := 'auto',
    version_manifest := NULL
) AS TABLE
SELECT *
FROM zarrzuela_scan(
    source,
    array_path,
    catalog := catalog,
    asset := asset,
    slices := slices,
    point_axes := point_axes,
    points := points,
    locations := locations,
    bbox := bbox,
    time_range := time_range,
    level := level,
    allow_preliminary := allow_preliminary,
    init_time := init_time,
    lead_range := lead_range,
    memory_bytes := memory_bytes,
    objective := objective,
    version_manifest := version_manifest
);
