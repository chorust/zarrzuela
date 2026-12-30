-- Public ERA5: daily station summaries and one regional field around the Guanzhong Plain.
SET TimeZone = 'UTC';

WITH sites(point_id, station) AS (VALUES (0, 'Xi''an'), (1, 'Lanzhou'))
SELECT station, CAST(valid_time AS DATE) AS utc_day, count(value) AS observed_hours,
       round(min(value) - 273.15, 2) AS min_c,
       round(avg(value) - 273.15, 2) AS mean_c,
       round(max(value) - 273.15, 2) AS max_c
FROM zarrzuela_scan('collection:era5', '2m_temperature', asset := 'arco-hourly',
    time_range := ['2025-01-01T00:00:00Z', '2025-01-02T00:00:00Z'],
    locations := [[108.94, 34.34], [103.83, 36.06]], objective := 'bandwidth')
JOIN sites USING (point_id)
GROUP BY station, utc_day
ORDER BY station, utc_day;

SELECT valid_time, count(value) AS grid_cells,
       round(min(value) - 273.15, 2) AS min_c,
       round(max(value) - 273.15, 2) AS max_c
FROM zarrzuela_scan('collection:era5', '2m_temperature', asset := 'arco-hourly',
    time_range := ['2025-01-01T12:00:00Z', '2025-01-01T13:00:00Z'],
    bbox := [107.0, 33.5, 110.5, 35.0], objective := 'bandwidth')
GROUP BY valid_time;

SELECT execution_id, status, strategy, requests, measurement_wire_bytes, unique_decodes
FROM zarrzuela_reports() ORDER BY execution_id;
