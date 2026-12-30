-- Approved WeatherNext 3 ADC: track ensemble-mean temperatures at two sites.
-- The lead-24 regional summary is forecast output, not an observation.
SET TimeZone = 'UTC';

WITH sites(point_id, station) AS (VALUES (0, 'Xi''an'), (1, 'Chengdu'))
SELECT station, init_time, lead_hours, valid_time, latitude, longitude,
       round(value - 273.15, 2) AS ensemble_mean_c
FROM zarrzuela_scan('collection:weathernext3', 'res_0p1/temperature_2m_mean',
    asset := 'canonical-statistics', init_time := '2026-12-22T00:00:00Z',
    lead_range := [1, 25], locations := [[108.94, 34.34], [104.07, 30.67]])
JOIN sites USING (point_id)
ORDER BY station, lead_hours;

SELECT init_time, valid_time, lead_hours, count(value) AS grid_cells,
       round(min(value) - 273.15, 2) AS min_ensemble_mean_c,
       round(max(value) - 273.15, 2) AS max_ensemble_mean_c
FROM zarrzuela_scan('collection:weathernext3', 'res_0p1/temperature_2m_mean',
    asset := 'canonical-statistics', init_time := '2026-12-22T00:00:00Z',
    lead_range := [24, 25], bbox := [107.0, 33.5, 110.5, 35.0])
GROUP BY init_time, valid_time, lead_hours;

SELECT execution_id, status, strategy, requests, index_bytes, measurement_wire_bytes, unique_decodes
FROM zarrzuela_reports() ORDER BY execution_id;
