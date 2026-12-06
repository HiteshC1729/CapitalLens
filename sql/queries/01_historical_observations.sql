-- Coverage of every standardized Fed package series.
SELECT series_id,
       frequency,
       MIN(observation_date)                       AS first_observation,
       MAX(observation_date)                       AS last_observation,
       COUNT(*)                                    AS rows,
       COUNT(*) FILTER (WHERE is_blank)            AS blank_rows,
       COUNT(*) FILTER (WHERE NOT is_blank)        AS numeric_rows
FROM fed_observations
GROUP BY series_id, frequency
ORDER BY series_id;
