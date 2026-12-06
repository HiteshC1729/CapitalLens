-- Blank observations by series and explanation. Federal-holiday and other-non-publication
-- blanks in the prime rate are normal; blank_in_source in a quarterly series is a real gap.
SELECT series_id, blank_class, COUNT(*) AS n,
       MIN(observation_date) AS first_blank, MAX(observation_date) AS last_blank
FROM v_missing_observations
GROUP BY series_id, blank_class
ORDER BY series_id, blank_class;
