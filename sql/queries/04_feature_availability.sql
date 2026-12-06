-- For each feature and dataset: how many origins have a value, and where the gaps are.
SELECT dataset, feature,
       COUNT(*)                                          AS origins,
       COUNT(*) FILTER (WHERE value IS NOT NULL)         AS available,
       COUNT(*) FILTER (WHERE value IS NULL)             AS missing,
       MIN(origin_quarter) FILTER (WHERE value IS NOT NULL) AS first_available_origin,
       MAX(origin_quarter) FILTER (WHERE value IS NOT NULL) AS last_available_origin
FROM v_feature_values
GROUP BY dataset, feature
ORDER BY dataset, feature;
