-- Quarters that are not complete. 'in_progress' means the quarter is not finished in the data.
SELECT series_id, quarter, status, n_observed, n_expected, n_blank_in_source,
       ROUND(value_if_partial, 3) AS mean_of_available_diagnostic_only
FROM v_incomplete_quarters
WHERE quarter >= '1985Q1'
ORDER BY quarter, series_id;
