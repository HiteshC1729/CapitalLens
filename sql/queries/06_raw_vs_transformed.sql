-- Raw daily prime rate next to its quarterly aggregate (2024 Q2 and Q3 around two holidays).
SELECT o.observation_date, o.value AS daily_value, o.is_blank, o.blank_class,
       q.quarter, q.status AS quarter_status, ROUND(q.value, 4) AS quarterly_value
FROM fed_observations o
JOIN fed_quarterly q
  ON q.series_id = o.series_id
 AND q.quarter = CAST(YEAR(o.observation_date) AS VARCHAR) || 'Q' || CAST(QUARTER(o.observation_date) AS VARCHAR)
WHERE o.series_id = 'FRB_PRIME_RATE'
  AND o.observation_date BETWEEN DATE '2024-05-24' AND DATE '2024-07-08'
ORDER BY o.observation_date;
