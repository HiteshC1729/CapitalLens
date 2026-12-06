-- Independent check: our quarterly prime rate (H.15, mean of monthly means) against the Fed's
-- own quarterly prime rate in its stress-test historical file.
SELECT variable, n_compared, first_quarter, last_quarter,
       ROUND(mean_abs_diff, 4) AS mean_abs_diff, ROUND(max_abs_diff, 4) AS max_abs_diff,
       worst_quarter, ROUND(share_within_rounding, 4) AS share_within_rounding
FROM source_consistency;
