-- Estimated timing (assumptions, NOT verified release dates) for the latest origins.
SELECT origin_quarter, origin_date_estimated, target_quarter, label_available_date_estimated,
       ROUND(target_latest, 2) AS target_latest_revised, has_label, features_complete_ordinary
FROM features_estimated_availability
ORDER BY origin_quarter DESC
LIMIT 12;
