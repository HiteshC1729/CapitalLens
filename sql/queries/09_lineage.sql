-- Where every raw file came from.
SELECT provider, source_id, SUBSTR(sha256, 1, 12) AS sha256_prefix, size_bytes,
       retrieved_at_utc, validation_passed
FROM raw_file_lineage
ORDER BY provider, source_id;
