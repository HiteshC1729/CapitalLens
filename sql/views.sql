-- Views created at build time on top of the tables loaded from Parquet.
-- See docs/DATABASE_SCHEMA.md for table definitions and relationships.

-- Source rows that are blank, with the calendar explanation recorded during processing.
CREATE VIEW v_missing_observations AS
SELECT series_id, observation_date, frequency, blank_class
FROM fed_observations
WHERE is_blank;

-- Quarters that are not complete, with how many observations were expected and found.
CREATE VIEW v_incomplete_quarters AS
SELECT series_id, quarter, status, aggregation, n_observed, n_expected,
       n_blank_in_source, value_if_partial
FROM fed_quarterly
WHERE status <> 'complete';

-- Which Fed scenario variables we keep and which we exclude, with the Fed's stated source.
CREATE VIEW v_variable_permissions AS
SELECT standard_name, permitted, fed_stated_source
FROM dfast_variables
ORDER BY permitted DESC, standard_name;
