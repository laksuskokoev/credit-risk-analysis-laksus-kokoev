-- Import data/applications_synthetic.csv into a table named applications.
-- SQLite-compatible exploratory queries.
SELECT COUNT(*) AS applications,
       SUM(default_12m) AS defaults,
       ROUND(100.0 * AVG(default_12m), 2) AS default_rate_percent
FROM applications;

-- Risk across credit utilization buckets (descriptive, not causal)
SELECT CASE WHEN credit_utilization < 0.3 THEN '<30%'
            WHEN credit_utilization < 0.7 THEN '30-70%'
            ELSE '70%+' END AS utilization_bucket,
       COUNT(*) AS applications,
       ROUND(100.0 * AVG(default_12m), 2) AS default_rate_percent
FROM applications
GROUP BY 1 ORDER BY 1;

-- Duplicate application identifiers
SELECT application_id, COUNT(*) AS n
FROM applications GROUP BY application_id HAVING COUNT(*) > 1;
