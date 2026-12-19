-- Month-over-month delinquency roll-rate transition matrix.
-- Tracks % of loans moving from prior-month bucket -> current-month bucket.

WITH lagged AS (
    SELECT
        loan_id,
        report_month,
        dpd_bucket AS curr_dpd,
        LAG(dpd_bucket) OVER (PARTITION BY loan_id ORDER BY mob) AS prev_dpd,
        status AS curr_status,
        LAG(status) OVER (PARTITION BY loan_id ORDER BY mob) AS prev_status
    FROM loan_monthly_status
),
transitions AS (
    SELECT
        COALESCE(prev_status, 'START') AS from_status,
        curr_status AS to_status,
        prev_dpd,
        curr_dpd
    FROM lagged
    WHERE prev_status IS NOT NULL
      AND prev_status != 'CLOSED'
      AND curr_status != 'CLOSED'
)
SELECT
    from_status,
    to_status,
    COUNT(*) AS transition_count,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY from_status),
        2
    ) AS roll_rate_pct
FROM transitions
GROUP BY from_status, to_status
ORDER BY
    CASE from_status
        WHEN 'CURRENT' THEN 1
        WHEN '30 DPD' THEN 2
        WHEN '60 DPD' THEN 3
        WHEN '90+ DPD' THEN 4
        ELSE 5
    END,
    CASE to_status
        WHEN 'CURRENT' THEN 1
        WHEN '30 DPD' THEN 2
        WHEN '60 DPD' THEN 3
        WHEN '90+ DPD' THEN 4
        ELSE 5
    END;
