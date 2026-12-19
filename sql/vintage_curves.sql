-- Vintage delinquency curves (cumulative ever 30+/60+/90+ DPD by MOB)
-- and month-over-month roll-rate transition matrix in DuckDB SQL.

-- 1. Cumulative Vintage Curves (MOB 1..24)
WITH ever_dpd AS (
    SELECT
        loan_id,
        vintage_month,
        product,
        mob,
        MAX(CASE WHEN dpd_bucket >= 30 THEN 1 ELSE 0 END) OVER (
            PARTITION BY loan_id ORDER BY mob
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS ever_30,
        MAX(CASE WHEN dpd_bucket >= 60 THEN 1 ELSE 0 END) OVER (
            PARTITION BY loan_id ORDER BY mob
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS ever_60,
        MAX(CASE WHEN dpd_bucket >= 90 THEN 1 ELSE 0 END) OVER (
            PARTITION BY loan_id ORDER BY mob
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS ever_90
    FROM loan_monthly_status
)
SELECT
    vintage_month,
    mob,
    COUNT(*) AS active_or_observed_loans,
    ROUND(100.0 * AVG(ever_30), 2) AS cum_ever_30dpd_pct,
    ROUND(100.0 * AVG(ever_60), 2) AS cum_ever_60dpd_pct,
    ROUND(100.0 * AVG(ever_90), 2) AS cum_ever_90dpd_pct
FROM ever_dpd
WHERE mob <= 24
GROUP BY vintage_month, mob
ORDER BY vintage_month, mob;
