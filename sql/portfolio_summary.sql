-- Product-level portfolio summary and data-quality control checks.

SELECT
    product,
    COUNT(*) AS loan_count,
    ROUND(SUM(loan_amount_inr) / 1e7, 2) AS total_disbursed_cr,
    ROUND(AVG(bureau_score), 1) AS avg_bureau_score,
    ROUND(AVG(foir), 3) AS avg_foir,
    ROUND(AVG(ltv), 3) AS avg_ltv,
    ROUND(100.0 * AVG(default_12m), 2) AS default_12m_pct,
    ROUND(100.0 * AVG(realized_lgd) FILTER (WHERE default_12m = 1), 2) AS avg_realized_lgd_pct,
    COUNT(*) FILTER (WHERE loan_amount_inr <= 0) AS invalid_amt_rows,
    COUNT(*) FILTER (WHERE bureau_score IS NULL) AS null_bureau_rows
FROM loans
GROUP BY product
ORDER BY total_disbursed_cr DESC;
