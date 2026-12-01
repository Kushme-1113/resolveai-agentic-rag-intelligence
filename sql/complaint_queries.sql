-- 1. Complaint Volume and Timely Response Rate by Product
-- name: product_summary
SELECT
    product_group,
    COUNT(*) AS total_complaints,
    ROUND(AVG(CASE WHEN timely = 'Yes' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS timely_response_pct,
    COUNT(DISTINCT issue) AS distinct_issues
FROM complaints
GROUP BY product_group
ORDER BY total_complaints DESC;

-- 2. Monthly Complaint Trend by Product
-- name: monthly_complaint_trend
SELECT
    STRFTIME(date_received, '%Y-%m') AS year_month,
    product_group,
    COUNT(*) AS complaint_count
FROM complaints
GROUP BY year_month, product_group
ORDER BY year_month, complaint_count DESC;

-- 3. Company Response Outcome Distribution
-- name: company_response_summary
SELECT
    company_response,
    COUNT(*) AS count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM complaints
GROUP BY company_response
ORDER BY count DESC;

-- 4. Top 15 Reported Issues
-- name: top_issues
SELECT
    product_group,
    issue,
    COUNT(*) AS count
FROM complaints
GROUP BY product_group, issue
ORDER BY count DESC
LIMIT 15;

-- 5. Top 10 States by Complaint Volume
-- name: top_states
SELECT
    state,
    COUNT(*) AS total_complaints
FROM complaints
WHERE state IS NOT NULL AND state <> '' AND state <> 'Unknown'
GROUP BY state
ORDER BY total_complaints DESC
LIMIT 10;
