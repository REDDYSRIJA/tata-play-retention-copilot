
-- =====================================================
-- QUERY 1: CHURN RATE BY CITY
-- =====================================================

SELECT
    city,
    COUNT(*) AS total_subscribers,
    SUM(churned) AS churned_subscribers,
    ROUND(
        100.0 * SUM(churned) / COUNT(*), 2
    ) AS churn_rate_percentage
FROM subscribers
GROUP BY city
ORDER BY churn_rate_percentage DESC;


-- =====================================================
-- QUERY 2: CHURN RATE BY SUBSCRIPTION PLAN
-- =====================================================

SELECT
    p.plan_id,
    p.plan_name,
    p.monthly_price_inr,
    COUNT(s.subscriber_id) AS total_subscribers,
    SUM(s.churned) AS churned_subscribers,
    ROUND(
        100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2
    ) AS churn_rate_percentage
FROM plans p
JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name,
    p.monthly_price_inr
ORDER BY churn_rate_percentage DESC;


-- =====================================================
-- QUERY 3: RECHARGE SUCCESS RATE BY CHANNEL
-- =====================================================

SELECT
    channel,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
        AS successful_transactions,
    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
        AS failed_transactions,
    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END)
        AS pending_transactions,
    ROUND(
        100.0 * SUM(
            CASE WHEN status = 'success' THEN 1 ELSE 0 END
        ) / COUNT(*), 2
    ) AS success_rate_percentage
FROM recharges
GROUP BY channel
ORDER BY success_rate_percentage DESC;


-- =====================================================
-- QUERY 4: MONTHLY SUCCESSFUL RECHARGE REVENUE
-- =====================================================

SELECT
    strftime('%Y-%m', recharge_date) AS recharge_month,
    COUNT(*) AS successful_recharge_count,
    SUM(amount_inr) AS total_revenue_inr,
    ROUND(AVG(amount_inr), 2) AS average_recharge_amount_inr
FROM recharges
WHERE status = 'success'
GROUP BY strftime('%Y-%m', recharge_date)
ORDER BY recharge_month;
