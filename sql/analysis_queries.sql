-- Handy analysis queries once `python -m churn.db` has loaded the data.

-- 1. Overall churn rate
SELECT COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_rate_pct
FROM customers_clean;

-- 2. Churn rate by app plan and region
SELECT app_plan, region, COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_rate_pct
FROM customers_clean
GROUP BY app_plan, region
ORDER BY churn_rate_pct DESC;

-- 3. Inactivity buckets
SELECT CASE WHEN days_since_last_login <= 7  THEN '0-7 days'
            WHEN days_since_last_login <= 30 THEN '8-30 days'
            WHEN days_since_last_login <= 60 THEN '31-60 days'
            ELSE '60+ days' END AS login_gap,
       COUNT(*) AS customers, ROUND(100 * AVG(churn_90d), 2) AS churn_rate_pct
FROM customers_clean
GROUP BY login_gap
ORDER BY MIN(days_since_last_login);

-- 4. Highest-risk customers to contact first
SELECT customer_id, churn_probability, risk_category, app_plan, days_since_last_login
FROM churn_risk_report
WHERE risk_category = 'High'
ORDER BY churn_probability DESC
LIMIT 100;

-- 5. Risk mix
SELECT risk_category, COUNT(*) AS customers, ROUND(AVG(churn_probability), 3) AS avg_probability
FROM churn_risk_report
GROUP BY risk_category;
