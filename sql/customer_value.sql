-- Customer value summary and revenue concentration in plain SQL (SQLite dialect).
--
-- Input table : transactions(user_id INTEGER, txn_date TEXT 'YYYY-MM-DD', revenue REAL)
-- Output      : one row per customer decile (1 = highest spenders) with the customers,
--               revenue and share of total revenue in that decile.
--
-- Useful for the "how concentrated is revenue?" question in the Week 4 insights.

WITH per_customer AS (
    SELECT user_id,
           COUNT(*)      AS transactions,
           SUM(revenue)  AS revenue,
           MIN(txn_date) AS first_purchase,
           MAX(txn_date) AS last_purchase
    FROM transactions
    GROUP BY user_id
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (ORDER BY revenue DESC, user_id) AS rnk,
           COUNT(*)     OVER ()                              AS n_customers
    FROM per_customer
),
deciled AS (
    SELECT *,
           MIN(10, 1 + CAST((rnk - 1) * 10.0 / n_customers AS INTEGER)) AS spend_decile
    FROM ranked
)
SELECT spend_decile,
       COUNT(*)                                                       AS customers,
       ROUND(SUM(revenue), 2)                                         AS revenue,
       ROUND(100.0 * SUM(revenue) / (SELECT SUM(revenue) FROM per_customer), 2) AS pct_of_revenue,
       ROUND(AVG(transactions), 2)                                    AS avg_transactions
FROM deciled
GROUP BY spend_decile
ORDER BY spend_decile;
