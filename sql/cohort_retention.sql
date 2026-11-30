-- Cohort retention matrix in plain SQL (SQLite dialect).
--
-- Input table  : transactions(user_id INTEGER, txn_date TEXT 'YYYY-MM-DD', revenue REAL)
--                one row per customer-day (built by cohort_cltv.cleaning.build_transactions).
-- Parameter    : :last_complete_month  'YYYY-MM' - the last month the data covers fully.
--                Later (partial) months are ignored, as in the pandas implementation.
-- Output       : one row per (cohort_month, month_index) with active customers,
--                cohort size, retention % and revenue.
--
-- Definitions are identical to src/cohort_cltv/cohorts.py:
--   cohort      = month of a customer's first purchase,
--   month_index = whole months since the cohort month,
--   retained    = at least one purchase in that month.

WITH txn AS (
    SELECT user_id,
           substr(txn_date, 1, 7) AS month,
           revenue
    FROM transactions
),
first_purchase AS (
    SELECT user_id, MIN(month) AS cohort_month
    FROM txn
    GROUP BY user_id
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM first_purchase
    WHERE cohort_month <= :last_complete_month
    GROUP BY cohort_month
),
activity AS (
    SELECT t.user_id,
           f.cohort_month,
           t.month,
           SUM(t.revenue) AS revenue,
           (CAST(substr(t.month, 1, 4) AS INTEGER) * 12 + CAST(substr(t.month, 6, 2) AS INTEGER))
         - (CAST(substr(f.cohort_month, 1, 4) AS INTEGER) * 12 + CAST(substr(f.cohort_month, 6, 2) AS INTEGER))
               AS month_index
    FROM txn t
    JOIN first_purchase f USING (user_id)
    WHERE t.month <= :last_complete_month
      AND f.cohort_month <= :last_complete_month
    GROUP BY t.user_id, f.cohort_month, t.month
)
SELECT a.cohort_month,
       a.month_index,
       COUNT(DISTINCT a.user_id)                                        AS active_customers,
       s.cohort_size,
       ROUND(100.0 * COUNT(DISTINCT a.user_id) / s.cohort_size, 2)      AS retention_pct,
       ROUND(SUM(a.revenue), 2)                                         AS revenue
FROM activity a
JOIN cohort_size s USING (cohort_month)
GROUP BY a.cohort_month, a.month_index, s.cohort_size
ORDER BY a.cohort_month, a.month_index;
