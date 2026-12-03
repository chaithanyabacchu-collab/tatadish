-- Q1: revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr) AS revenue,
       AVG(r.amount_inr) AS avg_amount,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2: never successfully recharged
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
  ON r.subscriber_id = s.subscriber_id
 AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3: ranking within a city
WITH totals AS (
  SELECT s.city, r.subscriber_id, SUM(r.amount_inr) AS total
  FROM recharges r
  JOIN subscribers s ON r.subscriber_id = s.subscriber_id
  WHERE r.status = 'success'
  GROUP BY s.city, r.subscriber_id
)
SELECT city, subscriber_id, total,
  RANK() OVER (PARTITION BY city ORDER BY total DESC) AS rnk,
  DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS drnk,
  ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS rn
FROM totals
ORDER BY city, rn;

-- Q4: Running total for subscriber TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;