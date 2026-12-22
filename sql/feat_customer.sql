-- One row per customer. Purchase counts are 0 for a customer with no history before {cutoff};
-- recency, means and shares are null because they are undefined for that customer.
CREATE OR REPLACE TEMP TABLE {table} AS
WITH past AS (
    SELECT
        cid,
        count(*) AS n,
        count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 28) AS n_4w,
        count(DISTINCT t_dat) AS days,
        max(t_dat) AS last_buy,
        avg(price) AS mean_price,
        avg((channel = 2)::INT) AS online_share
    FROM tx
    WHERE t_dat < DATE '{cutoff}'
    GROUP BY cid
)
SELECT
    c.cid,
    c.age AS cust_age,
    CASE c.club_member_status
        WHEN 'ACTIVE' THEN 1 WHEN 'PRE-CREATE' THEN 2 WHEN 'LEFT CLUB' THEN 3
    END AS cust_club_status,
    coalesce(p.n, 0) AS cust_purchases,
    coalesce(p.n_4w, 0) AS cust_purchases_4w,
    DATE '{cutoff}' - p.last_buy AS cust_days_since_last,
    p.mean_price AS cust_mean_price,
    p.online_share AS cust_online_share,
    p.n / p.days AS cust_basket_size
FROM customers c
LEFT JOIN past p USING (cid);
