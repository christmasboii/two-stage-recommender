-- One row per article that sold before {cutoff}. Articles with no earlier sale have no row, so
-- everything here is null for them. A zero in item_sales_* is a real zero: sold before, not lately.
CREATE OR REPLACE TEMP TABLE {table} AS
WITH base AS (
    SELECT
        t.aid,
        count(*) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 7)  AS item_sales_1w,
        count(*) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 14) AS item_sales_2w,
        count(*) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 28) AS item_sales_4w,
        min(t.t_dat) AS first_sale,
        max(t.t_dat) AS last_sale,
        avg(t.price) AS price_all,
        avg(t.price) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 28) AS price_4w,
        avg(c.age) AS item_mean_buyer_age
    FROM tx t
    JOIN customers c USING (cid)
    WHERE t.t_dat < DATE '{cutoff}'
    GROUP BY t.aid
),
-- Share of the last 12 weeks' buyers who bought the article on more than one day.
repeats AS (
    SELECT aid, avg((days > 1)::INT) AS item_repeat_rate
    FROM (
        SELECT aid, cid, count(DISTINCT t_dat) AS days
        FROM tx
        WHERE t_dat < DATE '{cutoff}' AND t_dat >= DATE '{cutoff}' - 84
        GROUP BY aid, cid
    )
    GROUP BY aid
)
SELECT
    b.aid,
    b.item_sales_1w,
    b.item_sales_2w,
    b.item_sales_4w,
    -- Last week against the 4-week weekly mean: 1 is flat, 4 means every sale was last week.
    4.0 * b.item_sales_1w / nullif(b.item_sales_4w, 0) AS item_trend,
    DATE '{cutoff}' - b.first_sale AS item_days_since_first_sale,
    DATE '{cutoff}' - b.last_sale AS item_days_since_last_sale,
    coalesce(b.price_4w, b.price_all) AS item_mean_price,
    b.item_mean_buyer_age,
    r.item_repeat_rate
FROM base b
LEFT JOIN repeats r USING (aid);
