-- Short-term signals of each article that sold in the 84 days before {cutoff}.
CREATE OR REPLACE TEMP TABLE {table} AS
WITH sold AS (
    SELECT
        aid,
        count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 1) AS item_sales_1d,
        count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 3) AS item_sales_3d,
        -- Whole numbers, because a parallel sum of floats can differ in the last digit.
        sum(round(1e6 / (DATE '{cutoff}' - t_dat))::BIGINT) / 1e6 AS item_sales_decayed,
        avg((channel = 2)::INT) FILTER (WHERE t_dat >= DATE '{cutoff}' - 28) AS item_online_share,
        median(price) FILTER (WHERE t_dat >= DATE '{cutoff}' - 7) AS price_1w,
        quantile_cont(price, 0.9) AS price_high,
        count(DISTINCT cid) FILTER (WHERE t_dat >= DATE '{cutoff}' - 7) AS item_buyers_1w
    FROM tx
    WHERE t_dat < DATE '{cutoff}' AND t_dat >= DATE '{cutoff}' - 84
    GROUP BY aid
)
SELECT
    aid, item_sales_1d, item_sales_3d, item_sales_decayed, item_online_share,
    -- Below 1 when the article now sells for less than its usual high price.
    price_1w / nullif(price_high, 0) AS item_price_ratio,
    item_buyers_1w
FROM sold;
