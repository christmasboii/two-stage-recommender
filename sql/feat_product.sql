-- Sales of all colours of a product together.
CREATE OR REPLACE TEMP TABLE {table} AS
SELECT
    a.product_code,
    count(*) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 7) AS product_sales_1w,
    count(*) AS product_sales_4w
FROM tx t
JOIN articles a USING (aid)
WHERE t.t_dat < DATE '{cutoff}' AND t.t_dat >= DATE '{cutoff}' - 28
GROUP BY a.product_code;
