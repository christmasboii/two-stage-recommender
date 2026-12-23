-- An article's share of the sales to one age group, per 10,000. Unknown age is a group of its own.
CREATE OR REPLACE TEMP TABLE {table} AS
WITH sold AS (
    SELECT
        coalesce(c.age_bucket, -1) AS age_bucket,
        t.aid,
        count(*) FILTER (WHERE t.t_dat >= DATE '{cutoff}' - 7) AS n_1w,
        count(*) AS n_4w
    FROM tx t
    JOIN customers c USING (cid)
    WHERE t.t_dat < DATE '{cutoff}' AND t.t_dat >= DATE '{cutoff}' - 28
    GROUP BY ALL
)
SELECT
    age_bucket,
    aid,
    1e4 * n_1w / nullif(sum(n_1w) OVER (PARTITION BY age_bucket), 0) AS age_share_1w,
    1e4 * n_4w / sum(n_4w) OVER (PARTITION BY age_bucket) AS age_share_4w
FROM sold;
