-- How often `src` and `dst` were bought by the same customer on the same day.
CREATE OR REPLACE TEMP TABLE {table} AS
SELECT a.aid AS src, b.aid AS dst, count(*) AS n
FROM {feat_recent_buys} a
JOIN {feat_recent_buys} b ON a.cid = b.cid AND a.t_dat = b.t_dat AND a.aid <> b.aid
GROUP BY a.aid, b.aid
HAVING count(*) >= 2;
