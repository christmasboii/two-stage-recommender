-- Customers who bought `src` and then `dst` on a later day, within 28 days.
CREATE OR REPLACE TEMP TABLE {table} AS
SELECT a.aid AS src, b.aid AS dst, count(DISTINCT a.cid) AS n
FROM {feat_recent_buys} a
JOIN {feat_recent_buys} b ON a.cid = b.cid AND b.t_dat > a.t_dat AND b.t_dat <= a.t_dat + 28
GROUP BY a.aid, b.aid
HAVING count(DISTINCT a.cid) >= 2;
