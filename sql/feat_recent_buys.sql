-- The latest 40 purchases per customer in the 70 days before {cutoff}: the input of the item pairs.
CREATE OR REPLACE TEMP TABLE {table} AS
SELECT DISTINCT cid, aid, t_dat
FROM tx
WHERE t_dat < DATE '{cutoff}' AND t_dat >= DATE '{cutoff}' - 70
QUALIFY row_number() OVER (PARTITION BY cid ORDER BY t_dat DESC, aid) <= 40;
