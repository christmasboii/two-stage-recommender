-- Final purchases table, sorted by date so that `t_dat < cutoff` skips whole blocks.
-- Exact repeats are real purchases (quantity above one) and are kept.
CREATE OR REPLACE TABLE tx AS
SELECT t_dat, cid, aid, price, channel
FROM tx_stage
ORDER BY t_dat, cid, aid, price, channel;
DROP TABLE tx_stage;
