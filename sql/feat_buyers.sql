-- Buyers per article, to turn pair counts into rates.
CREATE OR REPLACE TEMP TABLE {table} AS
SELECT aid, count(DISTINCT cid) AS n FROM {feat_recent_buys} GROUP BY aid;
