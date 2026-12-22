-- Every source row, matched to its ids. Left joins keep rows that match nothing, so that the
-- data checks can count them; the bad_* flags separate a null id from an unknown one.
CREATE OR REPLACE TABLE tx_stage AS
WITH src AS (
    SELECT *
    FROM read_csv(
        getvariable('transactions_csv'),
        header = true, delim = ',', quote = '"', escape = '"',
        columns = {
            't_dat': 'DATE', 'customer_id': 'VARCHAR', 'article_id': 'VARCHAR',
            'price': 'DOUBLE', 'sales_channel_id': 'INTEGER'
        }
    )
)
SELECT
    s.t_dat,
    c.cid,
    a.aid,
    CAST(s.price AS FLOAT) AS price,
    s.sales_channel_id AS channel,
    (s.customer_id IS NULL OR s.article_id IS NULL OR s.t_dat IS NULL) AS bad_null,
    coalesce(length(s.article_id) <> 10 OR NOT starts_with(s.article_id, '0'), false) AS bad_format
FROM src AS s
LEFT JOIN customers AS c ON c.customer_id = s.customer_id
LEFT JOIN articles AS a ON a.article_id = s.article_id;
