-- One row per customer. cid is a dense 0-based id in customer_id order.
CREATE OR REPLACE TABLE customers AS
WITH src AS (
    SELECT *
    FROM read_csv(
        getvariable('customers_csv'),
        header = true, delim = ',', quote = '"', escape = '"',
        columns = {
            'customer_id': 'VARCHAR', 'FN': 'DOUBLE', 'Active': 'DOUBLE',
            'club_member_status': 'VARCHAR', 'fashion_news_frequency': 'VARCHAR',
            'age': 'DOUBLE', 'postal_code': 'VARCHAR'
        }
    )
)
SELECT
    CAST(row_number() OVER (ORDER BY customer_id) - 1 AS INTEGER) AS cid,
    customer_id,
    CAST(age AS INTEGER) AS age,
    CAST(CASE
        WHEN age IS NULL THEN 0
        WHEN age < 20 THEN 1
        WHEN age < 25 THEN 2
        WHEN age < 30 THEN 3
        WHEN age < 40 THEN 4
        WHEN age < 50 THEN 5
        WHEN age < 60 THEN 6
        ELSE 7
    END AS INTEGER) AS age_bucket,
    nullif(club_member_status, '') AS club_member_status,
    -- The source spells "no newsletter" both NONE and None.
    CASE WHEN upper(fashion_news_frequency) = 'NONE' THEN 'NONE'
         ELSE nullif(fashion_news_frequency, '') END AS fashion_news_frequency,
    postal_code
FROM src
ORDER BY cid;
