-- One row per article. aid is a dense 0-based id in article_id order. article_id stays text.
CREATE OR REPLACE TABLE articles AS
WITH src AS (
    SELECT *
    FROM read_csv(
        getvariable('articles_csv'),
        header = true, delim = ',', quote = '"', escape = '"', all_varchar = true
    )
)
SELECT
    CAST(row_number() OVER (ORDER BY article_id) - 1 AS INTEGER) AS aid,
    article_id,
    CAST(product_code AS INTEGER) AS product_code,
    prod_name,
    CAST(product_type_no AS INTEGER) AS product_type_no,
    CAST(graphical_appearance_no AS INTEGER) AS graphical_appearance_no,
    CAST(colour_group_code AS INTEGER) AS colour_group_code,
    CAST(department_no AS INTEGER) AS department_no,
    index_code,
    CAST(index_group_no AS INTEGER) AS index_group_no,
    CAST(section_no AS INTEGER) AS section_no,
    CAST(garment_group_no AS INTEGER) AS garment_group_no
FROM src
ORDER BY aid;
