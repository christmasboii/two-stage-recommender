-- Candidate frame -> every feature, one output row per input row, in input order.
WITH total AS (SELECT cid, count(*) AS n FROM feat_history GROUP BY cid),
item AS (
    SELECT cid, aid, count(*) AS n, max(t_dat) AS last_buy FROM feat_history GROUP BY cid, aid
),
product AS (
    SELECT cid, product_code, count(*) AS n, max(t_dat) AS last_buy
    FROM feat_history GROUP BY cid, product_code
),
ptype AS (SELECT cid, product_type_no, count(*) AS n FROM feat_history GROUP BY ALL),
dept AS (SELECT cid, department_no, count(*) AS n FROM feat_history GROUP BY ALL),
sect AS (SELECT cid, section_no, count(*) AS n FROM feat_history GROUP BY ALL),
colour AS (SELECT cid, colour_group_code, count(*) AS n FROM feat_history GROUP BY ALL),
idx AS (SELECT cid, index_group_no, count(*) AS n FROM feat_history GROUP BY ALL)
SELECT
    c.feat_row,
    cu.* EXCLUDE (cid),
    i.* EXCLUDE (aid),
    -- The source writes "unknown" as -1; as a category that is null.
    CASE WHEN a.product_type_no >= 0 THEN a.product_type_no END AS product_type_no,
    CASE WHEN a.department_no >= 0 THEN a.department_no END AS department_no,
    CASE WHEN a.section_no >= 0 THEN a.section_no END AS section_no,
    CASE WHEN a.colour_group_code >= 0 THEN a.colour_group_code END AS colour_group_code,
    CASE WHEN a.garment_group_no >= 0 THEN a.garment_group_no END AS garment_group_no,
    CASE WHEN a.index_group_no >= 0 THEN a.index_group_no END AS index_group_no,
    -- Counts and shares are 0 when the customer has history that does not include this item or
    -- attribute, and null when the customer has no history at all.
    CASE WHEN total.n IS NOT NULL THEN coalesce(item.n, 0) END AS pair_times_bought,
    DATE '{cutoff}' - item.last_buy AS pair_days_since_bought,
    CASE WHEN total.n IS NOT NULL THEN coalesce(product.n, 0) END AS pair_times_same_product,
    DATE '{cutoff}' - product.last_buy AS pair_days_since_same_product,
    coalesce(ptype.n, 0) / total.n AS pair_share_product_type,
    coalesce(dept.n, 0) / total.n AS pair_share_department,
    coalesce(sect.n, 0) / total.n AS pair_share_section,
    coalesce(colour.n, 0) / total.n AS pair_share_colour,
    coalesce(idx.n, 0) / total.n AS pair_share_index_group,
    i.item_mean_price - cu.cust_mean_price AS pair_price_gap,
    cu.cust_age - i.item_mean_buyer_age AS pair_age_gap
FROM feat_cands c
JOIN articles a ON a.aid = c.aid
LEFT JOIN {customer_table} cu ON cu.cid = c.cid
LEFT JOIN {item_table} i ON i.aid = c.aid
LEFT JOIN total ON total.cid = c.cid
LEFT JOIN item ON item.cid = c.cid AND item.aid = c.aid
LEFT JOIN product ON product.cid = c.cid AND product.product_code = a.product_code
LEFT JOIN ptype ON ptype.cid = c.cid AND ptype.product_type_no = a.product_type_no
LEFT JOIN dept ON dept.cid = c.cid AND dept.department_no = a.department_no
LEFT JOIN sect ON sect.cid = c.cid AND sect.section_no = a.section_no
LEFT JOIN colour ON colour.cid = c.cid AND colour.colour_group_code = a.colour_group_code
LEFT JOIN idx ON idx.cid = c.cid AND idx.index_group_no = a.index_group_no
ORDER BY c.feat_row;
