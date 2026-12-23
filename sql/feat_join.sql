-- Candidate frame -> every feature, one output row per input row, in input order.
WITH total AS (SELECT cid, count(*) AS n FROM feat_history GROUP BY cid),
item AS (
    SELECT cid, aid, count(*) AS n, max(t_dat) AS last_buy, count(DISTINCT t_dat) AS days FROM feat_history GROUP BY cid, aid
),
product AS (
    SELECT cid, product_code, count(*) AS n, max(t_dat) AS last_buy
    FROM feat_history GROUP BY cid, product_code
),
ptype AS (
    SELECT cid, product_type_no, count(*) AS n, max(t_dat) AS last_buy,
           count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 56) AS n_8w
    FROM feat_history GROUP BY cid, product_type_no
),
dept AS (
    SELECT cid, department_no, count(*) AS n, max(t_dat) AS last_buy,
           count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 56) AS n_8w
    FROM feat_history GROUP BY cid, department_no
),
sect AS (
    SELECT cid, section_no, count(*) AS n,
           count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 56) AS n_8w
    FROM feat_history GROUP BY cid, section_no
),
garment AS (SELECT cid, garment_group_no, count(*) AS n FROM feat_history GROUP BY ALL),
colour AS (SELECT cid, colour_group_code, count(*) AS n FROM feat_history GROUP BY ALL),
idx AS (SELECT cid, index_group_no, count(*) AS n FROM feat_history GROUP BY ALL),
recent AS (
    SELECT
        cid,
        count(*) FILTER (WHERE t_dat >= DATE '{cutoff}' - 7) AS cust_purchases_1w,
        (max(t_dat) - min(t_dat)) / nullif(count(DISTINCT t_dat) - 1, 0) AS cust_days_between,
        count(DISTINCT aid) / count(*) AS cust_distinct_share,
        max(price) AS cust_max_price
    FROM feat_history GROUP BY cid
),
-- The customer's last 20 different items, newest first, matched to each candidate through the
-- item pairs. Sums are over whole numbers, so parallel runs give the same digits.
seeds AS (
    SELECT cid, aid, rank, last_buy = max(last_buy) OVER (PARTITION BY cid) AS newest
    FROM (
        SELECT *, row_number() OVER (PARTITION BY cid ORDER BY last_buy DESC, aid) AS rank
        FROM item
    )
    WHERE rank <= 20
),
next_score AS (
    SELECT feat_row, max(v) AS pair_next_max,
           sum(round(1e9 * w * v)::BIGINT) / 1e9 AS pair_next_sum,
           max(v) FILTER (WHERE newest) AS pair_next_newest
    FROM (
        SELECT c.feat_row, s.newest, pow(0.9, s.rank - 1) AS w, p.n / (b.n + 10.0) AS v
        FROM feat_cands c
        JOIN seeds s ON s.cid = c.cid
        JOIN {feat_next} p ON p.src = s.aid AND p.dst = c.aid
        JOIN {feat_buyers} b ON b.aid = s.aid
    )
    GROUP BY feat_row
),
same_score AS (
    SELECT feat_row, max(v) AS pair_same_day_max,
           sum(round(1e9 * w * v)::BIGINT) / 1e9 AS pair_same_day_sum,
           max(v) FILTER (WHERE newest) AS pair_same_day_newest
    FROM (
        SELECT c.feat_row, s.newest, pow(0.9, s.rank - 1) AS w,
               p.n / (sqrt(b.n * d.n) + 5) AS v
        FROM feat_cands c
        JOIN seeds s ON s.cid = c.cid
        JOIN {feat_same_day} p ON p.src = s.aid AND p.dst = c.aid
        JOIN {feat_buyers} b ON b.aid = s.aid
        JOIN {feat_buyers} d ON d.aid = c.aid
    )
    GROUP BY feat_row
)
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
    cu.cust_age - i.item_mean_buyer_age AS pair_age_gap,
    ir.* EXCLUDE (aid),
    ps.* EXCLUDE (product_code),
    ag.age_share_1w,
    ag.age_share_4w,
    recent.* EXCLUDE (cid),
    next_score.* EXCLUDE (feat_row),
    same_score.* EXCLUDE (feat_row),
    DATE '{cutoff}' - ptype.last_buy AS pair_days_since_product_type,
    ptype.n_8w AS pair_product_type_8w,
    DATE '{cutoff}' - dept.last_buy AS pair_days_since_department,
    dept.n_8w AS pair_department_8w,
    sect.n_8w AS pair_section_8w,
    coalesce(garment.n, 0) / total.n AS pair_share_garment_group,
    item.days AS pair_days_bought
FROM feat_cands c
JOIN articles a ON a.aid = c.aid
LEFT JOIN customers person ON person.cid = c.cid
LEFT JOIN {feat_customer} cu ON cu.cid = c.cid
LEFT JOIN {feat_item} i ON i.aid = c.aid
LEFT JOIN {feat_item_recent} ir ON ir.aid = c.aid
LEFT JOIN {feat_product} ps ON ps.product_code = a.product_code
LEFT JOIN {feat_agegroup} ag
    ON ag.age_bucket = coalesce(person.age_bucket, -1) AND ag.aid = c.aid
LEFT JOIN recent ON recent.cid = c.cid
LEFT JOIN next_score ON next_score.feat_row = c.feat_row
LEFT JOIN same_score ON same_score.feat_row = c.feat_row
LEFT JOIN total ON total.cid = c.cid
LEFT JOIN item ON item.cid = c.cid AND item.aid = c.aid
LEFT JOIN product ON product.cid = c.cid AND product.product_code = a.product_code
LEFT JOIN ptype ON ptype.cid = c.cid AND ptype.product_type_no = a.product_type_no
LEFT JOIN dept ON dept.cid = c.cid AND dept.department_no = a.department_no
LEFT JOIN sect ON sect.cid = c.cid AND sect.section_no = a.section_no
LEFT JOIN garment ON garment.cid = c.cid AND garment.garment_group_no = a.garment_group_no
LEFT JOIN colour ON colour.cid = c.cid AND colour.colour_group_code = a.colour_group_code
LEFT JOIN idx ON idx.cid = c.cid AND idx.index_group_no = a.index_group_no
ORDER BY c.feat_row;
