-- Purchases before {cutoff} of the customers in the current chunk, with the attributes the
-- customer x item features compare on.
CREATE OR REPLACE TEMP TABLE feat_history AS
SELECT
    t.cid, t.aid, t.t_dat, t.price, a.product_code, a.product_type_no, a.department_no, a.section_no,
    a.colour_group_code, a.garment_group_no, a.index_group_no
FROM tx t
JOIN articles a USING (aid)
WHERE t.t_dat < DATE '{cutoff}'
  AND t.cid IN (SELECT DISTINCT cid FROM feat_cands);
