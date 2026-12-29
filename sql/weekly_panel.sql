-- Panel hebdomadaire produit x magasin, à partir des trois fichiers M5.
CREATE OR REPLACE TABLE calendar AS
SELECT CAST(substr(d, 3) AS INTEGER) AS day, CAST(date AS DATE) AS date, wm_yr_wk,
       event_name_1, event_name_2, snap_CA, snap_TX, snap_WI
FROM read_csv('{raw}/calendar.csv', header = true);

-- Semaines complètes du calendrier. Les 277 premières (0 à 276) ont 7 jours de ventes observés,
-- les suivantes n'ont que le calendrier et les prix : elles servent à décider en fin de période.
CREATE OR REPLACE TABLE weeks AS
SELECT wm_yr_wk, row_number() OVER (ORDER BY wm_yr_wk) - 1 AS week, min(date) AS start_date,
       sum(snap_CA) AS snap_CA, sum(snap_TX) AS snap_TX, sum(snap_WI) AS snap_WI
FROM calendar
GROUP BY wm_yr_wk HAVING count(*) = 7;

CREATE OR REPLACE TABLE sales AS
SELECT s.item_id, s.dept_id, s.cat_id, s.store_id, w.week, sum(s.units) AS units,
       count(*) FILTER (s.units = 0) AS zero_days
FROM (UNPIVOT (SELECT * EXCLUDE (id, state_id) FROM read_csv('{raw}/sales_train_evaluation.csv', header = true))
      ON COLUMNS('^d_[0-9]+$') INTO NAME d VALUE units) s
JOIN calendar c ON c.day = CAST(substr(s.d, 3) AS INTEGER)
JOIN weeks w USING (wm_yr_wk)
WHERE w.week < 277
GROUP BY ALL;

CREATE OR REPLACE TABLE prices AS
SELECT p.item_id, p.store_id, w.week, p.sell_price AS price
FROM read_csv('{raw}/sell_prices.csv', header = true) p JOIN weeks w USING (wm_yr_wk);

CREATE OR REPLACE TABLE panel AS
SELECT s.*, p.price
FROM sales s LEFT JOIN prices p USING (item_id, store_id, week);
