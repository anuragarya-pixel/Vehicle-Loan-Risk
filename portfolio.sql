-- "loans" is a registered in-memory data frame. Only aggregates leave DuckDB.
SELECT strftime(dt,'%Y-%m') AS period,
       coalesce("Employment.Type",'Unknown') AS employment,
       CASE WHEN ltv < 60 THEN '<60%' WHEN ltv < 70 THEN '60–69%'
            WHEN ltv < 80 THEN '70–79%' WHEN ltv < 90 THEN '80–89%' ELSE '90%+' END AS tier,
       CASE WHEN "PERFORM_CNS.SCORE"=0 THEN 'No history'
            WHEN "PERFORM_CNS.SCORE"<300 THEN 'Unscored'
            WHEN "PERFORM_CNS.SCORE"<600 THEN '300–599'
            WHEN "PERFORM_CNS.SCORE"<750 THEN '600–749' ELSE '750+' END AS bureau,
       count(*) AS loans, sum(loan_default)::BIGINT AS misses,
       sum(disbursed_amount)::BIGINT AS principal, sum(ltv) AS total_ltv
FROM loans GROUP BY ALL ORDER BY 1,2,3,4
