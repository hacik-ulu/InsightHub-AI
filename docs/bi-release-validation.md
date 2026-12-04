# BI release validation

## P3 follow-up evidence

- P1 received upstream HTTP 504 responses in 9.625 s and 10.844 s. A successful
  follow-up that used one repair took 11.563 s.
- P2 read-only PostgreSQL verification matched an independent query across four
  synthetic groups, including unmatched cohorts, a zero baseline and full
  denominators of 130 and 240 TRY. The SQL checks did not access sales records.
- P2 live trials also observed an upstream HTTP 504 (~9.85 s), upstream HTTP
  503, and HTTP 400 during a retry or repair. P3 reproduced the 400 with a
  6.5-second SDK timeout. The server rejected the derived deadline. P3 keeps the
  server deadline at 10 seconds and preserves the shorter local I/O budget.
- Measure live interpretation separately from transport and SQL correctness.
  A grouped comparison returned HTTP 200 while omitting the requested top-two
  limit and sorting by percentage change instead of absolute change. Include
  limits, ranking basis, date scope and mixed-result completeness in the
  comparison between models.
- P3 kept Flash-Lite with LOW thinking. The final ranked intent matched in
  1.66 s. A second live probe with a reduced local budget reached that budget
  without HTTP 400. Earlier MINIMAL probes missed the ranking limit or hit
  HTTP 503, and the Flash candidate hit upstream HTTP 504.

Run the default suite with the project interpreter. It uses SQLite and mocked
Gemini responses. The PostgreSQL fixture test is skipped by default.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## PostgreSQL gate

Use a dedicated local database named `insighthub_bi_test` on a direct loopback
connection. Prepare its empty `sales` table using the existing project schema.
Load the following six synthetic records into that database only.
The expression check uses that synthetic table explicitly. The default
automated suite separately verifies private dataset authorization and expiry.

```sql
INSERT INTO sales (order_id, order_date, product_name, category, quantity, unit_price, region)
VALUES
  ('BI-R1', '2025-01-05', 'Laptop', 'Electronics', 2, 100, 'Marmara'),
  ('BI-R2', '2025-01-09', 'Mug Blue', 'Ev ve Mutfak', 3, 10, 'Ege'),
  ('BI-R3', '2025-02-02', 'Laptop', 'Electronics', 1, 100, 'Marmara'),
  ('BI-R4', '2025-02-08', 'Mug Green', 'Home & Kitchen', 2, 15, 'Aegean'),
  ('BI-R5', '2025-03-01', 'Shirt', 'Apparel', 4, 20, 'Marmara'),
  ('BI-R6', '2024-11-02', 'Mug Blue', 'Home & Kitchen', 1, 10, 'Aegean');
```

Set `INSIGHTHUB_BI_TEST_POSTGRES_URL` to the dedicated database URL in the
test process environment. Use the `postgresql+psycopg` scheme, a literal
`127.0.0.1` or `::1` host, and no URL query parameters. Use a direct local
server and a role with read access. The test does not seed, truncate, migrate
or delete anything. Use development mode for this local gate.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_bi_postgresql.py
```

Require one passed test and zero skips. The fixture has TRY 440 revenue,
12 units and five orders in 2025, so the average order value is TRY 88.
Electronics contributes TRY 300. Electronics and Apparel total TRY 380,
or 86.36% of TRY 440. January and February have TRY 230 and TRY 130
respectively, a decrease of 43.48%. April has no records. These expectations
come from the fixture arithmetic. The test uses the API's read-only PostgreSQL
snapshot and also checks numeric filters, ranked denominators and entity
ambiguity.

## Live Gemini gate

Run once after explicit approval, against the same synthetic fixture and a
local FastAPI stack. Use a dedicated Gemini key with an approved request
budget. Run serially in batches of at most five HTTP requests per 60 seconds
and honor `Retry-After`. The table is one pass of twelve requests, including
two direct numbered selections. A selection should require zero provider
calls. The remaining ten requests allow at most twenty Gemini calls in total,
including eligible single repairs. Stop on quota, a timeout or the call cap.
Record the provider incident separately from intent quality.

| ID | Send through the sales chat | Expected plan and result |
| --- | --- | --- |
| 1 | What did sales add up to during 2025? | Unfiltered 2025 revenue, TRY 440 |
| 2 | 2025'te kasaya ne kadar satış geliri girdi? | Same measure, scope and TRY 440 |
| 3 | How much of 2025 revenue came from the top two categories together? | Combined share, 86.36% of TRY 440 |
| 4 | Ocaktan şubata 2025 cirosu yüzde kaç değişti? | January baseline TRY 230, February TRY 130, −43.48% |
| 5 | Compare January and April 2025 revenue as a percentage. | Missing April cohort, no percentage |
| 6 | Ocak 2025 Marmara cirosu neydi? | January 2025 and Marmara, TRY 200. Start a fresh chat for this sequence |
| 7 | Peki şubatta? | Inherit revenue, year and region; replace the month, TRY 100 |
| 8 | 2025'te toplam kaç adet satıldı? | Independent all-region units, 12 |
| 9 | In 2025, which product performed best? | One ranking-metric clarification, no aggregate rows. Offer revenue and units |
| 10 | Enter the displayed number for units sold | Retain 2025 and product ranking. Shirt, 4 units |
| 11 | How much revenue did Mug generate? | In a fresh chat, disambiguate Mug Blue and Mug Green before aggregation |
| 12 | Enter the displayed number for Mug Green | Reuse pending scope and exact entity, TRY 30 |

Record only case ID, plan pass/fail, result pass/fail, clarification pass/fail,
HTTP status, `X-Analysis-Code` and `Server-Timing` phases. For the two direct
choices verify zero Gemini and repair duration. For missing data, verify the
answer states the missing cohort and does not substitute a zero. Compare the
captured plan fields before judging result correctness. Report every mismatch
and how many cases were unavailable. Release requires the PostgreSQL gate and
all applicable checks for the twelve live cases to pass. Do not use this small
gate as a general live accuracy estimate.
