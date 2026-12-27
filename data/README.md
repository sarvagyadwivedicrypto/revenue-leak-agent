# Test data for the Revenue Leak Agent

| File | What it is |
|---|---|
| sales.csv | SIMULATED electrical distributor, 300 shops, Dec 2024 to Nov 2026. One row per product group per bill. |
| outstanding.csv | SIMULATED overdue bills for some of those shops. |
| truth.csv | The answers: which shops were made to leak, how and when. Do not open until Stage 3. Never use it as a model input. |
| real_sales.csv | REAL sales of a UK gift wholesaler, Dec 2010 to Dec 2011, in pounds. No answer file exists, as in real life. |

Kinds in truth.csv: none, stopped, shrinking, lost_group (dropped one product group), temporary (closed for some weeks, then returned).
Negative amounts in real_sales.csv are returns or cancellations.

Source of real_sales.csv: Chen, D. (2015), Online Retail, UCI Machine Learning Repository, CC BY 4.0. Changed: rows without a customer removed, product groups guessed from product names, lines summed per bill.

Never describe the simulated data as a real client.
