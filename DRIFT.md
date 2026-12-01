# Drift report

Result of running `nour.drift.drift_report` on `data/reference.csv` and `data/current.csv` (`threshold=0.2`):

| column | PSI | missing (ref) | missing (current) | drifted |
|---|---:|---:|---:|---|
| `weeks_of_cover` | 1.2173 | 0.0000 | 0.0000 | True |
| `supplier_lead_time_days` | 3.3172 | 0.0000 | 0.0000 | True |
| `orders_last_4w` | 0.0037 | 0.0000 | 0.0000 | False |
| `supplier_fill_rate` | 3.7145 | 0.0310 | 0.1567 | True |
| `therapeutic_class` | 0.0023 | 0.0000 | 0.0000 | False |

`drifted_columns`: `["supplier_fill_rate", "supplier_lead_time_days", "weeks_of_cover"]`

Across the two 3,000-row snapshots, all three supply-side features shifted severely—`supplier_fill_rate` (PSI 3.71, with missingness jumping from 3.1% to 15.7%), `supplier_lead_time_days` (PSI 3.32, mean rising from 14.0 to 25.9 days), and `weeks_of_cover` (PSI 1.22, mean dropping from 7.95 to 4.96 weeks). In contrast, `orders_last_4w` (PSI 0.0037) and `therapeutic_class` (PSI 0.0023) barely moved, showing that branch customer demand and product mix remained steady. Together, this pattern points to an upstream supplier or import disruption that is slowing deliveries, cutting partial fills, leaving more fill-rate records unreported, and steadily draining branch safety stock. Because the trained shortage model learned from pre-shock conditions and now encounters fill rates down to 0.39, lead times up to 47 days, and 5× higher fill-rate missingness, its probability estimates risk becoming miscalibrated or triggering out-of-range guards. In the short term, the service should keep routing out-of-range or anomalous inputs to `rule_based_risk` and flag drift alerts for monitoring, while we add missing-value handling and retrain the model on post-shock branch data.
