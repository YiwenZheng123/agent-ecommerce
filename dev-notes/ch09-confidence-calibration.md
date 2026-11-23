# evidence_confidence calibration 20261123-145743

- cases: 191 (30 out-of-KB, 161 in-KB); whole-query retrieval, hybrid_rerank, rewrite on
- grid: 13728 combinations (weights step 0.1 x thresholds 0.05-0.80 x item floors [0.05, 0.1, 0.2])
- false refusal cap: 5.0%; elapsed 59s

## Recommended

| w_top1 | w_count | w_margin | w_key | min_item_score | threshold | D block | false refusal |
|---|---|---|---|---|---|---|---|
| 0.7 | 0.2 | 0.0 | 0.1 | 0.05 | 0.2 | 80.0% | 5.0% |

## Legacy (top-1 >= threshold)

| threshold | D block | false refusal |
|---|---|---|
| 0.05 | 76.7% | 3.1% |

## Top 10 combinations

| # | w_top1 | w_count | w_margin | w_key | min_item_score | threshold | D block | false refusal |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.7 | 0.2 | 0.0 | 0.1 | 0.05 | 0.2 | 80.0% | 5.0% |
| 2 | 0.5 | 0.4 | 0.0 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 3 | 0.4 | 0.5 | 0.0 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 4 | 0.0 | 0.5 | 0.4 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 5 | 0.6 | 0.2 | 0.1 | 0.1 | 0.05 | 0.2 | 80.0% | 5.0% |
| 6 | 0.4 | 0.4 | 0.1 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 7 | 0.3 | 0.5 | 0.1 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 8 | 0.3 | 0.4 | 0.2 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 9 | 0.2 | 0.5 | 0.2 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |
| 10 | 0.1 | 0.5 | 0.3 | 0.1 | 0.05 | 0.25 | 80.0% | 5.0% |

## Per-bucket refusals, recommended policy

| bucket | refused / total | refused ids |
|---|---|---|
| A_policy | 2 / 50 | A45, A48 |
| B_model | 0 / 41 | - |
| C_colloquial | 5 / 40 | C13, C17, C32, C33, C34 |
| D_out_of_kb | 24 / 30 | D01, D02, D03, D04, D05, D06, D07, D08, D09, D10, D11, D12, D13, D14, D15, D16, D17, D18, D19, D20, D23, D24, D26, D28 |
| E_multi | 1 / 30 | E27 |

## Per-bucket refusals, legacy

| bucket | refused / total | refused ids |
|---|---|---|
| A_policy | 2 / 50 | A45, A48 |
| B_model | 0 / 41 | - |
| C_colloquial | 2 / 40 | C13, C32 |
| D_out_of_kb | 23 / 30 | D01, D02, D03, D04, D05, D06, D07, D08, D09, D10, D11, D12, D13, D14, D15, D16, D17, D18, D19, D20, D23, D24, D26 |
| E_multi | 1 / 30 | E27 |
