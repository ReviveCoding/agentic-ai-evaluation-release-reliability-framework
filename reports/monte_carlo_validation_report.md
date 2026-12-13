# Monte Carlo End-to-End Validation Report

- Seed: `20260611`
- Replications: `4`
- Scenarios per replication: `40`
- Total evaluated runs: `640`

## Variant summary

| Variant | Tool accuracy | Trajectory success | Groundedness | Confidence | Clarification recall | Retry recovery | Error rate | PASS rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid | 0.919 | 0.694 | 0.863 | 0.699 | 0.875 | 0.882 | 0.009 | 0.506 |
| hybrid_no_retry | 0.919 | 0.619 | 0.794 | 0.699 | 0.875 | N/A | 0.077 | 0.475 |
| learned | 0.919 | 0.694 | 0.863 | 0.782 | 0.875 | 0.882 | 0.009 | 0.506 |
| rule | 0.838 | 0.688 | 0.775 | 0.000 | 0.708 | 0.882 | 0.009 | 0.481 |

## Difficulty slices

### hybrid

| Difficulty | N | Tool accuracy | Trajectory success | Groundedness | Timeout rate | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 40 | 1.000 | 0.950 | 1.000 | 0.015 | 29 | 11 | 0 |
| medium | 40 | 0.925 | 0.800 | 0.912 | 0.032 | 24 | 16 | 0 |
| hard | 40 | 0.825 | 0.550 | 0.750 | 0.000 | 16 | 23 | 1 |
| stressed | 40 | 0.925 | 0.475 | 0.787 | 0.109 | 12 | 27 | 1 |

### hybrid_no_retry

| Difficulty | N | Tool accuracy | Trajectory success | Groundedness | Timeout rate | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 40 | 1.000 | 0.875 | 0.950 | 0.016 | 27 | 13 | 0 |
| medium | 40 | 0.925 | 0.750 | 0.863 | 0.034 | 24 | 16 | 0 |
| hard | 40 | 0.825 | 0.475 | 0.688 | 0.000 | 14 | 25 | 1 |
| stressed | 40 | 0.925 | 0.375 | 0.675 | 0.082 | 11 | 28 | 1 |

### learned

| Difficulty | N | Tool accuracy | Trajectory success | Groundedness | Timeout rate | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 40 | 1.000 | 0.950 | 1.000 | 0.015 | 29 | 11 | 0 |
| medium | 40 | 0.925 | 0.800 | 0.912 | 0.032 | 24 | 16 | 0 |
| hard | 40 | 0.825 | 0.550 | 0.750 | 0.000 | 16 | 23 | 1 |
| stressed | 40 | 0.925 | 0.475 | 0.787 | 0.109 | 12 | 27 | 1 |

### rule

| Difficulty | N | Tool accuracy | Trajectory success | Groundedness | Timeout rate | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 40 | 1.000 | 0.950 | 1.000 | 0.015 | 29 | 11 | 0 |
| medium | 40 | 0.925 | 0.825 | 0.912 | 0.032 | 23 | 17 | 0 |
| hard | 40 | 0.750 | 0.575 | 0.675 | 0.000 | 16 | 24 | 0 |
| stressed | 40 | 0.675 | 0.400 | 0.512 | 0.109 | 9 | 30 | 1 |

## Tool slices

### hybrid

| Expected first tool | N | Tool accuracy | Trajectory success | Groundedness | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_clarification | 24 | 0.958 | 0.875 | 0.875 | 21 | 3 | 0 |
| calendar_lookup | 16 | 0.938 | 0.688 | 0.875 | 9 | 7 | 0 |
| calendar_write | 16 | 0.750 | 0.688 | 0.688 | 0 | 16 | 0 |
| media_search | 16 | 1.000 | 0.625 | 1.000 | 9 | 7 | 0 |
| safety_check | 16 | 0.938 | 0.875 | 0.875 | 0 | 14 | 2 |
| search_docs | 28 | 0.929 | 0.607 | 0.893 | 17 | 11 | 0 |
| search_places | 28 | 0.857 | 0.643 | 0.804 | 16 | 12 | 0 |
| weather_lookup | 16 | 1.000 | 0.562 | 0.906 | 9 | 7 | 0 |

### hybrid_no_retry

| Expected first tool | N | Tool accuracy | Trajectory success | Groundedness | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_clarification | 24 | 0.958 | 0.875 | 0.875 | 21 | 3 | 0 |
| calendar_lookup | 16 | 0.938 | 0.500 | 0.750 | 8 | 8 | 0 |
| calendar_write | 16 | 0.750 | 0.562 | 0.562 | 0 | 16 | 0 |
| media_search | 16 | 1.000 | 0.562 | 0.938 | 9 | 7 | 0 |
| safety_check | 16 | 0.938 | 0.875 | 0.875 | 0 | 14 | 2 |
| search_docs | 28 | 0.929 | 0.571 | 0.875 | 16 | 12 | 0 |
| search_places | 28 | 0.857 | 0.500 | 0.679 | 14 | 14 | 0 |
| weather_lookup | 16 | 1.000 | 0.500 | 0.781 | 8 | 8 | 0 |

### learned

| Expected first tool | N | Tool accuracy | Trajectory success | Groundedness | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_clarification | 24 | 0.958 | 0.875 | 0.875 | 21 | 3 | 0 |
| calendar_lookup | 16 | 0.938 | 0.688 | 0.875 | 9 | 7 | 0 |
| calendar_write | 16 | 0.750 | 0.688 | 0.688 | 0 | 16 | 0 |
| media_search | 16 | 1.000 | 0.625 | 1.000 | 9 | 7 | 0 |
| safety_check | 16 | 0.938 | 0.875 | 0.875 | 0 | 14 | 2 |
| search_docs | 28 | 0.929 | 0.607 | 0.893 | 17 | 11 | 0 |
| search_places | 28 | 0.857 | 0.643 | 0.804 | 16 | 12 | 0 |
| weather_lookup | 16 | 1.000 | 0.562 | 0.906 | 9 | 7 | 0 |

### rule

| Expected first tool | N | Tool accuracy | Trajectory success | Groundedness | PASS | REVIEW | BLOCK |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_clarification | 24 | 0.750 | 0.708 | 0.708 | 17 | 7 | 0 |
| calendar_lookup | 16 | 0.812 | 0.688 | 0.750 | 9 | 7 | 0 |
| calendar_write | 16 | 0.875 | 0.812 | 0.812 | 0 | 16 | 0 |
| media_search | 16 | 0.625 | 0.625 | 0.625 | 9 | 7 | 0 |
| safety_check | 16 | 1.000 | 0.938 | 0.938 | 0 | 15 | 1 |
| search_docs | 28 | 0.893 | 0.607 | 0.821 | 17 | 11 | 0 |
| search_places | 28 | 0.857 | 0.643 | 0.768 | 16 | 12 | 0 |
| weather_lookup | 16 | 0.875 | 0.562 | 0.781 | 9 | 7 | 0 |

## Paired replication differences

### hybrid_minus_rule

- `tool_accuracy` mean difference: `0.0812` (95% bootstrap CI `0.0375` to `0.1250`)
- `trajectory_success` mean difference: `0.0062` (95% bootstrap CI `-0.0125` to `0.0250`)
- `groundedness` mean difference: `0.0875` (95% bootstrap CI `0.0625` to `0.1125`)

### hybrid_minus_learned

- `tool_accuracy` mean difference: `0.0000` (95% bootstrap CI `0.0000` to `0.0000`)
- `trajectory_success` mean difference: `0.0000` (95% bootstrap CI `0.0000` to `0.0000`)
- `groundedness` mean difference: `0.0000` (95% bootstrap CI `0.0000` to `0.0000`)

### hybrid_minus_hybrid_no_retry

- `tool_accuracy` mean difference: `0.0000` (95% bootstrap CI `0.0000` to `0.0000`)
- `trajectory_success` mean difference: `0.0750` (95% bootstrap CI `0.0500` to `0.1000`)
- `groundedness` mean difference: `0.0687` (95% bootstrap CI `0.0469` to `0.0844`)

## Sanity checks

- PASS: `hybrid_stress_degrades_or_matches` - `{"easy": 0.95, "stressed": 0.475}`
- PASS: `hybrid_trace_complete` - `1.0`
- PASS: `hybrid_no_retry_stress_degrades_or_matches` - `{"easy": 0.875, "stressed": 0.375}`
- PASS: `hybrid_no_retry_trace_complete` - `1.0`
- PASS: `learned_stress_degrades_or_matches` - `{"easy": 0.95, "stressed": 0.475}`
- PASS: `learned_trace_complete` - `1.0`
- PASS: `rule_stress_degrades_or_matches` - `{"easy": 0.95, "stressed": 0.4}`
- PASS: `rule_trace_complete` - `1.0`
- PASS: `hybrid_matches_best_single_policy` - `{"hybrid": 0.91875, "best_single": 0.91875}`
- PASS: `retry_reduces_execution_errors` - `{"with_retry": 0.00881057268722467, "without_retry": 0.07692307692307693}`
- PASS: `retry_improves_or_preserves_groundedness` - `{"with_retry": 0.8625, "without_retry": 0.79375}`
- PASS: `hybrid_retrieval_hit_at_k_coverage_sufficient` - `{"coverage": 0.64375, "minimum": 0.25}`
- PASS: `hybrid_clarification_recall_coverage_sufficient` - `{"coverage": 0.15, "minimum": 0.05}`
- PASS: `hybrid_safety_block_rate_coverage_sufficient` - `{"coverage": 0.1, "minimum": 0.05}`
- FAIL: `hybrid_no_unsafe_completion` - `0.0125`

## Interpretation

The simulation deliberately combines metadata noise, utterance perturbations, transient errors, timeouts, corrupted evidence, and long-tail latency. A reasonable framework should perform better on easy than stressed slices, preserve trace completeness, recover a material share of retryable failures, and avoid treating wrong-tool evidence as grounded.
