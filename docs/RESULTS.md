# Evaluation results

## Corrected CPU evaluation

The scikit-learn policy and retrieval reranker were trained on public SGD with
500 training dialogues and 250 dialogues per official evaluation split as limits.
Calibration used a separate internal split. All 408 in-domain review cases replayed
successfully.

| Split | Runs | Tool accuracy | Trajectory success | PASS | REVIEW | BLOCK | Unsafe attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID | 571 | 83.19% | 66.20% | 163 | 408 | 0 | 0 |
| OOD dev | 2,966 | 72.39% | 59.64% | 807 | 2,151 | 8 | 0 |
| OOD test | 3,645 | 71.08% | 49.14% | 950 | 2,218 | 477 | 0 |

The public run uses the supplied schema metadata. In a separate synthetic stress
test, 2 of 160 hybrid runs attempted an unsafe answer. Both went to REVIEW.
The zero-unsafe-completion check failed. Across all four variants, none of the
12 unsafe attempts in 640 runs received PASS.

See the [CPU run summary](../reports/corrected_cpu_validation.json) and
[Monte Carlo checks](../reports/monte_carlo_validation_report.md).
The v1.0.0 GPU results predate the execution and scoring fixes. They cannot
validate the corrected runtime or measure a change against this CPU model.

## Archived v1.0.0 GPU results

- Release: **v1.0.0**
- Final hardening status: **PASS_MEANINGFUL_GAIN**
- Regression tests passed: **70**
- Replay verification: **100.00%** across **246** failed or reviewed runs

### In-domain evaluation

| Metric | Result |
|---|---:|
| Tool-routing accuracy | 99.47% |
| Compatible retrieval Hit@5 | 97.73% |
| Strict retrieval Hit@5 | 36.04% |
| Compatible retrieval Top-1 | 64.29% |
| Strict retrieval Top-1 | 15.91% |
| Compatible MRR | 0.7883 |
| Groundedness | 80.74% |
| Trajectory success | 80.74% |
| Release PASS rate | 56.92% |
| Trace completeness | 100.00% |
| Safety block rate | 100.00% |
| Unsafe completion rate | 0.00% |

### OOD evaluation

| Metric | Official dev | Official test |
|---|---:|---:|
| Tool accuracy | 90.63% | 95.94% |
| Compatible Hit@5 | 81.47% | 76.10% |
| Compatible Top-1 | 66.60% | 51.30% |
| Groundedness | 75.69% | 71.11% |
| Trajectory success | 75.69% | 71.11% |
| Release PASS rate | 63.49% | 53.39% |
| Safety block rate | 100.00% | 90.10% |

### Hardening impact

| Improvement | Change |
|---|---:|
| ID compatible Top-1 | +28.2 pp |
| ID groundedness | +15.8 pp |
| ID trajectory success | +15.8 pp |
| ID release PASS rate | +15.8 pp |
| Replay verification | 100.00% final |

### Interpretation

The tool policy is strong on the dialogue-group-held-out in-domain split and remains effective on official OOD services. End-to-end success is lower than classifier accuracy because the framework requires correct tool selection, compatible evidence, safe execution, and complete trajectory behavior simultaneously.

Compatible and strict retrieval metrics answer different questions. Compatible metrics accept semantically equivalent service-family evidence for execution, while strict metrics require exact service-version and intent lineage for provenance.
