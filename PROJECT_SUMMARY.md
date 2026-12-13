# Agentic AI Evaluation & Release Reliability Framework

**GPU-Trained Tool Policy, Retrieval Hardening, Deterministic Replay, and Release Gates**

This project is an end-to-end framework for training, executing, evaluating, replaying, and release-gating tool-using AI workflows. It combines a GPU-trained Transformer policy, public SGD data, hierarchical retrieval, learned reranking, trace lineage, failure attribution, stable-field replay, and automated release decisions.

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

See the [CPU run summary](reports/corrected_cpu_validation.json) and
[Monte Carlo checks](reports/monte_carlo_validation_report.md).
The v1.0.0 GPU results predate the execution and scoring fixes. They cannot
validate the corrected runtime or measure a change against this CPU model.
