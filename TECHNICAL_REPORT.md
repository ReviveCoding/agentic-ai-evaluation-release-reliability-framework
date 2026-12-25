# From tool selection to a grounded dialogue outcome

Technical report · agentic-ai-evaluation-release-reliability-framework

The corrected CPU evaluation gives two different estimates of transfer to the official Schema-Guided Dialogue test split. The model chose the right tool on 71.08% of runs and achieved trajectory success on 49.14%. A release review based only on routing accuracy would miss a 21.94 percentage point gap.

## What each run measures

The scikit-learn policy and retrieval reranker use up to 500 training dialogues. Calibration has its own internal partition. The official development and test evaluations each cap input at 250 dialogues. One dialogue can generate several runs, so the run counts below cannot serve as independent dialogue counts for a confidence interval.

A route selects the tool. Retrieval supplies evidence, and the trace records the execution and release decision. Compatible evidence can support a task even when it differs from the exact source record. Reviewing both retrieval criteria helps distinguish an attribution error from an execution failure.

## Corrected evaluation

| Split | Runs | Tool accuracy | Trajectory success | Pass / review / block |
| --- | ---: | ---: | ---: | ---: |
| In domain | 571 | 83.19% | 66.20% | 163 / 408 / 0 |
| Official dev | 2,966 | 72.39% | 59.64% | 807 / 2,151 / 8 |
| Official test | 3,645 | 71.08% | 49.14% | 950 / 2,218 / 477 |

On test, 2,695 runs went to review or block. That workload matters even with zero recorded unsafe attempts under the supplied schema. Synthetic stress produced 12 unsafe attempts across 640 runs. None received a pass. The hybrid arm contributed two attempts in 160 runs and failed the zero-unsafe-completion check. Catching an attempt and preventing its generation are distinct requirements.

## Replay and comparability

All 408 in-domain review traces replayed successfully. Follow the CPU build, training, evaluation and replay sequence in the project documentation. Reconcile each row by summing the three dispositions. The archived GPU run predates corrections to scoring and execution. Its difference from these values cannot identify a hardware or model effect.

## Source record

- [Project documentation at 65dc6df51](https://github.com/ReviveCoding/agentic-ai-evaluation-release-reliability-framework/blob/65dc6df51437f86e73add7c92cf35d6c4471b643/README.md)
- [docs/RESULTS.md](https://github.com/ReviveCoding/agentic-ai-evaluation-release-reliability-framework/blob/65dc6df51437f86e73add7c92cf35d6c4471b643/docs/RESULTS.md)
- [reports/corrected_cpu_validation.json](https://github.com/ReviveCoding/agentic-ai-evaluation-release-reliability-framework/blob/65dc6df51437f86e73add7c92cf35d6c4471b643/reports/corrected_cpu_validation.json)
- [reports/monte_carlo_validation_report.md](https://github.com/ReviveCoding/agentic-ai-evaluation-release-reliability-framework/blob/65dc6df51437f86e73add7c92cf35d6c4471b643/reports/monte_carlo_validation_report.md)
- [docs/EVALUATION_PROTOCOL.md](https://github.com/ReviveCoding/agentic-ai-evaluation-release-reliability-framework/blob/65dc6df51437f86e73add7c92cf35d6c4471b643/docs/EVALUATION_PROTOCOL.md)
