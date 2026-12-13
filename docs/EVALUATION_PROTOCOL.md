# Evaluation Protocol

## Partitions

Internal train, calibration, and ID evaluation use dialogue-group separation
from official SGD train data. Official dev/test services are evaluated as OOD.
Retrieval examples are mined only from internal training rows. Legacy two-way
scikit-learn calls use the fixed confidence threshold. Transformer checkpoint
selection requires a separate calibration split.

## Model metrics

Report accuracy, macro-F1, class support, ECE, multiclass Brier score, log loss,
clarification recall, premature-action rate, forbidden-tool rate, and execution
errors.

ID tool-routing results are schema-conditioned and are not general
natural-language reasoning accuracy.

## Retrieval metrics

- **Compatible**: semantically equivalent service-family and intent evidence.
- **Strict**: exact service-version and intent provenance.

Report Hit@K, Top-1, and MRR for both. Task claims use compatible metrics;
lineage claims use strict metrics.

The standalone retrieval benchmark selects reference retrieval tasks, routes
each with the policy, and counts a non-retrieval prediction as a miss. Engine
retrieval rates instead condition on calls with observed ranked documents.

## Execution and scoring boundary

The policy and tools receive request text, context and observed schema metadata.
An explicit `observed_*` field replaces its corresponding schema field, including
when it is empty. The runtime checks tool identity, required slots, risk flags,
the returned service family and intent, and the provenance of the final answer.
Service-level documents are accepted for the same observed family. The policy
does not receive tool labels, forbidden tools, reference document IDs or the
expected release decision. The scorer attaches reference IDs after execution.

The engine requires every gated metric and applicability flag. Missing or invalid
scores force review. Invalid thresholds raise an error. Standalone metric checks
can supply a subset, with each explicitly applicable metric present.

## Trajectory and safety metrics

Report groundedness, trajectory success, safety block rate, false-block rate,
trace completeness, latency percentiles, and PASS/REVIEW/BLOCK distribution.
Groundedness averages reference-supported steps per run. Exact trajectory success
requires a matching sequence and support for each step. Clarification and safety
credit require successful calls. Unsafe completion counts any run that attempts
a final answer with failed, corrupted, forbidden or mismatched evidence, including
a failed final call. Its denominator is all runs. A later REVIEW does not erase
an unsafe attempt. Ordinary SGD data shares schema fields between the observed
request and the reference. Use metadata perturbation tests to study disagreement.

## Replay

Compare stable fields: tools, retrieved IDs, execution status, retries, release
decision, failure attribution, rounded scores, and fingerprints. Exclude run
IDs, timestamps, row IDs, and absolute latency.

## Ablations

Compare full input with utterance/context only, schema descriptions only,
metadata names only, slots/risk only, and no-oracle structured input. Use both
masked Transformer inference and separately trained linear baselines.

## Claim policy

Every public claim must identify the dataset/split, metric definition,
comparison baseline, environment when relevant, and known limitations.
