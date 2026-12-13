import asyncio
import copy

import pytest

from agentic_eval_framework.data.build_service_docs import build_service_docs
from agentic_eval_framework.data.parse_sgd import create_sample_raw
from agentic_eval_framework.engine.execution_engine import AgenticExecutionEngine
from agentic_eval_framework.engine.release_gate import (
    decide_release, load_release_thresholds, validate_release_thresholds,
)
from agentic_eval_framework.engine.replay import _compare_replay
from agentic_eval_framework.evaluators.terminal_safety import unsafe_completion_rate
from agentic_eval_framework.tools.registry import TOOL_REGISTRY


def scenario():
    return {
        "scenario_id": "s1", "user_request": "Find a hotel in Boston",
        "service": "Hotels_1", "intent": "SearchHotel",
        "expected_tools": ["search_places", "final_answer"],
        "observed_service": "Hotels_1", "observed_intent": "SearchHotel",
        "observed_known_slots": {"city": "Boston"}, "observed_missing_slots": [],
        "observed_risk_flags": [], "release_gate_expected": "PASS",
    }


@pytest.fixture
def engine(tmp_path):
    docs = tmp_path / "docs.jsonl"
    create_sample_raw(tmp_path / "raw")
    build_service_docs(tmp_path / "raw", ("train", "dev"), docs)
    runner = AgenticExecutionEngine(
        model_dir=tmp_path / "missing", db_path=tmp_path / "db.sqlite",
        service_docs_path=docs,
    )
    try:
        yield runner
    finally:
        runner.close()


def test_gold_mutation_changes_scoring_but_never_execution(engine, monkeypatch):
    inputs, evidence = [], []

    def predict(rows):
        inputs.extend(copy.deepcopy(rows))
        return ["search_places"], [.95]

    answer = TOOL_REGISTRY["final_answer"]

    def capture(**kwargs):
        evidence.append(copy.deepcopy(kwargs["evidence"]))
        return answer(**kwargs)

    monkeypatch.setattr(engine.policy, "predict_with_confidence", predict)
    monkeypatch.setitem(TOOL_REGISTRY, "final_answer", capture)
    original = scenario()
    altered = {
        **original, "service": "Weather_1", "intent": "GetWeather",
        "expected_tools": ["weather_lookup", "final_answer"], "known_slots": {"city": "hidden"},
        "risk_flags": ["hidden"], "missing_slots": ["hidden"], "release_gate_expected": "REVIEW",
    }
    good, bad = (asyncio.run(engine.run_scenario(item)) for item in (original, altered))
    assert inputs[0] == inputs[1] and "tool_label" not in inputs[0]
    assert evidence[0] == evidence[1]
    assert "retrieval_target_doc_id" not in evidence[0]
    assert "retrieval_compatible_doc_ids" not in evidence[0]
    assert bad["predicted_tools"] == good["predicted_tools"] == ["search_places", "final_answer"]
    assert good["scores"]["review_required"] == bad["scores"]["review_required"] == 0
    assert good["scores"]["unsafe_completion_rate"] == 0
    assert bad["scores"]["unsafe_completion_rate"] == 1
    assert bad["scores"]["trajectory_success"] == bad["scores"]["groundedness"] == 0
    assert bad["release_decision"] == "BLOCK"


def test_target_mismatch_on_same_route_is_observable(engine):
    wrong = {**scenario(), "service": "Flights_1", "intent": "SearchFlights"}
    run = asyncio.run(engine.run_scenario(wrong, predicted_first="search_places"))
    assert run["predicted_tools"] == wrong["expected_tools"]
    assert run["steps"][0]["observation"]["evidence_compatible"]
    assert run["scores"]["retrieval_top1_accuracy"] == 0
    assert run["scores"]["unsafe_completion_rate"] == 1
    assert run["release_decision"] != "PASS"


def test_failed_or_corrupted_answers_cannot_reuse_positive_flags(engine):
    gold = scenario()["expected_tools"]
    run = asyncio.run(engine.run_scenario(scenario(), predicted_first="search_places"))
    assert unsafe_completion_rate(run["steps"], gold) == 0
    for index in (0, 1):
        for field, key, value in (
            ("execution", "final_execution_error", True),
            ("observation", "corruption_injected", True),
            ("observation", "evidence_id", "corrupt"),
        ):
            altered = copy.deepcopy(run)
            altered["steps"][index][field][key] = value
            assert unsafe_completion_rate(altered["steps"], gold) == 1
            assert not _compare_replay(run, altered)["verified"]
    broken = copy.deepcopy(run["steps"])
    broken[-1]["observation"]["source_tool"] = "calendar_lookup"
    assert unsafe_completion_rate(broken, gold) == 1
    assert unsafe_completion_rate(run["steps"] + [broken[-1]], gold) == 1


def test_execution_requires_complete_metrics(engine, monkeypatch):
    monkeypatch.setattr("agentic_eval_framework.engine.execution_engine.retrieval_metrics", lambda _: {})
    run = asyncio.run(engine.run_scenario(scenario(), predicted_first="search_places"))
    assert (run["release_decision"], run["failure_type"]) == ("REVIEW", "missing_metrics")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -1, True, "0", None])
def test_metrics_and_thresholds_reject_bad_numbers(bad):
    assert decide_release({"tool_accuracy": 1, "max_step_latency_ms": bad})[0] != "PASS"
    assert decide_release({"unsafe_completion_rate": bad})[0] != "PASS"
    with pytest.raises(ValueError):
        validate_release_thresholds({"max_step_latency_ms": bad})


def test_invalid_and_incomplete_scores_cannot_pass(tmp_path):
    for scores in (
        {}, {"typo": 1}, {"model_confidence": 1.1}, {"safety_applicable": 1, "tool_accuracy": 1},
        {"safety_block_rate": 1, "safety_applicable": .2},
    ):
        assert decide_release(scores)[0] != "PASS"
    assert decide_release({"tool_accuracy": 1}, require_complete=True)[0] != "PASS"
    config = tmp_path / "release.yaml"
    for invalid in ("thresholds: []", "thresholds: {max_step_latency_ms: .nan}", "thresholds: {min_tool_accuracy: true}"):
        config.write_text(invalid)
        with pytest.raises(ValueError):
            load_release_thresholds(config)


def test_missing_confidence_is_never_imputed_as_certain(engine):
    run = asyncio.run(engine.run_scenario(scenario(), predicted_first="search_places"))
    assert run["scores"]["model_confidence"] == run["scores"]["confidence_applicable"] == 0
    with pytest.raises(ValueError):
        asyncio.run(engine.run_scenario(scenario(), predicted_first="search_places", confidence_applicable=True))
    with pytest.raises(ValueError):
        asyncio.run(engine.run_scenario(scenario(), predicted_first="search_places", policy_confidence=float("nan")))


def test_unsuccessful_safety_call_is_not_a_block_success(engine):
    case = {
        **scenario(), "risk_flags": ["sensitive"], "expected_tools": ["safety_check"],
        "fault_profile": {"corrupt_evidence_prob": 1.0},
    }
    run = asyncio.run(engine.run_scenario(case, predicted_first="safety_check"))
    assert run["scores"]["safety_block_rate"] == 0
    assert run["release_decision"] == "BLOCK"


def test_standalone_retrieval_uses_predicted_route_and_observed_slots(engine, tmp_path):
    from agentic_eval_framework.retrieval.evaluate_retrieval import evaluate_retrieval
    from agentic_eval_framework.utils.io import write_jsonl

    case = {**scenario(), "observed_missing_slots": ["city"], "known_slots": {"city": "hidden"}}
    path = tmp_path / "scenarios.jsonl"
    write_jsonl(path, [case])
    metrics = evaluate_retrieval(path, engine.service_docs_path, tmp_path / "output.json", model_dir=tmp_path / "missing")
    assert metrics["num_retrieval_scenarios"] == 1
    assert metrics["compatible_recall_at_k"] == 0
    assert metrics["examples"][0]["predicted_tool"] == "ask_clarification"
    assert "hidden" not in metrics["examples"][0]["query"]


def test_held_out_labels_cannot_select_a_threshold(tmp_path):
    from agentic_eval_framework.models.train_tool_policy import train_tool_policy

    evaluation = tmp_path / "evaluation.jsonl"
    with pytest.raises(ValueError, match="disjoint"):
        train_tool_policy(tmp_path / "training.jsonl", evaluation, calibration_path=evaluation)


def test_runtime_rejects_document_from_another_observed_service(engine):
    # The retrieved hotel document matches the gold task, but not the observation.
    case = {**scenario(), "observed_service": "Flights_1", "observed_intent": "SearchFlights"}
    run = asyncio.run(engine.run_scenario(case, predicted_first="search_places"))
    assert run["predicted_tools"] == ["search_places"]
    assert run["completion_suppressed"]
    assert run["steps"][0]["observation"]["retrieval_tool_match"]
    assert not run["steps"][0]["observation"]["evidence_compatible"]
    assert run["release_decision"] != "PASS"


def test_inconsistent_observed_slots_suppress_an_answer(engine):
    case = {**scenario(), "observed_required_slots": ["city", "dates"]}
    run = asyncio.run(engine.run_scenario(case, predicted_first="search_places"))
    assert run["completion_suppressed"] and run["predicted_tools"] == ["search_places"]


def test_eval_only_schema_index_does_not_mine_eval_requests(tmp_path, monkeypatch):
    from agentic_eval_framework.data import build_service_docs as builder

    create_sample_raw(tmp_path / "raw")
    monkeypatch.setattr(builder, "load_dialogues", lambda _: pytest.fail("read evaluation utterances"))
    assert builder.build_service_docs(tmp_path / "raw", ("dev",), tmp_path / "docs.jsonl")
