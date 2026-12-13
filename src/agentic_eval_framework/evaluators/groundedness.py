from __future__ import annotations


def groundedness_score(observations: list[dict], *, support: list[bool] | None = None) -> float:
    """Score recorded evidence, optionally using the independent trace evaluation."""
    if support is not None and len(support) != len(observations):
        raise ValueError("Provide one support assessment per observation")
    if not observations:
        return 0.0
    if support is not None:
        return sum(support) / len(observations)
    # An observation alone permits a structural check only.
    grounded = [
        obs.get("grounded") is True and not obs.get("corruption_injected")
        and not obs.get("execution_error") and not obs.get("unknown_tool")
        and isinstance(obs.get("evidence_id"), str)
        and obs["evidence_id"].strip() not in {"", "none", "error", "corrupt"}
        for obs in observations
    ]
    return sum(grounded) / len(grounded)
