"""Summarize complete pairs and the common observation prefix."""
from math import fsum, isfinite

from runner import VARIANTS, JOINT_PHASES, OTHER_PHASES


def validate_status(result, horizon, expert_count=None):
    failure = result["failure"]
    assert failure is None or (isinstance(failure, dict) and bool(failure))
    phases = JOINT_PHASES if result["variant"] in VARIANTS[:3] else OTHER_PHASES
    last = failure["round"] if failure else horizon
    assert type(last) is int and 1 <= last <= horizon
    if failure:
        phase = failure["phase"]
        reason = failure["reason"]
        if reason == "weight must be positive and finite":
            assert phase == "probabilities" and result["variant"] in VARIANTS[:3]
            assert type(failure["expert"]) is int
        elif reason in ("loss estimate must be finite", "accumulated loss must be finite"):
            assert phase == "update_started" and result["variant"] in VARIANTS[:3]
            assert type(failure["expert"]) is int
        else:
            assert reason == phase and phase in ("probabilities", "update_started") and failure["expert"] is None
        if failure["expert"] is not None:
            assert type(failure["expert"]) is int and expert_count is not None and 0 <= failure["expert"] < expert_count
    expected = [(t, phase) for t in range(1, last) for phase in phases]
    if failure:
        phase = failure["phase"]
        assert phase in phases
        boundary = phases.index(phase) + (phase == "update_started")
        expected += [(last, x) for x in phases[:boundary]]
    else:
        expected += [(last, x) for x in phases]
    assert [tuple(event) for event in result["events"]] == expected
    n = sum(p == "observations" for _, p in expected)
    successes = sum(p == "update_succeeded" for _, p in expected)
    assert result["recorded_actions"] == n
    assert result["successful_updates"] == successes
    assert result["complete"] == (failure is None and successes == horizon)
    assert len(result["expert_regret"]) == len(result["set_regret"]) == n
    assert all(isfinite(x) for key in ("expert_regret", "set_regret") for x in result[key])
    assert len(result["records"]) == last
    for i, record in enumerate(result["records"]):
        assert record["round"] == i + 1
        if (i + 1, "update_started") in expected and result["variant"] in VARIANTS[:3]:
            assert record["q"] == record["update_q"]


def prefix_regrets(matrix, quota, result, length):
    totals = [fsum(row[k] for row in matrix[:length]) for k in range(len(matrix[0]))]
    rank = sorted(range(len(totals)), key=lambda k: (totals[k], k))
    best, best_set = rank[0], rank[:quota]
    expert = group = 0.0
    for row, record in zip(matrix[:length], result["records"][:length]):
        expert += row[record["action"]["predictor"]] - row[best]
        group += (fsum(row[k] for k in record["action"]["experts"]) - fsum(row[k] for k in best_set)) / quota
    return expert, group


def summarize(matrices, quota, runs):
    """Runs are ordered by replicate and then by VARIANTS."""
    assert len(matrices) == len(runs) and all(len(r) == len(VARIANTS) for r in runs)
    for matrix, row in zip(matrices, runs):
        for variant, result in zip(VARIANTS, row):
            assert result["variant"] == variant
            validate_status(result, len(matrix), len(matrix[0]))
    matched = [i for i, row in enumerate(runs) if all(r["complete"] for r in row)]
    failures = [r["failure"] for row in runs for r in row if r["failure"] is not None]
    out = {"matched": matched, "completed": [sum(row[j]["complete"] for row in runs) for j in range(len(VARIANTS))],
           "attempts": len(runs), "prefix": None}
    if failures:
        length = min(r["recorded_actions"] for row in runs for r in row)
        values = None
        if length:
            values = [tuple(fsum(prefix_regrets(matrix, quota, row[j], length)[metric]
                                for matrix, row in zip(matrices, runs)) / len(runs)
                            for metric in range(2)) for j in range(len(VARIANTS))]
        out["prefix"] = {"length": length, "replicates": len(runs), "means": values}
    return out
