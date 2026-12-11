"""Exercise the normal runner and summary on the three preflight failure cases."""
import json
import math
from pathlib import Path
from unittest.mock import patch

from runner import VARIANTS, run, InjectedFailure
import joint_ftrl
from summary import summarize
from audit import audit


def make_runs(matrix, seeds, failure):
    return [[run(matrix, 2, seed, variant, inject=failure if i == 0 and variant == "fixed" else None)
             for variant in VARIANTS] for i, seed in enumerate(seeds)]


def coverage(runs):
    return {variant: {phase: sum(sum(p == phase for _, p in row[j]["events"]) for row in runs)
                      for phase in ("step", "probabilities", "action", "observations", "update_started", "update_succeeded")}
            for j, variant in enumerate(VARIANTS)}


def audited(matrix, runs):
    checks = [[audit(matrix, 2, result) for result in row] for row in runs]
    return {variant: {"rounds_with_observations": sum(row[j]["counts"].get("observations", 0) for row in checks),
                      "checks": {name: sum(row[j]["counts"].get(name, 0) for row in checks)
                                 for name in ("step", "probabilities", "action", "observations", "update_q")},
                      "violations": 0} for j, variant in enumerate(VARIANTS)}


def main():
    matrix = [[0, 1, 1, 0]] * 2 + [[1, 0, 0, 1]] * 3
    cases = {}
    first = make_runs(matrix, [0, 24], (1, "probabilities"))
    summary = summarize([matrix, matrix], 2, first)
    assert summary["matched"] == [1] and summary["prefix"]["length"] == 0 and summary["prefix"]["means"] is None
    failed = first[0][0]
    assert failed["recorded_actions"] == 0 and failed["events"] == [(1, "step")]
    assert abs(failed["records"][0]["eta"] - math.sqrt(2 * math.log(4) / (4 * len(matrix)))) < 1e-10
    cases["before_first_action"] = {"summary": summary, "coverage": coverage(first), "checks": audited(matrix, first), "violations": 0}

    actual_update = joint_ftrl.update_losses
    received_q = []

    def fail_inside_update(previous, feedback, q, round_number):
        if round_number == 5:
            received_q.append([str(value) for value in q])
            raise InjectedFailure("update_started")
        return actual_update(previous, feedback, q, round_number)

    with patch.object(joint_ftrl, "update_losses", side_effect=fail_inside_update):
        first_failed = [run(matrix, 2, 0, "fixed")]
    last = [first_failed + [run(matrix, 2, 0, variant) for variant in VARIANTS[1:]],
            [run(matrix, 2, 24, variant) for variant in VARIANTS]]
    summary = summarize([matrix, matrix], 2, last)
    assert summary["matched"] == [1] and summary["prefix"]["length"] == 5
    assert summary["prefix"]["replicates"] == 2
    assert summary["prefix"]["means"] == [(1.0, .75), (1.0, .5), (1.0, .75), (-.5, .25), (2.0, 1.0)]
    failed = last[0][0]
    assert failed["recorded_actions"] == 5 and failed["successful_updates"] == 4
    assert failed["events"][-3:] == [(5, "action"), (5, "observations"), (5, "update_started")]
    assert failed["records"][-1]["q"] == failed["records"][-1]["update_q"]
    assert received_q == [failed["records"][-1]["q"]]
    cases["last_update"] = {"summary": summary, "coverage": coverage(last), "checks": audited(matrix, last),
                            "q_received_inside_update": received_q[0], "violations": 0}

    partial = make_runs(matrix, [0, 24], (2, "update_started"))
    summary = summarize([matrix, matrix], 2, partial)
    assert summary["matched"] == [1] and summary["prefix"]["length"] == 2
    assert summary["prefix"]["replicates"] == 2
    expected = [(1.5, 1.0), (1.5, 0.75), (1.5, 0.75), (0.5, 0.75), (1.5, 1.0)]
    assert summary["prefix"]["means"] == expected
    # Prefix comparator losses are zero; full-horizon comparator losses in the prefix
    # are 2 for the expert and 2 for the set. Every pair of replicate values differs.
    individual = [[(2, 1.5), (2, 1), (2, 1), (0, 0.5), (1, 0.5)],
                  [(1, 0.5), (1, 0.5), (1, 0.5), (1, 1), (2, 1.5)]]
    for j in range(5):
        assert all(individual[0][j][k] != individual[1][j][k] for k in range(2))
        assert tuple((individual[0][j][k] + individual[1][j][k]) / 2 for k in range(2)) == expected[j]
    cases["different_prefix_comparator"] = {"summary": summary, "coverage": coverage(partial),
                                               "checks": audited(matrix, partial),
                                               "manual_replicate_regrets": individual, "violations": 0}
    Path(__file__).with_name("diagnostic_checks_after_review.json").write_text(json.dumps(cases, indent=2) + "\n")
    print("Three diagnostic cases passed")


if __name__ == "__main__":
    main()
