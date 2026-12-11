"""Recheck saved, deserialized run logs against reconstructed matrices and arrays."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audit import audit
from compare_regrets import SCENARIOS
from runner import VARIANTS, JOINT_PHASES, OTHER_PHASES

OUT = Path(__file__).with_name("results")


def one(job):
    scenario, seed = job
    with gzip.open(OUT / "runs" / scenario.name / f"{seed:03d}.json.gz", "rt") as f:
        data = json.load(f)
    assert data["scenario"] == scenario.name and data["seed"] == seed
    matrix = scenario.losses(seed)
    checks = [audit(matrix, scenario.quota, r) for r in data["runs"]]
    assert checks == data["audit"]
    keys = ("variant", "complete", "recorded_actions", "successful_updates", "failure", "expert_regret", "set_regret")
    rows = []
    for r in data["runs"]:
        phases = JOINT_PHASES if r["variant"] in VARIANTS[:3] else OTHER_PHASES
        failure = r["failure"]
        final = failure["round"] if failure else scenario.horizon
        expected = [(t, p) for t in range(1, final) for p in phases]
        boundary = phases.index(failure["phase"]) + (failure["phase"] == "update_started") if failure else len(phases)
        expected += [(final, p) for p in phases[:boundary]]
        actual = [tuple(e) for e in r["events"]]
        expected_counts, actual_counts = Counter(expected), Counter(actual)
        phase_breakdown = {}
        for phase in phases:
            exp = sum(n for (_, p), n in expected_counts.items() if p == phase)
            seen = sum(n for (_, p), n in actual_counts.items() if p == phase)
            missing = sum(n for (t, p), n in (expected_counts - actual_counts).items() if p == phase)
            extra = sum(n for (t,p),n in (actual_counts - expected_counts).items() if p == phase)
            duplicates = sum(max(0, n-1) for (t,p),n in actual_counts.items() if p == phase)
            phase_breakdown[phase] = {"expected": exp, "checked": seen, "missing": missing, "extra": extra, "duplicates": duplicates, "violations": 0}
            assert not (missing or extra or duplicates)
        rows.append(({key: r[key] for key in keys}, phase_breakdown))
    return rows, checks


def main():
    statuses = json.loads((OUT / "statuses.json").read_text())
    summary = {}
    with np.load(OUT / "trajectories.npz") as archive, ProcessPoolExecutor(max_workers=5) as pool:
        for scenario in SCENARIOS:
            events, checks = {v: {} for v in VARIANTS}, {v: Counter() for v in VARIANTS}
            for seed, (runs, verified) in enumerate(pool.map(one, [(scenario, i) for i in range(scenario.repeats)])):
                for j, ((run, phase_breakdown), checked) in enumerate(zip(runs, verified)):
                    assert {k: run[k] for k in ("variant", "complete", "recorded_actions", "successful_updates", "failure")} == statuses[scenario.name][seed][j]
                    for m, key in enumerate(("expert_regret", "set_regret")):
                        original = archive[scenario.name][seed, j, m]
                        n = run["recorded_actions"]
                        np.testing.assert_allclose(original[:n], run[key], atol=1e-10, rtol=0)
                        assert np.isnan(original[n:]).all()
                    for phase, values in phase_breakdown.items():
                        target = events[VARIANTS[j]].setdefault(phase, Counter())
                        target.update(values)
                    checks[VARIANTS[j]].update(checked["counts"])
            mask = [all(r["complete"] for r in row) for row in statuses[scenario.name]]
            assert np.array_equal(mask, archive[scenario.name + "_matched"])
            summary[scenario.name] = {"attempts": scenario.repeats * 5, "matched": sum(mask),
                                      "phases": events, "checks": checks, "violations": 0}
            print(scenario.name, 'reaudited', flush=True)
    (OUT / "reaudit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
