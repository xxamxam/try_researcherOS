"""Compare instrumented original variants with the archived complete trajectories."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare_regrets import SCENARIOS
from runner import run

ARCHIVE = ROOT.parent / "tree/try_researcherOS/koi-structure/reports/Joint_FTRL_с_фиксированным_шагом/assets/three_algorithm_comparison"
VARIANTS = ("fixed", "limited", "hinf")


def one(job):
    scenario, seed = job
    matrix = scenario.losses(seed)
    results = [run(matrix, scenario.quota, seed, variant) for variant in VARIANTS]
    rows = np.full((3, 2, scenario.horizon), np.nan)
    for i, result in enumerate(results):
        n = result["recorded_actions"]
        rows[i, 0, :n] = result["expert_regret"]
        rows[i, 1, :n] = result["set_regret"]
    return rows, [(r["complete"], r["recorded_actions"], r["failure"]) for r in results]


def main():
    checks = []
    with np.load(ARCHIVE / "trajectories.npz") as saved, ProcessPoolExecutor(max_workers=5) as pool:
        for scenario in SCENARIOS:
            output = list(pool.map(one, [(scenario, seed) for seed in range(scenario.repeats)]))
            actual = np.stack([x[0] for x in output])
            expected = saved[scenario.name]
            assert np.array_equal(np.isnan(actual), np.isnan(expected)), scenario.name
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=True)
            status = [x[1] for x in output]
            matched = np.array([all(item[0] for item in row) for row in status])
            assert np.array_equal(matched, saved[scenario.name + "_matched"])
            failures = [{"seed": i, "variant": VARIANTS[j], **entry[2]}
                        for i, row in enumerate(status) for j, entry in enumerate(row) if entry[2]]
            for i, row in enumerate(status):
                for j, entry in enumerate(row):
                    assert entry[1] == int(np.isfinite(expected[i, j, 0]).sum())
                    assert entry[0] == (entry[1] == scenario.horizon and entry[2] is None)
            if scenario.name == "stationary_m4":
                assert len(failures) == 1 and failures[0]["seed"] == 94
                assert failures[0]["round"] == 420 and failures[0]["phase"] == "probabilities"
                assert status[94][0][1] == 419
                archived = json.loads((ARCHIVE / "failures.json").read_text())
                assert archived == [{"scenario": scenario.name, "algorithm": "Joint FTRL", "learner_seed": 94,
                                     "round": 420, "expert": failures[0]["expert"],
                                     "cause": failures[0]["reason"], "recorded_actions": 419}]
            else:
                assert not failures
            checks.append({"scenario": scenario.name, "attempts": len(status) * 3,
                           "rounds": int(np.isfinite(actual[:, :, 0]).sum()),
                           "matched": int(matched.sum()), "failures": failures, "violations": 0})
            print(scenario.name, checks[-1], flush=True)
            (ROOT / "five_algorithm_comparison/baseline_checks.partial.json").write_text(json.dumps(checks, indent=2) + "\n")
    (ROOT / "five_algorithm_comparison/baseline_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
