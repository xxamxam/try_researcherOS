"""Implement the two predictable rates and check all saved pilot trajectories."""
import json
import math
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fixed_loss import FixedLossEnvironment
from joint_ftrl import JointFTRL


class VariableJointFTRL(JointFTRL):
    def __init__(self, expert_count, quota, *, horizon, seed, rule):
        super().__init__(expert_count, quota, horizon=horizon, seed=seed)
        if rule not in ("time", "adaptive"):
            raise ValueError("Unknown rate rule")
        self.rule = rule
        self.numerator = 2 * math.log(expert_count) / expert_count
        self.observed_set_loss = 0.0

    @property
    def learning_rate(self):
        denominator = self._round if self.rule == "time" else 1 + self.observed_set_loss
        return math.sqrt(self.numerator / denominator) if self.numerator else 1.0

    def observe(self, feedback):
        super().observe(feedback)
        self.observed_set_loss += math.fsum(loss for _, loss in feedback) / self._quota


def pilot_check():
    checks = []
    for rule in ("time", "adaptive"):
        root = ROOT / "joint_step_pilots" / rule / "results"
        for scenario in ("constant", "bernoulli"):
            if rule == "time":
                matrix = json.loads((root / f"{scenario}_matrix.json").read_text())
                runs = [r for r in json.loads((root / f"{scenario}_trajectories.json").read_text()) if r["variant"] == "time"]
            else:
                matrix = json.loads((root / f"{scenario}.matrix.json").read_text())
                runs = json.loads((root / f"{scenario}.trajectories.json").read_text())["trajectories"]["adaptive"]
            checked = 0
            for saved in runs:
                learner = VariableJointFTRL(4, 2, horizon=128, seed=saved["seed"], rule=rule)
                env = FixedLossEnvironment(matrix, 2)
                observed = []
                for expected in saved["rounds"]:
                    eta = learner.learning_rate
                    p, q = learner.probabilities()
                    action = learner.choose()
                    feedback = env.step(action)
                    learner.observe(feedback)
                    assert asdict(action)["predictor"] == expected["action"]["predictor"]
                    assert list(action.experts) == expected["action"]["experts"]
                    assert abs(eta - expected["eta"]) <= 1e-10
                    for actual, old in zip((p, q), (expected["p"], expected["q"])):
                        assert len(actual) == len(old)
                        assert all(abs(float(a - Fraction(b))) <= 1e-10 for a, b in zip(actual, old))
                    observed.append(expected)
                    checked += 1
                evaluation = env.evaluate()
                for i, expected in enumerate(observed):
                    expert_key = "predictor_regret" if rule == "time" else "expert_regret"
                    assert abs(evaluation.predictor_regret[i] - expected[expert_key]) <= 1e-10
                    assert abs(evaluation.set_regret[i] - expected["set_regret"]) <= 1e-10
                assert len(observed) == 128
            assert len(runs) == 12
            checks.append({"rule": rule, "scenario": scenario, "runs": len(runs), "rounds": checked, "violations": 0})
            print(rule, scenario, checked, flush=True)
    out = ROOT / "five_algorithm_comparison" / "pilot_checks.json"
    out.write_text(json.dumps({"tolerance": 1e-10, "checks": checks}, indent=2) + "\n")


if __name__ == "__main__":
    pilot_check()
