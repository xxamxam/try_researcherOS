"""LimitedAdvice, Algorithm 1 of Seldin et al. (ICML 2014)."""

import argparse
from dataclasses import asdict
import json
from math import exp, fsum, log, sqrt
from pathlib import Path
from platform import python_version
from random import Random

from fixed_loss import Action, Feedback, FixedLossEnvironment, validate_quota


class LimitedAdvice:
    """Fixed-quota baseline for losses in [0, 1], with the Theorem 1 schedule."""

    def __init__(self, expert_count: int, quota: int, *, seed: int):
        validate_quota(expert_count, quota)
        self._experts = range(expert_count)
        self._quota = quota
        self._random = Random(seed)
        self._estimated_losses = [0.0] * expert_count
        self._learning_rate_scale = sqrt(quota * log(expert_count) / expert_count)
        self._round = 1
        self._pending_inclusion: dict[int, float] | None = None

    def predictor_probabilities(self) -> tuple[float, ...]:
        rate = self._learning_rate_scale / sqrt(self._round)
        minimum_loss = min(self._estimated_losses)
        weights = [exp(-rate * (loss - minimum_loss)) for loss in self._estimated_losses]
        total_weight = fsum(weights)
        return tuple(weight / total_weight for weight in weights)

    def choose(self) -> Action:
        if self._pending_inclusion is not None:
            raise RuntimeError("Observe the current round before choosing again.")

        probabilities = self.predictor_probabilities()
        predictor, = self._random.choices(self._experts, weights=probabilities)
        remaining = [expert for expert in self._experts if expert != predictor]
        additional = self._random.sample(remaining, self._quota - 1)
        experts = tuple(sorted((predictor, *additional)))

        # An expert is observed as the predictor or as one of the additional draws.
        extra_probability = (self._quota - 1) / len(remaining) if remaining else 0.0
        self._pending_inclusion = {
            expert: probabilities[expert] + (1 - probabilities[expert]) * extra_probability
            for expert in experts
        }
        return Action(predictor, experts)

    def observe(self, feedback: Feedback) -> None:
        inclusion = self._pending_inclusion
        if inclusion is None:
            raise RuntimeError("Choose an action before observing its losses.")
        losses = dict(feedback)
        if len(feedback) != len(inclusion) or losses.keys() != inclusion.keys():
            raise ValueError("Feedback must contain one loss for each selected expert.")
        if any(not 0 <= loss <= 1 for loss in losses.values()):
            raise ValueError("LimitedAdvice requires losses in [0, 1].")

        for expert, loss in losses.items():
            self._estimated_losses[expert] += loss / inclusion[expert]
        self._pending_inclusion = None
        self._round += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LimitedAdvice and report both regrets as JSON.")
    parser.add_argument("matrix", type=Path, help="JSON file with one row of losses in [0, 1] per round")
    parser.add_argument("--quota", type=int, required=True, help="number of observed experts per round")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    args = parser.parse_args()

    try:
        losses = json.loads(args.matrix.read_text(encoding="utf-8"))
        environment = FixedLossEnvironment(losses, args.quota)
        if any(not 0 <= loss <= 1 for row in losses for loss in row):
            raise ValueError("LimitedAdvice requires losses in [0, 1].")
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))

    learner = LimitedAdvice(environment.expert_count, environment.quota, seed=args.seed)
    evaluation = environment.run(learner)
    print(json.dumps({
        "algorithm": "LimitedAdvice",
        "learning_rate": "sqrt(M * log(K) / (t * K))",
        "rng": "random.Random (MT19937)",
        "python_version": python_version(),
        "losses": losses,
        "quota": args.quota,
        "seed": args.seed,
        "history": [asdict(record) for record in environment.history],
        "evaluation": asdict(evaluation),
    }, indent=2))


if __name__ == "__main__":
    main()
