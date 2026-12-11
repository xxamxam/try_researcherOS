"""Fixed-horizon hierarchical INF for prediction with grouped observations."""

import argparse
from collections.abc import Callable, Sequence
import json
from math import fsum, isfinite, log, sqrt
from pathlib import Path
from platform import python_version
from random import Random

from fixed_loss import Action, Feedback, FixedLossEnvironment, validate_quota


def _poly_inf_probabilities(
    rewards: Sequence[float], scale: float, power: float, floor: float,
) -> tuple[float, ...]:
    if len(rewards) == 1:
        return (1.0,)

    maximum_reward = max(rewards)
    gaps = tuple(maximum_reward - reward for reward in rewards)
    # At the left endpoint the leading term is 1. At the right endpoint
    # each term is at most 1 / len(rewards), including the exploration floor.
    lower = scale
    upper = scale * (len(rewards) / (1 - len(rewards) * floor)) ** (1 / power)
    while True:
        shift = (lower + upper) / 2
        weights = tuple((scale / (shift + gap)) ** power + floor for gap in gaps)
        total = fsum(weights)
        if abs(total - 1) <= 1e-14 or shift in (lower, upper):
            return tuple(weight / total for weight in weights)
        if total > 1:
            lower = shift
        else:
            upper = shift


def _sample(probabilities: Sequence[float], random: Callable[[], float]) -> tuple[int, float]:
    if len(probabilities) == 1:
        return 0, 1.0

    draw = random()
    left = 0.0
    for index in range(len(probabilities)):
        right = 1.0 if index == len(probabilities) - 1 else fsum(probabilities[:index + 1])
        if draw < right:
            return index, right - left
        left = right
    raise ValueError("The random draw must be less than 1.")


class HINF:
    """Choose one candidate per group and predict with one of those candidates."""

    def __init__(self, expert_count: int, quota: int, horizon: int, *, seed: int):
        validate_quota(expert_count, quota)
        if type(horizon) is not int or horizon < 1:
            raise ValueError("The horizon must be a positive integer.")

        size, remainder = divmod(expert_count, quota)
        groups = []
        start = 0
        for index in range(quota):
            end = start + size + (index < remainder)
            groups.append(tuple(range(start, end)))
            start = end
        self._groups = tuple(groups)
        self._random = Random(seed)
        self._expert_rewards = [0.0] * expert_count
        self._group_rewards = [0.0] * quota
        self._expert_scale = sqrt(5 * horizon)
        self._exploration = tuple(min(0.5, sqrt(3 * len(group) / horizon)) for group in groups)
        self._group_scale = 1.8 * sqrt(horizon * log(quota))
        self._group_power = 3 * log(quota)
        self._pending: tuple[tuple[int, float], ...] | None = None

    @property
    def groups(self) -> tuple[tuple[int, ...], ...]:
        return self._groups

    def _candidate_probabilities(self, group_index: int) -> tuple[float, ...]:
        group = self.groups[group_index]
        return _poly_inf_probabilities(
            [self._expert_rewards[expert] for expert in group],
            self._expert_scale, 2, self._exploration[group_index] / len(group),
        )

    def _group_probabilities(self) -> tuple[float, ...]:
        return _poly_inf_probabilities(self._group_rewards, self._group_scale, self._group_power, 0)

    def choose(self) -> Action:
        if self._pending is not None:
            raise RuntimeError("Observe the current round before choosing again.")

        candidates = []
        for group_index, group in enumerate(self.groups):
            index, probability = _sample(self._candidate_probabilities(group_index), self._random.random)
            candidates.append((group[index], probability))
        predictor_group, _ = _sample(self._group_probabilities(), self._random.random)
        self._pending = tuple(candidates)
        return Action(candidates[predictor_group][0], tuple(expert for expert, _ in candidates))

    def observe(self, feedback: Feedback) -> None:
        pending = self._pending
        if pending is None:
            raise RuntimeError("Choose an action before observing its losses.")
        losses = dict(feedback)
        if (
            len(feedback) != len(pending)
            or any(type(expert) is not int for expert, _ in feedback)
            or losses.keys() != {expert for expert, _ in pending}
        ):
            raise ValueError("Feedback must contain one loss for each selected expert.")
        if any(not 0 <= loss <= 1 for loss in losses.values()):
            raise ValueError("H-INF requires losses in [0, 1].")

        for group_index, (expert, probability) in enumerate(pending):
            reward = 1 - losses[expert]
            self._expert_rewards[expert] += reward / probability
            self._group_rewards[group_index] += reward
        self._pending = None


def run_h_inf(losses: Sequence[Sequence[float]], quota: int, *, seed: int) -> dict:
    """Run the common evaluator and report the additional grouped-set regret."""
    matrix = tuple(tuple(row) for row in losses)
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("The loss matrix must be nonempty and rectangular.")
    if any(not isfinite(loss) or not 0 <= loss <= 1 for row in matrix for loss in row):
        raise ValueError("H-INF requires finite losses in [0, 1].")
    environment = FixedLossEnvironment(matrix, quota)
    learner = HINF(environment.expert_count, quota, len(matrix), seed=seed)
    evaluation = environment.run(learner)

    total_losses = tuple(fsum(column) for column in zip(*matrix))
    best_grouped_set = tuple(
        min(group, key=lambda expert: (total_losses[expert], expert)) for group in learner.groups
    )
    history = []
    grouped_regret = 0.0
    for index, (row, record) in enumerate(zip(matrix, environment.history)):
        observed = fsum(loss for _, loss in record.feedback)
        grouped = fsum(row[expert] for expert in best_grouped_set)
        grouped_regret += (observed - grouped) / quota
        history.append({
            "round": index + 1,
            "experts": record.action.experts,
            "predictor": record.action.predictor,
            "feedback": record.feedback,
            "predictor_regret": evaluation.predictor_regret[index],
            "set_regret": evaluation.set_regret[index],
            "grouped_set_regret": grouped_regret,
        })

    return {
        "algorithm": "H-INF",
        "rng": "random.Random (MT19937)",
        "python_version": python_version(),
        "seed": seed,
        "losses": matrix,
        "expert_count": environment.expert_count,
        "quota": quota,
        "horizon": len(matrix),
        "groups": learner.groups,
        "parameters": {
            "expert_scale": learner._expert_scale,
            "expert_power": 2,
            "exploration": learner._exploration,
            "group_scale": learner._group_scale,
            "group_power": learner._group_power,
        },
        "evaluation": {
            "best_predictor": evaluation.best_predictor,
            "best_set": evaluation.best_set,
            "best_grouped_set": best_grouped_set,
            "predictor_regret": evaluation.predictor_regret,
            "set_regret": evaluation.set_regret,
            "grouped_set_regret": tuple(record["grouped_set_regret"] for record in history),
        },
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H-INF and report all three regrets as JSON.")
    parser.add_argument("matrix", type=Path, help="JSON file with one row of losses in [0, 1] per round")
    parser.add_argument("--quota", type=int, required=True, help="number of observed experts per round")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    args = parser.parse_args()
    try:
        losses = json.loads(args.matrix.read_text(encoding="utf-8"))
        result = run_h_inf(losses, args.quota, seed=args.seed)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
