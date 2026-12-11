"""Joint entropic FTRL with fixed step and exact dependent rounding."""

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from fractions import Fraction
import json
from math import exp, isfinite, log, sqrt
from pathlib import Path
from platform import python_version
from random import Random

from fixed_loss import Action, Feedback, FixedLossEnvironment, validate_quota
from limited_advice import LimitedAdvice


ExactVector = tuple[Fraction, ...]
Number = int | float | Fraction


def marginals(
    weights: Sequence[Number], quota: int, *, round_number: int = 1,
) -> tuple[ExactVector, ExactVector]:
    """Return predictor probabilities p and inclusion probabilities q, with x = q / M."""
    validate_quota(len(weights), quota)
    for expert, weight in enumerate(weights):
        if weight <= 0 or (isinstance(weight, float) and not isfinite(weight)):
            raise ValueError(f"Round {round_number}, expert {expert}: weight must be positive and finite.")
    exact = tuple(Fraction(weight) for weight in weights)
    total = sum(exact)
    p = tuple(weight / total for weight in exact)
    if quota == len(exact):
        return p, (Fraction(1),) * quota

    ranked = sorted(range(len(exact)), key=lambda expert: (-exact[expert], expert))
    remaining = total
    for upper_count, expert in enumerate(ranked[:quota]):
        scale = (quota - upper_count) / remaining
        if scale * exact[expert] <= 1:
            return p, tuple(min(Fraction(1), scale * weight) for weight in exact)
        remaining -= exact[expert]
    raise RuntimeError("Positive weights must have a feasible capped solution.")


def _fractional_cycle(matrix: list[list[Fraction]]) -> list[tuple[int, int]]:
    """Find a cycle in the bipartite graph of fractional cells by ordered DFS."""
    row_count = len(matrix)
    neighbors: list[list[int]] = [[] for _ in range(row_count + 3)]
    for row, entries in enumerate(matrix):
        for column, value in enumerate(entries):
            if 0 < value < 1:
                neighbors[row].append(row_count + column)
                neighbors[row_count + column].append(row)
    start = next((vertex for vertex, adjacent in enumerate(neighbors) if adjacent), None)
    if start is None:
        return []

    path = [start]
    position = {start: 0}
    stack: list[Iterator[int]] = [iter(neighbors[start])]
    visited = {start}
    while stack:
        other = next(stack[-1], None)
        if other is None:
            del position[path.pop()]
            stack.pop()
            continue
        if len(path) > 1 and other == path[-2]:
            continue
        if other in position:
            vertices = path[position[other]:]
            edges = [
                (min(a, b), max(a, b) - row_count)
                for a, b in zip(vertices, vertices[1:] + vertices[:1])
            ]
            start_edge = edges.index(min(edges))
            return edges[start_edge:] + edges[:start_edge]
        if other not in visited:
            visited.add(other)
            position[other] = len(path)
            path.append(other)
            stack.append(iter(neighbors[other]))
    raise RuntimeError("Fractional rows and columns with integer sums must contain a cycle.")


def sample_joint(
    p: Sequence[Number], q: Sequence[Number], quota: int, rng: Random, *, round_number: int = 1,
) -> Action:
    """Sample one predictor and a fixed-size set with the specified exact marginals."""
    try:
        validate_quota(len(p), quota)
    except ValueError as error:
        raise ValueError(f"Round {round_number}: {error}") from error
    if len(q) != len(p):
        raise ValueError(f"Round {round_number}: p and q must have the same length.")
    matrix: list[list[Fraction]] = []
    for expert, (predictor, inclusion) in enumerate(zip(p, q)):
        if not (0 <= predictor <= 1 and 0 <= inclusion <= 1):
            raise ValueError(f"Round {round_number}, expert {expert}: probabilities must lie in [0, 1].")
        if predictor > inclusion:
            raise ValueError(f"Round {round_number}, expert {expert}: incompatible probabilities p > q.")
        predictor, inclusion = Fraction(predictor), Fraction(inclusion)
        matrix.append([predictor, inclusion - predictor, 1 - inclusion])
    if sum(row[0] for row in matrix) != 1 or sum(row[0] + row[1] for row in matrix) != quota:
        raise ValueError(f"Round {round_number}: p must sum to 1 and q to the quota.")

    while (cycle := _fractional_cycle(matrix)):
        plus, minus = cycle[::2], cycle[1::2]
        forward = min(
            min(1 - matrix[row][column] for row, column in plus),
            min(matrix[row][column] for row, column in minus),
        )
        backward = min(
            min(matrix[row][column] for row, column in plus),
            min(1 - matrix[row][column] for row, column in minus),
        )
        threshold = backward / (forward + backward)
        shift = forward if rng.randrange(threshold.denominator) < threshold.numerator else -backward
        for row, column in plus:
            matrix[row][column] += shift
        for row, column in minus:
            matrix[row][column] -= shift

    predictor, = (expert for expert, row in enumerate(matrix) if row[0] == 1)
    experts = tuple(expert for expert, row in enumerate(matrix) if row[0] + row[1] == 1)
    return Action(predictor, experts)


def update_losses(
    previous: tuple[float, ...], feedback: Feedback, q: Sequence[Number], round_number: int,
) -> tuple[float, ...]:
    """Compute the next loss vector using only observed losses and their inclusions."""
    updated = list(previous)
    for expert, loss in feedback:
        if q[expert] == 0:
            raise ValueError(f"Round {round_number}, expert {expert}: observed with zero inclusion probability.")
        try:
            updated[expert] += float(Fraction(loss) / Fraction(q[expert]))
        except OverflowError as error:
            raise ValueError(f"Round {round_number}, expert {expert}: loss estimate must be finite.") from error
        if not isfinite(updated[expert]):
            raise ValueError(f"Round {round_number}, expert {expert}: accumulated loss must be finite.")
    return tuple(updated)


class _EntropicJointFTRL:
    """Shared entropic probabilities, sampling, and loss estimation."""

    def __init__(self, expert_count: int, quota: int, *, horizon: int | None, seed: int):
        validate_quota(expert_count, quota)
        self._quota = quota
        self._horizon = horizon
        self._random = Random(seed)
        self._estimated_losses = (0.0,) * expert_count
        self._round = 1
        self._pending: tuple[Action, ExactVector] | None = None

    @property
    def estimated_losses(self) -> tuple[float, ...]:
        return self._estimated_losses

    def probabilities(self) -> tuple[ExactVector, ExactVector]:
        minimum = min(self._estimated_losses)
        rate = self.learning_rate
        weights = [exp(-rate * (loss - minimum)) for loss in self._estimated_losses]
        return marginals(weights, self._quota, round_number=self._round)

    def choose(self) -> Action:
        if self._pending is not None:
            raise RuntimeError("Observe the current round before choosing again.")
        if self._horizon is not None and self._round > self._horizon:
            raise RuntimeError("The learner has no remaining rounds.")
        p, q = self.probabilities()
        action = sample_joint(p, q, self._quota, self._random, round_number=self._round)
        self._pending = action, q
        return action

    def observe(self, feedback: Feedback) -> None:
        if self._pending is None:
            raise RuntimeError("Choose an action before observing its losses.")
        action, q = self._pending
        losses = dict(feedback)
        if len(feedback) != len(action.experts) or losses.keys() != set(action.experts):
            raise ValueError(f"Round {self._round}: feedback must contain one loss per selected expert.")
        if any(not 0 <= loss <= 1 for loss in losses.values()):
            raise ValueError(f"Round {self._round}: Joint FTRL requires losses in [0, 1].")
        self._estimated_losses = update_losses(self._estimated_losses, feedback, q, self._round)
        self._pending = None
        self._round += 1


class JointFTRL(_EntropicJointFTRL):
    """The original fixed-horizon control."""

    def __init__(self, expert_count: int, quota: int, *, horizon: int, seed: int):
        validate_quota(expert_count, quota)
        if type(horizon) is not int or horizon < 1:
            raise ValueError("The horizon must be a positive integer.")
        super().__init__(expert_count, quota, horizon=horizon, seed=seed)
        self._learning_rate = sqrt(2 * log(expert_count) / (expert_count * horizon)) if expert_count > 1 else 1.0
        if self._learning_rate <= 0:
            raise ValueError("The fixed learning rate must be positive.")

    @property
    def learning_rate(self) -> float:
        return self._learning_rate


class TimeJointFTRL(_EntropicJointFTRL):
    """Use the current round and number of experts to set the shared step."""

    def __init__(self, expert_count: int, quota: int, *, seed: int):
        super().__init__(expert_count, quota, horizon=None, seed=seed)
        self._rate_factor = 2 * log(expert_count) if expert_count > 1 else 0.0

    @property
    def learning_rate(self) -> float:
        count = len(self.estimated_losses)
        return sqrt(self._rate_factor / (count * self._round)) if count > 1 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Joint FTRL and report both regrets as JSON.")
    parser.add_argument("matrix", type=Path, help="JSON loss matrix, with losses in [0, 1]")
    parser.add_argument("--quota", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", action="store_true", help="also evaluate LimitedAdvice on the same input")
    args = parser.parse_args()
    try:
        losses = json.loads(args.matrix.read_text(encoding="utf-8"))
        environment = FixedLossEnvironment(losses, args.quota)
        if any(not 0 <= loss <= 1 for row in losses for loss in row):
            raise ValueError("Joint FTRL requires losses in [0, 1].")
        learner = JointFTRL(environment.expert_count, args.quota, horizon=len(losses), seed=args.seed)
        evaluation = environment.run(learner)
        runs = {
            "JointFTRL": {
                "learning_rate": learner.learning_rate,
                "history": [asdict(record) for record in environment.history],
                "evaluation": asdict(evaluation),
            }
        }
        if args.compare:
            baseline = FixedLossEnvironment(losses, args.quota)
            evaluation = baseline.run(LimitedAdvice(baseline.expert_count, args.quota, seed=args.seed))
            runs["LimitedAdvice"] = {
                "learning_rate": "sqrt(M * log(K) / (t * K))",
                "history": [asdict(record) for record in baseline.history],
                "evaluation": asdict(evaluation),
            }
    except (OSError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps({
        "rng": "random.Random (MT19937)",
        "python_version": python_version(),
        "losses": losses,
        "quota": args.quota,
        "seed": args.seed,
        "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
