"""Fixed-loss evaluation for prediction with limited observations."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Protocol


Feedback = tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Action:
    predictor: int
    experts: tuple[int, ...]


@dataclass(frozen=True)
class Round:
    action: Action
    feedback: Feedback


@dataclass(frozen=True)
class Evaluation:
    best_predictor: int
    best_set: tuple[int, ...]
    predictor_regret: tuple[float, ...]
    set_regret: tuple[float, ...]


class Learner(Protocol):
    def choose(self) -> Action: ...

    def observe(self, feedback: Feedback) -> None: ...


def validate_quota(expert_count: int, quota: int) -> None:
    if type(expert_count) is not int or type(quota) is not int or not 1 <= quota <= expert_count:
        raise ValueError("The quota must be an integer between 1 and the number of experts.")


class FixedLossEnvironment:
    """Expose only selected losses to a learner using zero-based expert indices."""

    def __init__(self, losses: Sequence[Sequence[float]], quota: int):
        self._losses = tuple(tuple(row) for row in losses)
        if not self._losses or not self._losses[0]:
            raise ValueError("The loss matrix must have at least one row and one column.")

        self.expert_count = len(self._losses[0])
        if any(len(row) != self.expert_count for row in self._losses):
            raise ValueError("All rows of the loss matrix must have the same length.")
        if any(not isfinite(loss) for row in self._losses for loss in row):
            raise ValueError("Losses must be finite.")
        validate_quota(self.expert_count, quota)
        self.quota = quota
        self._history: list[Round] = []

    @property
    def history(self) -> tuple[Round, ...]:
        return tuple(self._history)

    def step(self, action: Action) -> Feedback:
        round_index = len(self._history)
        if round_index == len(self._losses):
            raise RuntimeError("The environment has no remaining rounds.")

        if len(action.experts) != self.quota or len(set(action.experts)) != self.quota:
            raise ValueError("The selected set must contain exactly the quota of distinct experts.")
        if any(
            type(expert) is not int or not 0 <= expert < self.expert_count
            for expert in action.experts
        ):
            raise ValueError("Selected expert indices must be integers in the matrix column range.")
        if type(action.predictor) is not int or action.predictor not in action.experts:
            raise ValueError("The predictor must be an expert in the selected set.")

        experts = tuple(sorted(action.experts))
        row = self._losses[round_index]
        feedback = tuple((expert, row[expert]) for expert in experts)
        self._history.append(Round(Action(action.predictor, experts), feedback))
        return feedback

    def evaluate(self) -> Evaluation:
        """Score each recorded prefix against comparators fixed over the full horizon."""
        total_losses = [fsum(column) for column in zip(*self._losses)]
        ranked = sorted(range(self.expert_count), key=lambda expert: (total_losses[expert], expert))
        best_predictor = ranked[0]
        best_set = tuple(sorted(ranked[:self.quota]))

        predictor_regret = []
        set_regret = []
        cumulative_predictor = 0.0
        cumulative_set = 0.0
        for row, record in zip(self._losses, self._history):
            cumulative_predictor += row[record.action.predictor] - row[best_predictor]
            chosen_loss = fsum(loss for _, loss in record.feedback)
            comparator_loss = fsum(row[expert] for expert in best_set)
            cumulative_set += (chosen_loss - comparator_loss) / self.quota
            predictor_regret.append(cumulative_predictor)
            set_regret.append(cumulative_set)

        return Evaluation(best_predictor, best_set, tuple(predictor_regret), tuple(set_regret))

    def run(self, learner: Learner) -> Evaluation:
        """Run the remaining rounds, then evaluate the recorded actions."""
        for _ in range(len(self._history), len(self._losses)):
            action = learner.choose()
            feedback = self.step(action)
            learner.observe(feedback)
        return self.evaluate()
