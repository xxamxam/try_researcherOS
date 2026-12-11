"""Observed-loss learning rate for this isolated Joint FTRL pilot."""

from math import fsum, log, sqrt

from fixed_loss import Feedback
from joint_ftrl import JointFTRL


class AdaptiveJointFTRL(JointFTRL):
    def __init__(self, expert_count: int, quota: int, *, horizon: int, seed: int):
        super().__init__(expert_count, quota, horizon=horizon, seed=seed)
        self._rate_numerator = 2 * log(expert_count) / expert_count
        self.observed_set_loss = 0.0

    @property
    def learning_rate(self) -> float:
        if not self._rate_numerator:
            return 1.0
        return sqrt(self._rate_numerator / (1 + self.observed_set_loss))

    def observe(self, feedback: Feedback) -> None:
        super().observe(feedback)
        self.observed_set_loss += fsum(loss for _, loss in feedback) / self._quota
