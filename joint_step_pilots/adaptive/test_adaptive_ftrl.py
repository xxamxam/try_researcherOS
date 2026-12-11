"""Controls for the new schedule, keeping the original rounding and estimator."""

from fractions import Fraction
from math import exp, log, sqrt
import unittest
from unittest.mock import patch

from adaptive_ftrl import AdaptiveJointFTRL
from fixed_loss import Action, FixedLossEnvironment
import joint_ftrl


class AdaptiveFTRLTests(unittest.TestCase):
    def test_pre_round_rate_scales_all_old_estimates_and_reuses_q(self):
        learner = AdaptiveJointFTRL(3, 2, horizon=4, seed=17)
        numerator = 2 * log(3) / 3
        rounds = (
            (Action(0, (0, 1)), ((0, 1.0), (1, 0.0))),
            (Action(1, (1, 2)), ((1, 0.5), (2, 1.0))),
            (Action(0, (0, 2)), ((0, 0.0), (2, 0.0))),
        )
        previous_v = 0.0
        previous_estimates = [0.0, 0.0, 0.0]
        with (
            patch("joint_ftrl.marginals", wraps=joint_ftrl.marginals) as marginals,
            patch("joint_ftrl.sample_joint", side_effect=[action for action, _ in rounds]) as sample,
            patch("joint_ftrl.update_losses", wraps=joint_ftrl.update_losses) as update,
        ):
            for action, feedback in rounds:
                eta = sqrt(numerator / (1 + previous_v))
                self.assertEqual(learner.learning_rate, eta)
                self.assertEqual(learner.choose(), action)
                self.assertEqual(learner.learning_rate, eta)
                weights = marginals.call_args.args[0]
                self.assertEqual(
                    weights,
                    [exp(-eta * (loss - min(previous_estimates))) for loss in previous_estimates],
                )
                p, q, quota, _ = sample.call_args.args
                self.assertEqual(sum(p), 1)
                self.assertEqual(sum(q), quota)
                self.assertTrue(all(0 < pk <= qk <= 1 for pk, qk in zip(p, q)))

                if previous_v == 0:
                    with self.assertRaises(ValueError):
                        learner.observe(((0, 1.0),))
                    self.assertEqual(learner.observed_set_loss, previous_v)
                    self.assertEqual(learner.estimated_losses, tuple(previous_estimates))

                learner.observe(feedback)
                self.assertIs(update.call_args.args[2], q)
                for expert, loss in feedback:
                    previous_estimates[expert] += float(Fraction(loss) / q[expert])
                previous_v += sum(loss for _, loss in feedback) / quota
                self.assertEqual(learner.estimated_losses, tuple(previous_estimates))
                self.assertEqual(learner.observed_set_loss, previous_v)
        self.assertEqual(learner.learning_rate, sqrt(numerator / (1 + previous_v)))

    def test_one_expert(self):
        matrix = ((1,), (0,), (1,))
        learner = AdaptiveJointFTRL(1, 1, horizon=len(matrix), seed=0)
        environment = FixedLossEnvironment(matrix, 1)
        for _ in matrix:
            self.assertEqual(learner.learning_rate, 1.0)
            self.assertEqual(learner.probabilities(), ((1,), (1,)))
            learner.observe(environment.step(learner.choose()))
        evaluation = environment.evaluate()
        self.assertEqual(evaluation.predictor_regret, (0, 0, 0))
        self.assertEqual(evaluation.set_regret, (0, 0, 0))

    def test_edge_quotas(self):
        matrix = ((0, 1, 1), (1, 0, 1), (0, 0, 1))
        for quota in (1, 3):
            with self.subTest(quota=quota):
                learner = AdaptiveJointFTRL(3, quota, horizon=len(matrix), seed=17)
                evaluation = FixedLossEnvironment(matrix, quota).run(learner)
                if quota == 1:
                    self.assertEqual(evaluation.predictor_regret, evaluation.set_regret)
                else:
                    self.assertEqual(evaluation.set_regret, (0, 0, 0))
