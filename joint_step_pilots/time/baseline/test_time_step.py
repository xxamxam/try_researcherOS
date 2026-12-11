from fractions import Fraction
from math import exp, log, sqrt
import unittest
from unittest.mock import patch

import joint_ftrl
from fixed_loss import FixedLossEnvironment
from joint_ftrl import TimeJointFTRL, marginals
from test_joint_ftrl import exact_outcomes


class TimeStepTests(unittest.TestCase):
    def test_predictable_shared_rate_and_observed_updates(self):
        learner = TimeJointFTRL(3, 2, seed=17)
        left = FixedLossEnvironment(((0.25, 0.5, 0.75), (0, 0, 0)), 2)
        right = FixedLossEnvironment(((0.25, 0.5, 0.75), (1, 1, 1)), 2)
        twin = TimeJointFTRL(3, 2, seed=17)
        for t in range(1, 3):
            rate = sqrt(2 * log(3) / (3 * t))
            self.assertEqual(learner.learning_rate, rate)
            self.assertEqual(learner.estimated_losses, twin.estimated_losses)
            previous = learner.estimated_losses
            weights = [exp(-rate * (loss - min(previous))) for loss in previous]
            p, q = marginals(weights, 2, round_number=t)
            with patch("joint_ftrl.sample_joint", wraps=joint_ftrl.sample_joint) as sampler:
                action = learner.choose()
                self.assertEqual(sampler.call_args.args[:3], (p, q, 2))
            self.assertEqual(action, twin.choose())
            self.assertEqual(learner.learning_rate, rate)
            self.assertEqual(sum(p), 1)
            self.assertEqual(sum(q), 2)
            self.assertTrue(all(0 < a <= b <= 1 for a, b in zip(p, q)))
            feedback = left.step(action)
            expected = list(previous)
            for expert, loss in feedback:
                expected[expert] += float(Fraction(loss) / q[expert])
            learner.observe(feedback)
            twin.observe(right.step(action))
            self.assertEqual(learner.estimated_losses, tuple(expected))
            self.assertEqual(learner.learning_rate, sqrt(2 * log(3) / (3 * (t + 1))))

    def test_single_expert(self):
        learner = TimeJointFTRL(1, 1, seed=0)
        self.assertEqual(learner.learning_rate, 1)
        self.assertEqual(learner.probabilities(), ((Fraction(1),), (Fraction(1),)))
        evaluation = FixedLossEnvironment(((1,), (0,), (1,)), 1).run(learner)
        self.assertEqual(learner.learning_rate, 1)
        self.assertEqual(evaluation.predictor_regret, (0, 0, 0))
        self.assertEqual(evaluation.set_regret, (0, 0, 0))

    def test_exact_marginals_on_initial_round(self):
        learner = TimeJointFTRL(4, 2, seed=0)
        p, q = learner.probabilities()
        outcomes = exact_outcomes(p, q, 2)
        self.assertEqual(sum(outcomes.values()), 1)
        for expert in range(4):
            self.assertEqual(sum(mass for a, mass in outcomes.items() if a.predictor == expert), p[expert])
            self.assertEqual(sum(mass for a, mass in outcomes.items() if expert in a.experts), q[expert])
        for action in outcomes:
            self.assertEqual(len(set(action.experts)), 2)
            self.assertIn(action.predictor, action.experts)


if __name__ == "__main__":
    unittest.main()
