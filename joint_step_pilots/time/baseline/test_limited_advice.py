import json
from math import exp, log, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fixed_loss import FixedLossEnvironment
from limited_advice import LimitedAdvice
from test_fixed_loss import LOSSES


class LimitedAdviceTests(unittest.TestCase):
    def test_uses_inclusion_probabilities_and_current_learning_rate(self):
        learner = LimitedAdvice(3, 2, seed=17)
        first = learner.choose()
        learner.observe(tuple((expert, 1 / 2) for expert in first.experts))

        # Initially both observed experts have inclusion probability 2/3 and
        # estimated loss 3/4. The third expert retains its initial estimate of 0.
        first_weight = exp(-sqrt(log(3) / 3) * 3 / 4)
        observed_probability = first_weight / (1 + 2 * first_weight)
        unseen_probability = 1 / (1 + 2 * first_weight)
        self.assertEqual(len(first.experts), 2)
        for expert, probability in enumerate(learner.predictor_probabilities()):
            expected = observed_probability if expert in first.experts else unseen_probability
            self.assertAlmostEqual(probability, expected, delta=1e-12)

        second = learner.choose()
        # Any two sets of size 2 among 3 experts intersect. Give a loss only to
        # a previously observed expert so its nonuniform inclusion is known.
        target = min(set(first.experts) & set(second.experts))
        learner.observe(tuple(
            (expert, 1 / 4 if expert == target else 0) for expert in second.experts
        ))
        unseen = next(expert for expert in range(3) if expert not in first.experts)
        probabilities = learner.predictor_probabilities()
        expected_estimate = 3 / 4 + 1 / (2 * (1 + observed_probability))
        expected_ratio = exp(-sqrt(2 * log(3) / 9) * expected_estimate)
        self.assertAlmostEqual(
            probabilities[target] / probabilities[unseen], expected_ratio, delta=1e-12
        )

    def test_reproduces_feedback_and_regrets_and_respects_edge_quotas(self):
        for quota in (1, 2, 3):
            with self.subTest(quota=quota):
                first = FixedLossEnvironment(LOSSES, quota)
                second = FixedLossEnvironment(LOSSES, quota)
                evaluation = first.run(LimitedAdvice(3, quota, seed=17))
                self.assertEqual(evaluation, second.run(LimitedAdvice(3, quota, seed=17)))
                self.assertEqual(first.history, second.history)
                self.assertEqual(len(first.history), len(LOSSES))
                for record in first.history:
                    self.assertEqual(len(set(record.action.experts)), quota)
                    self.assertIn(record.action.predictor, record.action.experts)
                if quota == 1:
                    self.assertEqual(evaluation.set_regret, evaluation.predictor_regret)
                if quota == 3:
                    self.assertEqual(evaluation.set_regret, (0, 0, 0))

    def test_single_expert_is_always_selected(self):
        environment = FixedLossEnvironment(((1,), (1,)), 1)
        evaluation = environment.run(LimitedAdvice(1, 1, seed=17))
        self.assertEqual(evaluation.predictor_regret, (0, 0))
        self.assertEqual(evaluation.set_regret, (0, 0))
        self.assertEqual(
            tuple(record.feedback for record in environment.history), (((0, 1),), ((0, 1),))
        )

    def test_invalid_feedback_does_not_consume_the_pending_round(self):
        learner = LimitedAdvice(3, 2, seed=17)
        with self.assertRaises(RuntimeError):
            learner.observe(())
        action = learner.choose()
        with self.assertRaises(RuntimeError):
            learner.choose()

        probabilities = learner.predictor_probabilities()
        valid_feedback = tuple((expert, 1 / 2) for expert in action.experts)
        with self.assertRaises(ValueError):
            learner.observe(valid_feedback[:1])
        with self.assertRaises(ValueError):
            learner.observe((valid_feedback[0], (action.experts[1], 2)))
        self.assertEqual(learner.predictor_probabilities(), probabilities)
        learner.observe(valid_feedback)
        self.assertNotEqual(learner.predictor_probabilities(), probabilities)


class LimitedAdviceCommandTests(unittest.TestCase):
    def test_command_outputs_a_reproducible_run_record(self):
        with TemporaryDirectory() as directory:
            matrix = Path(directory) / "losses.json"
            matrix.write_text(json.dumps(LOSSES), encoding="utf-8")
            command = (
                sys.executable, "-B", "-m", "limited_advice", str(matrix),
                "--quota", "2", "--seed", "17",
            )
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            second = subprocess.check_output(command, text=True)

        self.assertEqual(first.stdout, second)
        result = json.loads(first.stdout)
        self.assertEqual(result["algorithm"], "LimitedAdvice")
        self.assertEqual(result["losses"], [list(row) for row in LOSSES])
        self.assertEqual(result["quota"], 2)
        self.assertEqual(result["seed"], 17)
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(result["evaluation"]["best_set"], [0, 1])
        self.assertEqual(len(result["evaluation"]["predictor_regret"]), 3)
        self.assertEqual(len(result["evaluation"]["set_regret"]), 3)
