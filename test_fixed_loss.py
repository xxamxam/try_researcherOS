import unittest

from fixed_loss import Action, FixedLossEnvironment


# Three experts, three rounds, from the fixed-loss environment card.
LOSSES = ((0, 4 / 8, 1), (5 / 8, 1 / 8, 7 / 8), (7 / 8, 2 / 8, 0))


class FixedLossTests(unittest.TestCase):
    def test_feedback_and_regrets_match_the_card_for_each_quota(self):
        cases = (
            (1, ((0,), (2,), (0,)), (-1 / 2, 1 / 4, 7 / 8), (1,)),
            (2, ((0, 2), (1, 2), (0, 2)), (1 / 4, 3 / 8, 1 / 4), (0, 1)),
            (3, ((0, 1, 2),) * 3, (0, 0, 0), (0, 1, 2)),
        )
        for quota, sets, set_regret, best_set in cases:
            with self.subTest(quota=quota):
                environment = FixedLossEnvironment(LOSSES, quota)
                for row, predictor, experts in zip(LOSSES, (0, 2, 0), sets):
                    action = Action(predictor, tuple(reversed(experts)))
                    expected_feedback = tuple((expert, row[expert]) for expert in experts)
                    self.assertEqual(environment.step(action), expected_feedback)

                evaluation = environment.evaluate()
                self.assertEqual(evaluation.best_predictor, 1)
                self.assertEqual(evaluation.best_set, best_set)
                self.assertEqual(evaluation.predictor_regret, (-1 / 2, 1 / 4, 7 / 8))
                self.assertEqual(evaluation.set_regret, set_regret)

    def test_invalid_action_leaves_first_round_available(self):
        environment = FixedLossEnvironment(LOSSES, 2)
        bad_actions = (
            Action(0, (0,)),
            Action(0, (0, 0)),
            Action(0, (0, 3)),
            Action(1, (0, 2)),
        )
        for action in bad_actions:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    environment.step(action)
                self.assertEqual(environment.history, ())

        self.assertEqual(environment.step(Action(0, (0, 2))), ((0, 0), (2, 1)))

    def test_rejects_invalid_matrix_or_quota(self):
        cases = (
            ((), 1),
            (((),), 1),
            (((0,), (0, 1)), 1),
            (((float("nan"),),), 1),
            (LOSSES, 0),
            (LOSSES, 4),
            (LOSSES, 1.5),
        )
        for losses, quota in cases:
            with self.subTest(losses=losses, quota=quota):
                with self.assertRaises(ValueError):
                    FixedLossEnvironment(losses, quota)

    def test_comparator_ties_are_resolved_by_expert_index(self):
        environment = FixedLossEnvironment(((1, 0, 0), (0, 1, 1)), 2)
        environment.step(Action(1, (1, 2)))
        environment.step(Action(1, (1, 2)))

        evaluation = environment.evaluate()
        self.assertEqual(evaluation.best_predictor, 0)
        self.assertEqual(evaluation.best_set, (0, 1))
        self.assertEqual(evaluation.predictor_regret, (-1, 0))
