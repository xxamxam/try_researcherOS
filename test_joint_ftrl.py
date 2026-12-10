from collections import Counter
from fractions import Fraction as F
from math import exp, log, sqrt
from random import Random
import unittest

from fixed_loss import Action, FixedLossEnvironment

import joint_ftrl


def exact_outcomes(p, q, quota):
    """Replay both possible results of each rational draw and sum leaf masses."""
    class NextDraw(Exception):
        pass

    class Replay:
        def __init__(self, draws):
            self.draws = iter(draws)

        def randrange(self, stop):
            try:
                return next(self.draws)
            except StopIteration:
                raise NextDraw(stop) from None

    outcomes = Counter()
    pending = [((), F(1))]
    while pending:
        draws, mass = pending.pop()
        # The fixture denominators are small. Enumerate the uniform integers.
        try:
            action = joint_ftrl.sample_joint(p, q, quota, Replay(draws))
        except NextDraw as draw:
            stop, = draw.args
            pending.extend((draws + (value,), mass / stop) for value in range(stop))
        else:
            outcomes[action] += mass
    return outcomes


class FixedDraw:
    def __init__(self, uniform):
        self.uniform = uniform

    def randrange(self, stop):
        return int(self.uniform * stop)


class NoDraw:
    def randrange(self, stop):
        raise AssertionError("invalid inputs must be rejected before sampling")


class JointFTRLTests(unittest.TestCase):
    def test_1_two_rounds_use_one_fixed_step_and_loss_vector(self):
        learner = joint_ftrl.JointFTRL(3, 2, horizon=2, seed=17)
        rate = sqrt(log(3) / 3)
        self.assertAlmostEqual(learner.learning_rate, rate, delta=1e-12)
        p, q = learner.probabilities()
        self.assertEqual((p, q), ((F(1, 3),) * 3, (F(2, 3),) * 3))
        self.assertEqual(tuple(value / 2 for value in q), (F(1, 3),) * 3)
        learner._random = FixedDraw(F(0))
        action = learner.choose()
        self.assertEqual(action.experts, (0, 1))
        learner.observe(((0, 2/3), (1, 0)))
        self.assertEqual(learner.estimated_losses, (1, 0, 0))
        p, q = learner.probabilities()
        w = exp(-rate)
        for actual, expected in zip(p, (w / (2 + w), 1 / (2 + w), 1 / (2 + w))):
            self.assertAlmostEqual(actual, expected, delta=1e-12)
        self.assertEqual(q, tuple(2 * value for value in p))
        self.assertEqual(tuple(value / 2 for value in q), p)
        self.assertAlmostEqual(learner.learning_rate, rate, delta=1e-12)

    def test_2_capped_solution_and_exact_sampling_marginals(self):
        p, q = joint_ftrl.marginals((6, 3, 1), 2)
        self.assertEqual(p, (F(3, 5), F(3, 10), F(1, 10)))
        self.assertEqual(q, (1, F(3, 4), F(1, 4)))
        outcomes = exact_outcomes(p, q, 2)
        self.assertEqual(sum(outcomes.values()), 1)
        for action in outcomes:
            self.assertEqual(len(set(action.experts)), 2)
            self.assertIn(action.predictor, action.experts)
        for k in range(3):
            self.assertEqual(sum(m for a, m in outcomes.items() if a.predictor == k), p[k])
            self.assertEqual(sum(m for a, m in outcomes.items() if k in a.experts), q[k])

    def test_3_observe_only_selected_losses_and_score_both_regrets(self):
        p, q = joint_ftrl.marginals((6, 3, 1), 2)
        reads = []

        class GuardedLossRow:
            def __getitem__(self, expert):
                reads.append(expert)
                if expert not in (0, 1):
                    raise AssertionError("the third expert must not be queried")
                return (0.5, 0.75)[expert]

        learner = joint_ftrl.JointFTRL(3, 2, horizon=1, seed=17)
        learner.probabilities = lambda: (p, q)
        learner._random = FixedDraw(F(0))
        environment = FixedLossEnvironment(((0.5, 0.75, 0),), 2)
        full_losses = environment._losses
        environment._losses = (GuardedLossRow(),)
        action = learner.choose()
        self.assertEqual(action, Action(0, (0, 1)))
        feedback = environment.step(action)
        learner.observe(feedback)
        self.assertEqual(reads, [0, 1])
        self.assertEqual(feedback, ((0, 0.5), (1, 0.75)))
        self.assertEqual(learner.estimated_losses, (0.5, 1, 0))
        environment._losses = full_losses
        score = environment.evaluate()
        self.assertEqual(score.predictor_regret, (0.5,))
        self.assertEqual(score.set_regret, (0.375,))

    def test_4_single_observation(self):
        p, q = joint_ftrl.marginals((6, 3, 1), 1)
        self.assertEqual(p, q)
        for action in exact_outcomes(p, q, 1):
            self.assertEqual(action.experts, (action.predictor,))
        environment = FixedLossEnvironment(((0.5, 0.75, 0),), 1)
        environment.step(Action(0, (0,)))
        score = environment.evaluate()
        self.assertEqual(score.predictor_regret, score.set_regret)
        self.assertEqual(score.set_regret, (0.5,))

    def test_5_full_observation_and_one_expert(self):
        p, q = joint_ftrl.marginals((6, 3, 1), 3)
        self.assertEqual(q, (1, 1, 1))
        action = joint_ftrl.sample_joint(p, q, 3, Random(17))
        environment = FixedLossEnvironment(((0.5, 0.75, 0),), 3)
        feedback = environment.step(action)
        self.assertEqual(joint_ftrl.update_losses((0, 0, 0), feedback, q, 1), (0.5, 0.75, 0))
        self.assertEqual(environment.evaluate().set_regret, (0,))

        learner = joint_ftrl.JointFTRL(1, 1, horizon=1, seed=17)
        self.assertEqual(learner.learning_rate, 1)
        self.assertEqual(learner.probabilities(), ((1,), (1,)))
        environment = FixedLossEnvironment(((0.5,),), 1)
        score = environment.run(learner)
        self.assertEqual(environment.history[0].action, Action(0, (0,)))
        self.assertEqual(learner.estimated_losses, (0.5,))
        self.assertEqual(score.predictor_regret, (0,))
        self.assertEqual(score.set_regret, (0,))

    def test_6_valid_zero_is_never_observed_or_divided_by(self):
        p, q = (F(3, 5), F(2, 5), 0), (1, 1, 0)
        self.assertEqual(exact_outcomes(p, q, 2), {
            Action(0, (0, 1)): F(3, 5), Action(1, (0, 1)): F(2, 5),
        })
        self.assertEqual(joint_ftrl.update_losses((0, 0, 0), ((0, 0.5), (1, 0)), q, 1),
                         (0.5, 0, 0))
        with self.assertRaisesRegex(ValueError, r"Round 1.*expert 2.*zero"):
            joint_ftrl.update_losses((0, 0, 0), ((2, 0.5),), q, 1)

    def test_7_incompatible_marginals_rejected_before_sampling(self):
        p, q = (F(4, 5), F(1, 10), F(1, 10)), (1, 1, 0)
        learner = joint_ftrl.JointFTRL(3, 2, horizon=1, seed=17)
        learner.probabilities = lambda: (p, q)
        learner._random = NoDraw()
        previous = learner.estimated_losses
        with self.assertRaisesRegex(ValueError, r"Round 1.*expert 2.*p > q"):
            learner.choose()
        self.assertEqual(learner.estimated_losses, previous)

    def test_8_underflow_fails_before_sampling_without_state_change(self):
        learner = joint_ftrl.JointFTRL(3, 2, horizon=2, seed=17)
        learner._estimated_losses = (0.0, log(2) / learner.learning_rate, 10000.0)
        previous = learner.estimated_losses
        learner._random = NoDraw()
        with self.assertRaisesRegex(ValueError, r"Round 1.*expert 2.*weight"):
            learner.choose()
        self.assertEqual(learner.estimated_losses, previous)

    def test_9_subnormal_probability_stays_positive_until_division(self):
        delta = float.fromhex("0x0.0000000000001p-1022")
        p, q = joint_ftrl.marginals((1, 1, delta), 1)
        self.assertEqual(q[2], F(delta) / (2 + F(delta)))
        self.assertEqual(float(q[2]), 0)
        action = joint_ftrl.sample_joint(p, q, 1, FixedDraw(F(1) - q[2] / 2))
        self.assertEqual(action, Action(2, (2,)))
        self.assertEqual(joint_ftrl.update_losses((0, 0, 0), ((2, delta),), q, 1), (0, 0, 2))
        with self.assertRaisesRegex(ValueError, r"Round 1.*expert 2.*finite"):
            joint_ftrl.update_losses((0, 0, 0), ((2, 1),), q, 1)

    def test_joint_sampler_rejects_bad_quota_and_bad_sum(self):
        with self.assertRaisesRegex(ValueError, r"Round 1.*quota"):
            joint_ftrl.sample_joint((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)), 0, NoDraw())
        with self.assertRaisesRegex(ValueError, r"Round 1.*sum"):
            joint_ftrl.sample_joint((F(1, 2), F(1, 4), F(1, 4)), (1, F(1, 4), F(1, 2)), 2, NoDraw())

    def test_six_edge_cycle_at_below_and_on_the_threshold(self):
        p, q = (F(1, 4), 0, F(3, 4)), (1, F(1, 4), F(3, 4))
        for draw, action in [
            (F(1, 8), Action(0, (0, 1))),
            (F(1, 4), Action(2, (0, 2))),
            (F(1, 2), Action(2, (0, 2))),
        ]:
            with self.subTest(draw=draw):
                self.assertEqual(joint_ftrl.sample_joint(p, q, 2, FixedDraw(draw)), action)

    def test_integration_replays_and_rejects_invalid_feedback_without_updating(self):
        losses = ((0, 0.5, 1), (0.625, 0.125, 0.875), (0.875, 0.25, 0))
        output = []
        for _ in range(2):
            learner = joint_ftrl.JointFTRL(3, 2, horizon=3, seed=17)
            environment = FixedLossEnvironment(losses, 2)
            score = environment.run(learner)
            output.append((environment.history, score, learner.estimated_losses))
        self.assertEqual(*output)

        learner = joint_ftrl.JointFTRL(3, 2, horizon=1, seed=17)
        environment = FixedLossEnvironment(losses, 2)
        feedback = environment.step(learner.choose())
        with self.assertRaises(ValueError):
            learner.observe((feedback[0], feedback[0]))
        self.assertEqual(learner.estimated_losses, (0, 0, 0))
        with self.assertRaises(RuntimeError):
            learner.choose()
        learner.observe(feedback)
        with self.assertRaises(RuntimeError):
            learner.choose()


if __name__ == "__main__":
    unittest.main()
