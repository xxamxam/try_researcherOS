from dataclasses import asdict
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import accumulate, combinations, product
import json
from math import fsum, inf, log, nextafter, sqrt
from pathlib import Path
from platform import python_version
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fixed_loss import Action
from h_inf import HINF, _sample, run_h_inf
from test_fixed_loss import LOSSES


UNEQUAL = (
    (0, 1, 1 / 4, 3 / 4, 1),
    (1, 0, 1 / 2, 1, 1 / 4),
    (1 / 4, 1 / 2, 0, 3 / 4, 1),
    (3 / 4, 1 / 4, 1 / 2, 0, 1 / 2),
)
CASES = (
    ("same-group", ((0, 0, 1, 1),) * 4, 2, (0, (0, 1), (0, 2))),
    ("unequal", UNEQUAL, 2, (2, (1, 2), (2, 3))),
    ("quota-one", LOSSES, 1, (1, (1,), (1,))),
    ("quota-all", LOSSES, 3, (1, (0, 1, 2), (0, 1, 2))),
    ("single", ((1 / 4,), (3 / 4,)), 1, (0, (0,), (0,))),
)
DELTA = 1e-12
REGRETS = ("predictor_regret", "set_regret", "grouped_set_regret")
ROUND_TWO_T4 = (
    (0.308612365722012, 0.308612365722012, 0.382775268555977),
    (0.513948221493696, 0.486051778506304),
    (0.561562464849418, 0.438437535150582),
)
ROUND_TWO_EXPERT_INCREMENTS = (0, 0.5 / ROUND_TWO_T4[0][0], 0, 0.75 / ROUND_TWO_T4[1][0], 0)


def _algorithm_control(horizon):
    learner = HINF(5, 2, horizon, seed=17)
    learner._random.random = Mock(side_effect=(0.8, 0.25, 0.75, 0.32, 0.51, 0.54))

    def distributions():
        return (
            learner._candidate_probabilities(0), learner._candidate_probabilities(1),
            learner._group_probabilities(),
        )

    initial = distributions()
    first = learner.choose()
    learner.observe(((2, 1 / 4), (3, 3 / 4)))
    first_expert_rewards = tuple(learner._expert_rewards)
    first_group_rewards = tuple(learner._group_rewards)
    return learner, initial, first, first_expert_rewards, first_group_rewards, distributions()


def _decimal_distributions_at_30():
    # Solve for the absolute normalizer by Newton iteration at 50 digits.
    # The first-round cumulative rewards are calculated by hand in §3.1.
    with localcontext() as context:
        context.prec = 50
        zero = Decimal(0)
        horizon = Decimal(30)
        log_two = Decimal(2).ln()

        def solve(rewards, scale, power, floor):
            rewards = tuple(Decimal(reward) for reward in rewards)
            normalizer = max(rewards) + scale
            while True:
                base = tuple((scale / (normalizer - reward)) ** power for reward in rewards)
                error = sum(base) + len(rewards) * floor - 1
                if abs(error) < Decimal('1e-45'):
                    return tuple(float(weight + floor) for weight in base)
                slope = -power * sum(weight / (normalizer - reward) for reward, weight in zip(rewards, base))
                normalizer -= error / slope

        expert_scale = (5 * horizon).sqrt()
        return (
            solve((0, 0, '2.25'), expert_scale, 2, Decimal(1) / 6),
            solve(('0.5', 0), expert_scale, 2, (Decimal(1) / 5).sqrt() / 2),
            solve(('0.75', '0.25'), Decimal('1.8') * (horizon * log_two).sqrt(), 3 * log_two, zero),
        )


def _manual_regrets(matrix, groups, history):
    rows = tuple(tuple(Fraction(loss) for loss in row) for row in matrix)
    totals = tuple(map(sum, zip(*rows)))
    best_predictor = min(range(len(totals)), key=totals.__getitem__)
    best_sets = tuple(
        min(sets, key=lambda experts: sum(totals[index] for index in experts))
        for sets in (combinations(range(len(totals)), len(groups)), product(*groups))
    )
    predictor = tuple(accumulate(
        row[record["predictor"]] - row[best_predictor] for row, record in zip(rows, history)
    ))
    sets = tuple(tuple(accumulate(
        (sum(row[index] for index in record["experts"]) - sum(row[index] for index in best_set))
        / len(groups)
        for row, record in zip(rows, history)
    )) for best_set in best_sets)
    return (best_predictor, *best_sets), (predictor, *sets)


def write_control_logs(directory):
    """Retain the fixed matrices, round records and numerical checks from the card."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def write(name, payload):
        path = directory / f"{name}.json"
        if path.exists():
            path.read_text(encoding="utf-8")
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    write("losses", UNEQUAL)
    for label, matrix, quota, _ in CASES:
        result = run_h_inf(matrix, quota, seed=17)
        comparators, regrets = _manual_regrets(matrix, result["groups"], result["history"])
        write(label, result)
        write(f"{label}-reference", {
            "comparators": comparators,
            "regrets": dict(zip(REGRETS, (tuple(map(str, series)) for series in regrets))),
            "max_errors": {
                key: max(abs(actual - float(want)) for actual, want in zip(result["evaluation"][key], reference))
                for key, reference in zip(REGRETS, regrets)
            },
        })
    write("unequal-repeat", run_h_inf(UNEQUAL, 2, seed=17))

    diagnostics = {"python_version": python_version(), "draws": (0.8, 0.25, 0.75, 0.32, 0.51, 0.54)}
    for horizon, reference in ((4, ROUND_TWO_T4), (30, _decimal_distributions_at_30())):
        learner, initial, first, v1, b1, probabilities = _algorithm_control(horizon)
        controls = {
            "groups": learner.groups,
            "parameters": {
                "expert_scale": learner._expert_scale, "expert_power": 2,
                "exploration": learner._exploration,
                "group_scale": learner._group_scale, "group_power": learner._group_power,
            },
            "initial": initial,
            "round_one": {"action": asdict(first), "expert_increments": v1, "group_increments": b1},
            "round_two_probabilities": probabilities,
            "round_two_reference": reference,
            "max_probability_error": max(
                abs(actual - want)
                for actual_group, wanted_group in zip(probabilities, reference)
                for actual, want in zip(actual_group, wanted_group)
            ),
        }
        if horizon == 4:
            second = learner.choose()
            learner.observe(((3, 1 / 4), (1, 1 / 2)))
            v2 = tuple(after - before for after, before in zip(learner._expert_rewards, v1))
            b2 = tuple(after - before for after, before in zip(learner._group_rewards, b1))
            controls["round_two"] = {
                "action": asdict(second), "expert_increments": v2, "group_increments": b2,
                "expert_increment_errors": tuple(abs(actual - want) for actual, want in zip(v2, ROUND_TWO_EXPERT_INCREMENTS)),
                "group_increment_errors": tuple(abs(actual - want) for actual, want in zip(b2, (1 / 2, 3 / 4))),
            }
        diagnostics[horizon] = controls

    weights = (1 / 6,) * 6
    widths = tuple(_sample(weights, lambda: fsum(weights[:index]))[1] for index in range(6))
    rightmost = nextafter(1.0, 0.0)
    diagnostics["sampling_boundary"] = {
        "draw": rightmost, "index": _sample(weights, lambda: rightmost)[0], "width_sum": fsum(widths),
    }
    write("algorithm-checks", diagnostics)


class HINFTests(unittest.TestCase):
    def assert_distributions(self, actual, expected):
        for distribution, reference in zip(actual, expected, strict=True):
            for probability, expected_probability in zip(distribution, reference, strict=True):
                self.assertAlmostEqual(probability, expected_probability, delta=DELTA)

    def test_partition_parameters_and_initial_probabilities(self):
        learner, initial, *_ = _algorithm_control(4)
        self.assertEqual(learner.groups, ((0, 1, 2), (3, 4)))
        self.assertEqual(learner._exploration, (1 / 2, 1 / 2))
        self.assertEqual(learner._expert_scale, sqrt(20))
        self.assertEqual(learner._group_scale, 1.8 * sqrt(4 * log(2)))
        self.assertEqual(learner._group_power, 3 * log(2))
        self.assert_distributions(initial, ((1 / 3,) * 3, (1 / 2,) * 2, (1 / 2,) * 2))

    def test_actions_and_updates_match_two_scripted_rounds(self):
        learner, _, first, v1, b1, probabilities = _algorithm_control(4)
        self.assertEqual(first, Action(3, (2, 3)))
        for actual, expected in zip(v1, (0, 0, 9 / 4, 1 / 2, 0)):
            self.assertAlmostEqual(actual, expected, delta=DELTA)
        self.assertEqual(b1, (3 / 4, 1 / 4))
        self.assert_distributions(probabilities, ROUND_TWO_T4)

        self.assertEqual(learner.choose(), Action(1, (1, 3)))
        learner.observe(((3, 1 / 4), (1, 1 / 2)))
        for after, before, expected in zip(learner._expert_rewards, v1, ROUND_TWO_EXPERT_INCREMENTS):
            self.assertAlmostEqual(after - before, expected, delta=DELTA)
        self.assertEqual(tuple(after - before for after, before in zip(learner._group_rewards, b1)), (1 / 2, 3 / 4))

    def test_longer_horizon_uses_actual_size_for_each_group(self):
        learner, _, first, _, _, probabilities = _algorithm_control(30)
        self.assertEqual(first, Action(3, (2, 3)))
        self.assertEqual(learner._exploration, (1 / 2, sqrt(1 / 5)))
        self.assert_distributions(probabilities, _decimal_distributions_at_30())

    def test_sampler_handles_right_endpoint_and_internal_boundary(self):
        weights = (1 / 6,) * 6
        self.assertEqual(_sample(weights, lambda: nextafter(1.0, 0.0))[0], 5)
        widths = tuple(_sample(weights, lambda: fsum(weights[:index]))[1] for index in range(6))
        self.assertAlmostEqual(fsum(widths), 1, delta=DELTA)
        for index in range(6):
            self.assertEqual(_sample(weights, lambda: fsum(weights[:index]))[0], index)

    def test_round_state_and_feedback_validation_allow_retry(self):
        learner = HINF(5, 2, 4, seed=17)
        with self.assertRaises(RuntimeError):
            learner.observe(())
        first, second = learner.choose().experts
        pending = learner._pending
        with self.assertRaises(RuntimeError):
            learner.choose()
        bad_feedback = (
            ((first, 0),), ((first, 0), (first, 0)), ((first, 0), (99, 0)),
            ((first, 0), (second, -0.1)), ((first, 0), (second, 1.1)),
            ((first, 0), (second, inf)), ((first, 0), (second, float("nan"))),
            ((float(first), 0), (second, 0)),
        )
        for feedback in bad_feedback:
            with self.subTest(feedback=feedback):
                with self.assertRaises(ValueError):
                    learner.observe(feedback)
                self.assertEqual(learner._expert_rewards, [0] * 5)
                self.assertEqual(learner._group_rewards, [0] * 2)
                self.assertEqual(learner._pending, pending)
        learner.observe(((second, 1 / 2), (first, 0)))
        self.assertEqual(learner._group_rewards, [1, 1 / 2])
        self.assertIsNone(learner._pending)

    def test_rejects_invalid_parameters(self):
        for expert_count, quota, horizon in ((0, 1, 4), (3.0, 1, 4), (3, 0, 4), (3, 4, 4), (3, 1.0, 4), (3, 1, 0), (3, 1, True)):
            with self.subTest(expert_count=expert_count, quota=quota, horizon=horizon):
                with self.assertRaises(ValueError):
                    HINF(expert_count, quota, horizon, seed=17)

    def test_environment_feedback_and_all_three_regrets_match_manual_calculations(self):
        for label, matrix, quota, expected_comparators in CASES:
            with self.subTest(case=label):
                result = run_h_inf(matrix, quota, seed=17)
                history = result["history"]
                groups = result["groups"]
                self.assertEqual(len(history), len(matrix))
                for round_number, (record, row) in enumerate(zip(history, matrix), 1):
                    experts = record["experts"]
                    self.assertEqual(record["round"], round_number)
                    self.assertEqual(len(experts), quota)
                    self.assertIn(record["predictor"], experts)
                    self.assertTrue(all(len(set(group) & set(experts)) == 1 for group in groups))
                    self.assertEqual(record["feedback"], tuple((index, row[index]) for index in experts))

                comparators, regrets = _manual_regrets(matrix, groups, history)
                self.assertEqual(comparators, expected_comparators)
                evaluation = result["evaluation"]
                self.assertEqual(tuple(evaluation[key] for key in ("best_predictor", "best_set", "best_grouped_set")), comparators)
                for key, expected in zip(REGRETS, regrets):
                    self.assertEqual(evaluation[key], tuple(record[key] for record in history))
                    for actual, reference in zip(evaluation[key], expected, strict=True):
                        self.assertAlmostEqual(actual, float(reference), delta=DELTA)

                if label == "same-group":
                    self.assertEqual(evaluation["set_regret"], (1 / 2, 1, 3 / 2, 2))
                    self.assertEqual(evaluation["grouped_set_regret"], (0, 0, 0, 0))
                    self.assertEqual(evaluation["predictor_regret"], tuple(accumulate(record["predictor"] >= 2 for record in history)))
                if quota == 1:
                    self.assertEqual(evaluation["predictor_regret"], evaluation["set_regret"])
                    self.assertEqual(evaluation["predictor_regret"], evaluation["grouped_set_regret"])
                if quota == len(matrix[0]):
                    self.assertEqual(evaluation["set_regret"], (0,) * len(matrix))
                    self.assertEqual(evaluation["grouped_set_regret"], (0,) * len(matrix))
                if label == "single":
                    self.assertEqual(evaluation["predictor_regret"], (0, 0))

    def test_unequal_groups_reproduce_the_complete_record(self):
        self.assertEqual(run_h_inf(UNEQUAL, 2, seed=17), run_h_inf(UNEQUAL, 2, seed=17))

    def test_degenerate_choices_consume_one_draw_or_none_per_round(self):
        for expert_count, quota, counts in ((3, 1, (1, 1, 1)), (3, 3, (1, 1, 1)), (1, 1, (0, 0))):
            with self.subTest(expert_count=expert_count, quota=quota):
                learner = HINF(expert_count, quota, len(counts), seed=17)
                learner._random.random = Mock(return_value=0.8)
                for count in counts:
                    learner._random.random.reset_mock()
                    action = learner.choose()
                    self.assertEqual(learner._random.random.call_count, count)
                    learner.observe(tuple((index, 0) for index in action.experts))

    def test_invalid_matrix_is_rejected_before_choose(self):
        with patch.object(HINF, "choose", return_value=Action(0, (0,))) as choose:
            for matrix in ([], [[]], [[0], [0, 1]], [[0, 2]], [[float("nan")]], [[inf]]):
                with self.subTest(matrix=matrix):
                    with self.assertRaises(ValueError):
                        run_h_inf(matrix, 1, seed=17)
            choose.assert_not_called()

    def test_command_outputs_the_same_records_and_scores(self):
        with TemporaryDirectory() as directory:
            matrix = Path(directory) / "losses.json"
            matrix.write_text(json.dumps(UNEQUAL), encoding="utf-8")
            command = (sys.executable, "-B", "-m", "h_inf", str(matrix), "--quota", "2", "--seed", "17")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(json.dumps(run_h_inf(UNEQUAL, 2, seed=17))))


if __name__ == "__main__":
    unittest.main()
