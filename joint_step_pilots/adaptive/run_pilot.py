"""Run the fixed/adaptive Joint FTRL pairs for the card's two scenarios."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean
import sys
import traceback

from adaptive_ftrl import AdaptiveJointFTRL
from fixed_loss import FixedLossEnvironment
from joint_ftrl import JointFTRL


K, M, T = 4, 2, 128
SEEDS = tuple(range(12))
MATRIX_SEED = 12345
PROBABILITIES = (0.1, 0.2, 0.7, 0.8)
ALGORITHMS = {"fixed": JointFTRL, "adaptive": AdaptiveJointFTRL}
SCENARIOS = ("constant", "bernoulli")
SOURCE_REVISION = "566a576189ecfa15075bc7a20b750ca4db640555"
CODE = ("fixed_loss.py", "joint_ftrl.py", "limited_advice.py", "adaptive_ftrl.py",
        "test_joint_ftrl.py", "test_adaptive_ftrl.py", "run_pilot.py")
PAIR_COLUMNS = ("scope", "seed", "rounds", "fixed_expert", "adaptive_expert",
                "delta_expert", "fixed_set", "adaptive_set", "delta_set")


def dump(path, result):
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(data)
    pending.replace(path)
    return sha256(data).hexdigest()


def loss_matrix(scenario):
    if scenario == "constant":
        return [[0, 0, 1, 1] for _ in range(T)]
    rng = Random(MATRIX_SEED)
    return [[int(rng.random() < probability) for probability in PROBABILITIES] for _ in range(T)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_trajectory(matrix, variant, seed):
    learner = ALGORITHMS[variant](K, M, horizon=T, seed=seed)
    environment = FixedLossEnvironment(matrix, M)
    rounds = []
    previous_v = 0.0
    violation = None
    min_margin = None
    for index in range(T):
        pre_round = {"round": index + 1}
        stage = "pre_round"
        try:
            eta = learner.learning_rate
            expected_eta = sqrt(
                2 * log(K) / (K * (T if variant == "fixed" else 1 + previous_v))
            )
            require(isfinite(eta) and abs(eta - expected_eta) < 1e-15, "Unexpected pre-round eta.")
            if variant == "adaptive":
                require(learner.observed_set_loss == previous_v, "Unexpected pre-round V.")
            before = learner.estimated_losses
            pre_round.update(eta=eta, v_before=previous_v, estimates_before=before)
            stage = "marginals"
            p, q = learner.probabilities()
            pre_round.update(p=[str(value) for value in p], q=[str(value) for value in q])
            require(sum(p) == 1 and sum(q) == M, "Incorrect marginal sums.")
            require(all(0 < pk <= qk <= 1 for pk, qk in zip(p, q)), "Incompatible marginals.")
            stage = "choose"
            action = learner.choose()
            pre_round["action"] = asdict(action)
            require(len(set(action.experts)) == len(action.experts) == M, "Incorrect set size.")
            require(action.predictor in action.experts, "Chosen expert is outside the set.")
            require(learner._pending[1] == q, "The sampling and estimation marginals differ.")
            stage = "observe"
            feedback = environment.step(action)
            pre_round["feedback"] = feedback
            learner.observe(feedback)
            after = list(before)
            for expert, loss in feedback:
                after[expert] += float(Fraction(loss) / q[expert])
            require(learner.estimated_losses == tuple(after), "Incorrect importance-weighted update.")
            previous_v += fsum(loss for _, loss in feedback) / M
            if variant == "adaptive":
                require(learner.observed_set_loss == previous_v, "Incorrect observed-loss update.")
            pre_round.update(v_after=previous_v, estimates_after=after)
            margin = min(qk - pk for pk, qk in zip(p, q))
            min_margin = margin if min_margin is None else min(min_margin, margin)
            rounds.append(pre_round)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            violation = {
                "round": index + 1, "stage": stage, "type": type(error).__name__,
                "reason": str(error), "partial_round": pre_round, "traceback": traceback.format_exc(),
            }
            break

    evaluation = asdict(environment.evaluate())
    for name in ("predictor_regret", "set_regret"):
        evaluation[name] = evaluation[name][:len(rounds)]
    for index, record in enumerate(rounds):
        record["expert_regret"] = evaluation["predictor_regret"][index]
        record["set_regret"] = evaluation["set_regret"][index]
    return {
        "variant": variant, "seed": seed, "completed_rounds": len(rounds), "rounds": rounds,
        "evaluation": evaluation, "min_q_minus_p": str(min_margin) if min_margin is not None else None,
        "error": violation,
    }


def prefix_regrets(matrix, run, cutoff):
    prefix = matrix[:cutoff]
    best_expert = min(fsum(row[k] for row in prefix) for k in range(K))
    best_set = min(fsum(row[k] for row in prefix for k in subset) / M
                   for subset in combinations(range(K), M))
    observed = run["rounds"][:cutoff]
    expert_loss = fsum(row[record["action"]["predictor"]]
                      for row, record in zip(prefix, observed))
    set_loss = fsum(loss for record in observed for _, loss in record["feedback"]) / M
    return expert_loss - best_expert, set_loss - best_set


def pair_row(scope, horizon, fixed, adaptive, regrets):
    fixed_expert, fixed_set = regrets(fixed)
    adaptive_expert, adaptive_set = regrets(adaptive)
    return {
        "scope": scope, "seed": fixed["seed"], "rounds": horizon,
        "fixed_expert": fixed_expert, "adaptive_expert": adaptive_expert,
        "delta_expert": adaptive_expert - fixed_expert,
        "fixed_set": fixed_set, "adaptive_set": adaptive_set,
        "delta_set": adaptive_set - fixed_set,
    }


def paired_results(matrix, runs):
    pairs = list(zip(runs["fixed"], runs["adaptive"]))
    completed = [pair for pair in pairs if all(run["completed_rounds"] == T for run in pair)]

    def full_regrets(run):
        return run["rounds"][-1]["expert_regret"], run["rounds"][-1]["set_regret"]

    rows = [pair_row("full", T, *pair, full_regrets) for pair in completed]
    if len(completed) != len(SEEDS):
        cutoff = min(run["completed_rounds"] for pair in pairs for run in pair)

        def common_regrets(run):
            return prefix_regrets(matrix, run, cutoff)

        rows.extend(pair_row("common_prefix", cutoff, *pair, common_regrets) for pair in pairs)
    return rows


def summarize(rows):
    groups = []
    for scope in ("full", "common_prefix"):
        group = [row for row in rows if row["scope"] == scope]
        if group:
            metrics = {}
            for name in PAIR_COLUMNS[3:]:
                values = [row[name] for row in group]
                metrics[name] = {"mean": mean(values), "min": min(values), "max": max(values)}
            groups.append({
                "scope": scope, "pairs": len(group), "rounds": group[0]["rounds"],
                "metrics": metrics,
            })
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / args.scenario
    matrix = loss_matrix(args.scenario)
    matrix_path = prefix.with_suffix(".matrix.json")
    matrix_sha = dump(matrix_path, matrix)
    runs = {variant: [] for variant in ALGORITHMS}
    print(f"{datetime.now(timezone.utc).isoformat()} {args.scenario}: starting; matrix SHA-256 {matrix_sha}", flush=True)
    for seed in SEEDS:
        for variant in ALGORITHMS:
            run = run_trajectory(matrix, variant, seed)
            runs[variant].append(run)
            print(f"{args.scenario} seed={seed:02d} {variant}: {run['completed_rounds']}/{T}"
                  f" {run['error']['reason'] if run['error'] else 'ok'}", flush=True)
    rows = paired_results(matrix, runs)
    errors = [{"variant": variant, "seed": run["seed"], **run["error"]}
              for variant, group in runs.items() for run in group if run["error"]]
    with prefix.with_suffix(".pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    groups = summarize(rows)
    dump(prefix.with_suffix(".summary.json"), {
        "scenario": args.scenario, "pair_groups": groups, "errors": errors,
        "matrix_file": matrix_path.name, "matrix_sha256": matrix_sha,
    })
    dump(prefix.with_suffix(".trajectories.json"), {
        "scenario": args.scenario, "K": K, "M": M, "T": T, "seeds": SEEDS,
        "matrix_file": matrix_path.name, "matrix_sha256": matrix_sha,
        "matrix_seed": MATRIX_SEED if args.scenario == "bernoulli" else None,
        "bernoulli_probabilities": PROBABILITIES if args.scenario == "bernoulli" else None,
        "source_revision": SOURCE_REVISION,
        "source_sha256": {name: sha256(Path(name).read_bytes()).hexdigest() for name in CODE},
        "command": [sys.executable, *sys.argv], "python": sys.version, "rng": "random.Random",
        "trajectories": runs,
    })
    print(f"{datetime.now(timezone.utc).isoformat()} {args.scenario}: saved "
          f"{sum(row['scope'] == 'full' for row in rows)}/{len(SEEDS)} full pairs, "
          f"{len(errors)} trajectory errors", flush=True)


if __name__ == "__main__":
    main()
