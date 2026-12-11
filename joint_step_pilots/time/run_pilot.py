"""Run the registered time-step pilot and preserve full round-level evidence."""
import argparse
import csv
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from math import log, sqrt
from pathlib import Path
from platform import python_version
from random import Random
from statistics import fmean
from time import perf_counter
import sys
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseline"))
from fixed_loss import FixedLossEnvironment
from joint_ftrl import JointFTRL, TimeJointFTRL

T = 128
K = 4
M = 2
SEEDS = range(12)
MATRIX_SEED = 12345
BERNOULLI = (0.1, 0.2, 0.7, 0.8)
METRICS = ("predictor_regret", "set_regret")
COMMAND = "python3 run_pilot.py --out results"


def write_json(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class Audit:
    """Record and validate the actual p, q supplied by the shared sampling path."""

    def probabilities(self):
        p, q = super().probabilities()
        assert len(p) == len(q) == K
        assert sum(p) == 1 and sum(q) == M, "Marginal sums"
        assert all(0 < pj <= qj <= 1 for pj, qj in zip(p, q)), "Marginal bounds or p <= q"
        self.checked_marginals = p, q
        return p, q


class FixedControl(Audit, JointFTRL):
    pass


class RoundStep(Audit, TimeJointFTRL):
    pass


def trajectory(losses, seed, variant):
    learner = FixedControl(K, M, horizon=T, seed=seed) if variant == "fixed" else RoundStep(K, M, seed=seed)
    environment = FixedLossEnvironment(losses, M)
    records = []
    eta_attempts = []
    error = None
    checked_marginals = 0
    validated_actions = 0
    for t in range(1, T + 1):
        phase = "choose"
        try:
            rate = learner.learning_rate
            eta_attempts.append(rate)
            expected_rate = sqrt(2 * log(K) / (K * (T if variant == "fixed" else t)))
            assert rate == expected_rate
            previous = learner.estimated_losses
            action = learner.choose()
            p, q = learner.checked_marginals
            checked_marginals += 1
            assert learner._pending == (action, q), "Observation must use the sampled q"
            phase = "environment"
            feedback = environment.step(action)
            validated_actions += 1
            phase = "observe"
            expected_losses = list(previous)
            for expert, loss in feedback:
                expected_losses[expert] += float(Fraction(loss) / q[expert])
            learner.observe(feedback)
            assert learner.estimated_losses == tuple(expected_losses), "Importance weighted update"
            records.append({
                "round": t, "eta": rate, "p": list(map(str, p)), "q": list(map(str, q)),
                "action": asdict(action), "feedback": feedback, "losses_before": previous,
                "losses_after": learner.estimated_losses,
            })
        except Exception as exc:
            error = {"round": t, "phase": phase, "type": type(exc).__name__, "message": str(exc),
                     "traceback": traceback.format_exc(), "eta": learner.learning_rate,
                     "losses_before": list(learner.estimated_losses)}
            print(f"STOP {variant=} {seed=} round={t} {phase=} {type(exc).__name__}: {exc}", flush=True)
            break
    evaluation = environment.evaluate()
    for index, record in enumerate(records):
        record["predictor_regret"] = evaluation.predictor_regret[index]
        record["set_regret"] = evaluation.set_regret[index]
    return {
        "variant": variant, "seed": seed, "complete": len(records) == T,
        "rounds": records, "eta_attempts": eta_attempts, "error": error,
        "marginal_rounds_checked": checked_marginals, "validated_actions": validated_actions,
        "best_predictor": evaluation.best_predictor, "best_set": evaluation.best_set,
        "environment_rounds": len(environment.history),
    }


def pair_row(scenario, fixed, time):
    assert (fixed["best_predictor"], fixed["best_set"]) == (time["best_predictor"], time["best_set"])
    prefix = min(len(fixed["rounds"]), len(time["rounds"]))
    row = {
        "scenario": scenario, "seed": fixed["seed"], "complete_pair": prefix == T, "common_prefix": prefix,
        "fixed_rounds": len(fixed["rounds"]), "time_rounds": len(time["rounds"]),
    }
    for name, run in (("fixed", fixed), ("time", time)):
        error = run["error"] or {}
        row[f"{name}_stop_round"] = error.get("round")
        row[f"{name}_error"] = error.get("message")
    for metric in METRICS:
        fixed_value, time_value = (
            (run["rounds"][prefix - 1][metric] if prefix else 0.0) for run in (fixed, time)
        )
        row[f"fixed_{metric}"] = fixed_value
        row[f"time_{metric}"] = time_value
        row[f"delta_{metric}"] = time_value - fixed_value
    return row


def summarize(rows):
    result = {"n": len(rows)}
    for key in (f"{prefix}_{metric}" for prefix in ("fixed", "time", "delta") for metric in METRICS):
        values = [row[key] for row in rows]
        result[key] = {"mean": fmean(values), "min": min(values), "max": max(values)} if values else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    rng = Random(MATRIX_SEED)
    matrices = {
        "constant": [[0, 0, 1, 1] for _ in range(T)],
        "bernoulli": [[int(rng.random() < prob) for prob in BERNOULLI] for _ in range(T)],
    }
    config = {
        "python_version": python_version(), "command": COMMAND, "K": K, "M": M, "T": T,
        "seeds": list(SEEDS), "rng": "random.Random (MT19937)", "matrix_seed": MATRIX_SEED,
        "bernoulli_probabilities": BERNOULLI,
        "code_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [ROOT / "run_pilot.py", *sorted((ROOT / "baseline").glob("*.py"))]
        },
        "matrices": {},
    }
    pairs = []
    summaries = {}
    for name, losses in matrices.items():
        path = out / f"{name}_matrix.json"
        config["matrices"][name] = {"file": path.name, "sha256": write_json(path, losses)}
        print(f"START {name} K={K} M={M} T={T} seeds=0..11", flush=True)
        runs = []
        rows = []
        for seed in SEEDS:
            fixed = trajectory(losses, seed, "fixed")
            time = trajectory(losses, seed, "time")
            runs.extend((fixed, time))
            row = pair_row(name, fixed, time)
            rows.append(row)
            print(f"{name} {seed=} fixed={row['fixed_rounds']}/{T} time={row['time_rounds']}/{T}", flush=True)
        write_json(out / f"{name}_trajectories.json", runs)
        summaries[name] = {
            "full_pairs": summarize([row for row in rows if row["complete_pair"]]),
            "all_common_prefixes": summarize(rows),
            "fixed_completed": sum(run["complete"] for run in runs if run["variant"] == "fixed"),
            "time_completed": sum(run["complete"] for run in runs if run["variant"] == "time"),
            "marginal_rounds_checked": sum(run["marginal_rounds_checked"] for run in runs),
            "validated_actions": sum(run["validated_actions"] for run in runs),
            "best_predictor": runs[0]["best_predictor"], "best_set": runs[0]["best_set"],
            "errors": [{"variant": run["variant"], "seed": run["seed"], **run["error"]}
                       for run in runs if run["error"]],
        }
        pairs.extend(rows)
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    write_json(out / "config.json", config)
    write_json(out / "summary.json", summaries)
    print(f"FINISH elapsed_seconds={perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
