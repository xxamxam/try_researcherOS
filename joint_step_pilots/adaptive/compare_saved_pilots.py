"""Pair this pilot with the completed round-number pilot without running it."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from run_pilot import SCENARIOS, dump, require


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_fixed(ours, other):
    require(ours["evaluation"]["best_predictor"] == other["best_predictor"]
            and ours["evaluation"]["best_set"] == other["best_set"], "Fixed comparators differ.")
    fields = ("round", "eta", "p", "q", "action", "feedback", "set_regret")
    for left, right in zip(ours["rounds"], other["rounds"], strict=True):
        require(all(left[key] == right[key] for key in fields)
                and left["expert_regret"] == right["predictor_regret"],
                "Fixed trajectories differ.")


def compare(results, time_results, scenario, time_config):
    own_file = results / f"{scenario}.trajectories.json"
    time_file = time_results / f"{scenario}_trajectories.json"
    ours = load(own_file)
    other = load(time_file)
    matrix_hash = sha256((results / f"{scenario}.matrix.json").read_bytes()).hexdigest()
    require(matrix_hash == ours["matrix_sha256"] == time_config["matrices"][scenario]["sha256"]
            == sha256((time_results / f"{scenario}_matrix.json").read_bytes()).hexdigest(),
            "The matrix files do not match.")
    require(all(ours[key] == time_config[key] for key in ("K", "M", "T", "seeds")),
            "The pilot configurations do not match.")
    by_variant = {(run["variant"], run["seed"]): run for run in other}
    rows = []
    for fixed, adaptive in zip(ours["trajectories"]["fixed"], ours["trajectories"]["adaptive"], strict=True):
        seed = adaptive["seed"]
        require(seed == fixed["seed"], "Seed mismatch.")
        time_fixed = by_variant["fixed", seed]
        time = by_variant["time", seed]
        require(fixed["completed_rounds"] == adaptive["completed_rounds"] == ours["T"]
                and time_fixed["complete"] and time["complete"], "A trajectory is incomplete.")
        verify_fixed(fixed, time_fixed)
        require(adaptive["evaluation"]["best_predictor"] == time["best_predictor"]
                and adaptive["evaluation"]["best_set"] == time["best_set"], "Comparators differ.")
        a = adaptive["rounds"][-1]
        t = time["rounds"][-1]
        rows.append({
            "scenario": scenario, "seed": seed,
            "adaptive_expert": a["expert_regret"], "time_expert": t["predictor_regret"],
            "delta_expert": a["expert_regret"] - t["predictor_regret"],
            "adaptive_set": a["set_regret"], "time_set": t["set_regret"],
            "delta_set": a["set_regret"] - t["set_regret"],
        })
    return rows, {
        "pairs": len(rows), "matrix_sha256": matrix_hash,
        "fixed_rounds_identical": len(rows) * ours["T"],
        "input_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                         for path in (own_file, time_file)},
        "metrics": summarize(rows),
    }


def summarize(rows):
    summary = {}
    for key in ("delta_expert", "delta_set"):
        values = [row[key] for row in rows]
        summary[key] = {
            "mean": mean(values), "min": min(values), "max": max(values),
            "less": sum(value < 0 for value in values), "equal": values.count(0),
            "greater": sum(value > 0 for value in values),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("time_results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    time_config = load(args.time_results / "config.json")
    all_rows = []
    comparisons = {}
    for scenario in SCENARIOS:
        rows, comparisons[scenario] = compare(args.output, args.time_results, scenario, time_config)
        all_rows.extend(rows)
    with (args.output / "adaptive-minus-time.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    dump(args.output / "adaptive-minus-time.json", comparisons)


if __name__ == "__main__":
    main()
