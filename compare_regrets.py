"""Reproduce the three-algorithm LASR comparison and export data and figures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from platform import python_version
from random import Random
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from fixed_loss import FixedLossEnvironment
from h_inf import HINF
from joint_ftrl import JointFTRL
from limited_advice import LimitedAdvice


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    quota: int
    horizon: int
    repeats: int
    means: tuple[float, ...]
    matrix_seed_start: int | None = None
    switch_after: int | None = None
    next_row: tuple[float, ...] = ()

    def losses(self, replicate):
        if self.matrix_seed_start is not None:
            rng = Random(self.matrix_seed_start + replicate)
            return [
                tuple(int(rng.random() < mean) for mean in self.means)
                for _ in range(self.horizon)
            ]
        if self.switch_after is not None:
            return [self.means] * self.switch_after + [self.next_row] * (
                self.horizon - self.switch_after
            )
        return [self.means] * self.horizon


STATIONARY_MEANS = (0.10, 0.60, 0.35, 0.70, 0.17, 0.48, 0.27, 0.80)
SCENARIOS = (
    Scenario("same_group", "Постоянные потери, лучшие в одной группе", 2, 256, 64, (0, 0, 1, 1)),
    Scenario("split_groups", "Постоянные потери, лучшие в разных группах", 2, 256, 64, (0, 1, 0, 1)),
    Scenario("switch", "Смена лидера после 128-го раунда", 2, 512, 96,
             (0.05, 0.80, 0.25, 0.80, 0.75, 0.50, 0.75, 0.60),
             switch_after=128, next_row=(0.75, 0.65, 0.75, 0.60, 0.08, 0.40, 0.20, 0.80)),
    *(Scenario(f"stationary_m{quota}", "Стационарные потери Бернулли",
               quota, 512, 96, STATIONARY_MEANS, matrix_seed_start=10_000)
      for quota in (1, 2, 4, 8)),
)
ALGORITHMS = ("Joint FTRL", "LimitedAdvice", "H-INF")
METRICS = ("predictor", "set")
METRIC_TITLES = ("Регрет предсказателя", "Регрет набора")


def run_replicate(job):
    scenario, seed = job
    losses = scenario.losses(seed)
    matrix = np.asarray(losses)
    quota = scenario.quota
    expert_count = matrix.shape[1]
    totals = matrix.sum(axis=0)
    ranking = np.argsort(totals, kind="stable")
    best_predictor = ranking[0]
    best_set = np.sort(ranking[:quota])
    rounds = np.arange(scenario.horizon)
    learners = (
        JointFTRL(expert_count, quota, horizon=scenario.horizon, seed=seed),
        LimitedAdvice(expert_count, quota, seed=seed),
        HINF(expert_count, quota, scenario.horizon, seed=seed),
    )
    results = []
    failures = []
    for algorithm, learner in zip(ALGORITHMS, learners):
        environment = FixedLossEnvironment(losses, quota)
        try:
            evaluation = environment.run(learner)
        except ValueError as error:
            match = re.fullmatch(
                r"Round (\d+), expert (\d+): (weight must be positive and finite|"
                r"loss estimate must be finite|accumulated loss must be finite)\.",
                str(error),
            )
            if algorithm != "Joint FTRL" or match is None:
                raise
            round_number, expert, cause = match.groups()
            failures.append({
                "scenario": scenario.name, "algorithm": algorithm, "learner_seed": seed,
                "round": int(round_number), "expert": int(expert), "cause": cause,
                "recorded_actions": len(environment.history),
            })
            evaluation = environment.evaluate()
        history = environment.history
        length = len(history)
        predictors = np.array([record.action.predictor for record in history])
        selected = np.array([record.action.experts for record in history])
        observed = matrix[rounds[:length, None], selected].mean(axis=1)
        best = matrix[:length, best_set].mean(axis=1)
        prediction_regret = np.cumsum(matrix[rounds[:length], predictors] - matrix[:length, best_predictor])
        set_regret = np.cumsum(observed - best)
        assert evaluation.best_predictor == best_predictor
        assert evaluation.best_set == tuple(best_set)
        np.testing.assert_allclose(evaluation.predictor_regret, prediction_regret, atol=1e-10, rtol=0)
        np.testing.assert_allclose(evaluation.set_regret, set_regret, atol=1e-10, rtol=0)
        if quota == 1:
            np.testing.assert_array_equal(evaluation.predictor_regret, evaluation.set_regret)
        if quota == expert_count:
            np.testing.assert_array_equal(evaluation.set_regret, 0)
        results.append(np.pad(
            (evaluation.predictor_regret, evaluation.set_regret),
            ((0, 0), (0, scenario.horizon - length)),
            constant_values=np.nan,
        ))

    groups = learners[-1].groups
    assert all(np.all(np.isin(selected[:, i], group)) for i, group in enumerate(groups))
    group_best = [min(group, key=lambda expert: (totals[expert], expert)) for group in groups]
    group_loss = matrix[:, group_best].mean(axis=1)
    grouped_regret = np.cumsum(observed - group_loss)
    group_penalty = np.cumsum(group_loss - best)
    np.testing.assert_allclose(set_regret, grouped_regret + group_penalty, atol=1e-10, rtol=0)
    return np.asarray(results), grouped_regret, group_penalty, failures


def mean_interval(values):
    mean = values.mean(axis=0)
    half_width = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return mean, mean - half_width, mean + half_width


def save_tables(output, trajectories, diagnostics):
    header = ("scenario", "quota", "horizon", "attempts", "matched_completions", "algorithm", "reference",
              "metric", "mean", "ci95_low", "ci95_high")
    with (output / "endpoints.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for scenario in SCENARIOS:
            endpoints = trajectories[scenario.name][..., -1]
            prefix = scenario.name, scenario.quota, scenario.horizon, scenario.repeats, len(endpoints)
            for alg_id, algorithm in enumerate(ALGORITHMS):
                for metric_id, metric in enumerate(METRICS):
                    interval = mean_interval(endpoints[:, alg_id, metric_id])
                    writer.writerow((*prefix, algorithm, "", metric, *interval))
            for left, right in combinations(range(len(ALGORITHMS)), 2):
                for metric_id, metric in enumerate(METRICS):
                    paired = endpoints[:, left, metric_id] - endpoints[:, right, metric_id]
                    writer.writerow((*prefix, ALGORITHMS[left], ALGORITHMS[right],
                                     metric, *mean_interval(paired)))
            grouped, penalty = diagnostics[scenario.name]
            for metric, values in (("grouped_set", grouped), ("group_penalty", penalty)):
                writer.writerow((*prefix, "H-INF", "", metric, *mean_interval(values[:, -1])))


def save_figures(output, trajectories):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#1764a0", "#af4c02", "#007b58")
    lines = ("-", "--", "-.")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})

    def finish(figure, axes, filename):
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
        figure.savefig(output / f"{filename}.png", dpi=160)
        figure.savefig(output / f"{filename}.pdf")
        plt.close(figure)

    main = (SCENARIOS[0], SCENARIOS[1], SCENARIOS[4], SCENARIOS[2])
    figure, axes = plt.subplots(len(main), 2, figsize=(11.8, 11.8), layout="constrained")
    figure.suptitle("Накопленные регреты трёх алгоритмов", fontsize=17)
    for row, scenario in enumerate(main):
        for metric_id, metric_title in enumerate(METRIC_TITLES):
            ax = axes[row, metric_id]
            ax.set_title(f"{scenario.title}\n{metric_title} · K={len(scenario.means)}, M={scenario.quota}",
                         fontsize=11)
            rounds = np.arange(scenario.horizon + 1)
            ax.axhline(0, color="0.45", linewidth=0.8)
            if scenario.switch_after is not None:
                ax.axvline(scenario.switch_after, color="0.5", linewidth=0.8, linestyle=":")
            for algorithm_id, algorithm in enumerate(ALGORITHMS):
                values = trajectories[scenario.name][:, algorithm_id, metric_id]
                mean, low, high = mean_interval(np.pad(values, ((0, 0), (1, 0))))
                color = colors[algorithm_id]
                ax.fill_between(rounds, low, high, color=color, alpha=0.17, linewidth=0)
                ax.plot(rounds, mean, color=color, linestyle=lines[algorithm_id],
                        linewidth=1.9, label=algorithm)
            ax.set_xlim(0, scenario.horizon)
            ax.set_xlabel("Раунд")
            ax.grid(axis="y", alpha=0.23)
    finish(figure, axes, "regret_curves")

    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
    figure.suptitle("Итоговый регрет при разных квотах", fontsize=17)
    quotas = (1, 2, 4, 8)
    positions = np.arange(len(quotas))
    quota_labels = [f"{quota}\n{len(trajectories[f'stationary_m{quota}'])} из 96" for quota in quotas]
    for metric_id, metric_title in enumerate(METRIC_TITLES):
        ax = axes[metric_id]
        ax.set_title(metric_title)
        for algorithm_id, algorithm in enumerate(ALGORITHMS):
            mean, low, high = np.asarray([
                mean_interval(trajectories[f"stationary_m{quota}"][:, algorithm_id, metric_id, -1])
                for quota in quotas
            ]).T
            offset = (algorithm_id - 1) * 0.18
            ax.errorbar(positions + offset, mean, yerr=(mean - low, high - mean),
                        marker=("o", "s", "D")[algorithm_id], linestyle="none",
                        capsize=4, color=colors[algorithm_id], label=algorithm)
        ax.set_xticks(positions, quota_labels)
        ax.set_xlabel("Квота M и число общих завершённых повторов")
        ax.axhline(0, color="0.45", linewidth=0.8)
        ax.grid(axis="y", alpha=0.23)
    finish(figure, axes, "regret_by_quota")
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    jobs = [(scenario, seed) for scenario in SCENARIOS for seed in range(scenario.repeats)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = iter(pool.map(run_replicate, jobs))
        trajectories = {}
        diagnostics = {}
        masks = {}
        failures = []
        for scenario in SCENARIOS:
            results, grouped, penalty, errors = zip(*(next(runs) for _ in range(scenario.repeats)))
            trajectories[scenario.name] = np.stack(results)
            diagnostics[scenario.name] = np.stack(grouped), np.stack(penalty)
            mask = np.array([not failure for failure in errors])
            masks[scenario.name] = mask
            failures.extend(error for errors_in_run in errors for error in errors_in_run)
            print(f"{scenario.name}: {mask.sum()}/{len(results)} matched completions", flush=True)

    same_group = trajectories["same_group"][..., -1].mean(axis=0)
    np.testing.assert_array_equal(same_group[:2], [[15.84375, 15.625], [3.671875, 85.3515625]])
    np.testing.assert_array_equal(diagnostics["same_group"][0], 0)
    np.testing.assert_array_equal(diagnostics["same_group"][1][0], np.arange(1, 257) / 2)
    np.testing.assert_array_equal(diagnostics["split_groups"][1], 0)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "trajectories.npz", **trajectories, **{
        f"{name}_{label}": series
        for name, pair in diagnostics.items()
        for label, series in zip(("grouped_set", "group_penalty"), pair)
    }, **{f"{name}_matched": mask for name, mask in masks.items()})
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    matched_trajectories = {name: series[masks[name]] for name, series in trajectories.items()}
    matched_diagnostics = {name: (grouped[masks[name]], penalty[masks[name]])
                           for name, (grouped, penalty) in diagnostics.items()}
    save_tables(args.output, matched_trajectories, matched_diagnostics)
    matplotlib_version = save_figures(args.output, matched_trajectories)
    source = Path(__file__).resolve().parent
    files = ("fixed_loss.py", "joint_ftrl.py", "limited_advice.py", "h_inf.py", "compare_regrets.py")
    with ZipFile(args.output / "sources.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(source / name, name)
    metadata = {
        "python": python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib_version,
        "algorithms": ALGORITHMS,
        "metrics": METRICS,
        "trajectory_axes": ("replicate", "algorithm", "metric", "round"),
        "diagnostic_axes": ("replicate", "round"),
        "learner_seed": "zero-based replicate index",
        "matrix_seed": "matrix_seed_start + replicate for stationary scenarios",
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "source_sha256": {name: sha256((source / name).read_bytes()).hexdigest() for name in files},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
