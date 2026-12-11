"""Build endpoint, pair, prefix and plot artifacts from audited trajectories."""
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare_regrets import SCENARIOS
from runner import VARIANTS
from summary import summarize

OUT = Path(__file__).with_name("results")
LABELS = ("Joint: фиксированный", "Joint: по раунду", "Joint: адаптивный", "LimitedAdvice", "H-INF")


def interval(values):
    n = len(values)
    if not n:
        return (None, None, None)
    mean = float(np.mean(values))
    if n == 1:
        return (mean, None, None)
    half = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(n)
    return (mean, mean-half, mean+half)


def main():
    statuses = json.loads((OUT / "statuses.json").read_text())
    endpoint_rows, prefix_rows, curve_data = [], [], {}
    with np.load(OUT / "trajectories.npz") as archive:
        for scenario in SCENARIOS:
            a = archive[scenario.name]
            mask = archive[scenario.name + "_matched"]
            matching = a[mask]
            counts = [sum(row[j]["complete"] for row in statuses[scenario.name]) for j in range(5)]
            for j, v in enumerate(VARIANTS):
                for metric in range(2):
                    endpoint_rows.append((scenario.name, scenario.repeats, len(matching), v, "", counts[j], ("expert", "set")[metric], *interval(matching[:, j, metric, -1])))
            for left, right in combinations(range(5), 2):
                for metric in range(2):
                    endpoint_rows.append((scenario.name, scenario.repeats, len(matching), VARIANTS[left], VARIANTS[right], "", ("expert", "set")[metric], *interval(matching[:, left, metric, -1] - matching[:, right, metric, -1])))
            curve_data[scenario.name] = matching.copy()
            if any(not x["complete"] for row in statuses[scenario.name] for x in row):
                runs = []
                for seed in range(scenario.repeats):
                    with gzip.open(OUT / "runs" / scenario.name / f"{seed:03d}.json.gz", "rt") as f:
                        runs.append(json.load(f)["runs"])
                summary = summarize([scenario.losses(seed) for seed in range(scenario.repeats)], scenario.quota, runs)
                pre = summary["prefix"]
                for j, v in enumerate(VARIANTS):
                    values = pre["means"][j] if pre["means"] is not None else (None, None)
                    prefix_rows.append((scenario.name, v, pre["length"], pre["replicates"], *values))
    for filename, header, rows in (
        ("endpoints.csv", ("scenario", "attempts", "matched", "variant", "reference", "completed", "metric", "mean", "ci_low", "ci_high"), endpoint_rows),
        ("prefix.csv", ("scenario", "variant", "length", "replicates", "expert", "set"), prefix_rows)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f); writer.writerow(header); writer.writerows(rows)

    colors = ("#1764a0", "#e37a1f", "#26996d", "#a4315a", "#6e5d9c")
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), layout="constrained")
    for i, name in enumerate(("same_group", "split_groups", "stationary_m2", "switch")):
        scenario = next(s for s in SCENARIOS if s.name == name)
        values = curve_data[name]
        for metric in range(2):
            ax = axes[i, metric]
            ax.set_title(f"{scenario.title} · {'эксперт' if metric == 0 else 'набор'} · n={len(values)}")
            if not len(values):
                ax.text(.5, .5, "Нет общих завершённых повторов", ha="center", transform=ax.transAxes)
                continue
            for j in range(5):
                y = values[:, j, metric, :]
                avg = np.mean(y, axis=0)
                ax.plot(np.arange(1, scenario.horizon + 1), avg, color=colors[j], label=LABELS[j])
                if len(y) > 1:
                    half = 1.96 * np.std(y, axis=0, ddof=1) / np.sqrt(len(y))
                    ax.fill_between(np.arange(1, scenario.horizon + 1), avg-half, avg+half, color=colors[j], alpha=.12)
            if name == "switch": ax.axvline(128, color="gray", linestyle=":")
            ax.set_xlabel("Раунд"); ax.grid(alpha=.2)
    h, l = axes[0, 0].get_legend_handles_labels()
    if h: fig.legend(h, l, loc="outside lower center", ncol=3)
    fig.savefig(OUT / "regret_curves.png", dpi=150); fig.savefig(OUT / "regret_curves.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for metric, ax in enumerate(axes):
        for j in range(5):
            for i, q in enumerate((1, 2, 4, 8)):
                vals = curve_data[f"stationary_m{q}"][:, j, metric, -1]
                avg, lo, hi = interval(vals)
                if avg is not None:
                    err = None if lo is None else [[avg-lo], [hi-avg]]
                    ax.errorbar(i + (j-2)*.12, avg, yerr=err, marker="o", color=colors[j], capsize=3, label=LABELS[j] if i == 0 else None)
        ax.set_xticks(range(4), [f"{q}\nn={len(curve_data[f'stationary_m{q}'])}" for q in (1, 2, 4, 8)])
        ax.set_title("Регрет эксперта" if metric == 0 else "Регрет набора"); ax.set_xlabel("Квота M"); ax.grid(alpha=.2)
    h, l = axes[0].get_legend_handles_labels()
    if h: fig.legend(h, l, loc="outside lower center", ncol=3)
    fig.savefig(OUT / "regret_by_quota.png", dpi=150); fig.savefig(OUT / "regret_by_quota.pdf"); plt.close(fig)
    print(f"Saved {len(endpoint_rows)} endpoint rows and {len(prefix_rows)} prefix rows")


if __name__ == "__main__":
    main()
