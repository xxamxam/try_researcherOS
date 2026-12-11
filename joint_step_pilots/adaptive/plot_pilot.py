"""Plot the measured regrets and rate history from saved pilot trajectories."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from run_pilot import SCENARIOS


COLORS = {"fixed": "#5F6779", "adaptive": "#007984"}
LABELS = {"fixed": "Фиксированный шаг", "adaptive": "Адаптивный шаг"}
TITLES = {"constant": "Постоянные потери (0, 0, 1, 1)", "bernoulli": "Потери Бернулли"}


def means(runs, field, horizon):
    return [mean(run["rounds"][index][field] for run in runs) for index in range(horizon)]


def arrange(ax, horizon, ylabel):
    ax.set(xlim=(0, max(1, horizon)), xlabel="Раунд", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.grid(axis="y", color="#DDE3EA", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def add_lines(ax, pairs, metric, horizon):
    x = range(1, horizon + 1)
    if not horizon:
        ax.text(0.5, 0.5, "Общий префикс пуст", ha="center", transform=ax.transAxes)
        return
    if metric == "eta":
        adaptive = pairs["adaptive"]
        values = [[run["rounds"][index]["eta"] for run in adaptive] for index in range(horizon)]
        ax.fill_between(x, [min(row) for row in values], [max(row) for row in values],
                        color=COLORS["adaptive"], alpha=0.2, label="Диапазон адаптивного шага")
    for label, runs in pairs.items():
        linestyle = "--" if label == "fixed" else "-"
        series = means(runs, metric, horizon)
        if metric == "eta":
            ax.plot(x, series, linestyle, color=COLORS[label], linewidth=2, label=LABELS[label])
        else:
            ax.plot([0, *x], [0, *series], linestyle, color=COLORS[label], linewidth=2,
                    label=LABELS[label])


def plot(output, cases, filename, series, title):
    figure, axes = plt.subplots(len(cases), len(series), squeeze=False,
                               figsize=(6.25 * len(series), 0.75 + len(cases) * 2.85),
                               layout="constrained")
    figure.suptitle(title, fontsize=15)
    for row, case in zip(axes, cases):
        horizon = min(run["completed_rounds"] for runs in case["trajectories"].values() for run in runs)
        count = len(case["seeds"])
        for ax, (metric, ylabel) in zip(row, series):
            add_lines(ax, case["trajectories"], metric, horizon)
            arrange(ax, horizon, ylabel)
            coverage = f"{count} пар" if horizon == case["T"] else f"{count} пар, общий префикс {horizon}"
            ax.set_title(f'{TITLES[case["scenario"]]} · {coverage}', fontsize=11)
            if horizon:
                ax.legend(frameon=False, fontsize=8)
    figure.savefig(output / filename, dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", required=True)
    args = parser.parse_args()
    cases = [json.loads((args.input / f"{case}.trajectories.json").read_text(encoding="utf-8"))
             for case in args.scenarios]
    scope = "both" if len(cases) > 1 else cases[0]["scenario"]
    plot(args.input, cases, f"{scope}-regrets.png",
         [("expert_regret", "Регрет эксперта"), ("set_regret", "Регрет набора")],
         "Средние накопленные регреты")
    plot(args.input, cases, f"{scope}-eta.png", [("eta", "Шаг ηₜ")], "Шаг до выбора экспертов")


if __name__ == "__main__":
    main()
