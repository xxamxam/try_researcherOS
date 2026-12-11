"""Plot the two registered monitoring figures from recorded pilot data."""
from itertools import chain
import json
from pathlib import Path
from statistics import fmean
from math import ceil, floor

from PIL import Image, ImageDraw, ImageFont

RESULTS = Path(__file__).resolve().parent / "results"
WIDTH = 1420
COLORS = {"fixed": "#1d629f", "time": "#ae401e"}
SCENARIOS = {"constant": "Постоянные потери", "bernoulli": "Потери Бернулли"}
LABELS = {"fixed": "Фиксированный шаг", "time": "Шаг по номеру раунда"}
FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
REGULAR = ImageFont.truetype(FONT_REGULAR, 21)
BOLD = ImageFont.truetype(FONT_BOLD, 24)
TITLE = ImageFont.truetype(FONT_BOLD, 35)
INK = "#182d40"
MUTED = "#46586c"


def series(runs, key):
    return {
        name: [fmean(values) for values in zip(*[
            [row[key] for row in run["rounds"]] for run in runs if run["variant"] == name
        ])]
        for name in LABELS
    }


def canvas(title, info, height):
    image = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((54, 28), title, fill=INK, font=TITLE)
    draw.text((56, 78), info, fill=MUTED, font=REGULAR)
    for x, name in zip((56, 374), LABELS):
        draw.line((x, 122, x + 31, 122), fill=COLORS[name], width=5)
        draw.text((x + 43, 122), LABELS[name], fill=INK, font=REGULAR, anchor="lm")
    return image, draw


def panel(draw, x, y, title, traces, ticks, tick_label):
    left, right, top, bottom = x + 61, x + 630, y + 51, y + 294
    draw.text((x + 14, y), title, fill=INK, font=BOLD)
    lower, upper = ticks[0], ticks[-1]

    def point(round_number, value):
        return (
            left + (round_number - 1) / 127 * (right - left),
            bottom - (value - lower) / (upper - lower) * (bottom - top),
        )

    for tick in ticks:
        _, height = point(1, tick)
        draw.line((left, height, right, height), fill="#dce5ed", width=2)
        draw.text((left - 9, height), tick_label(tick), fill=MUTED, font=REGULAR, anchor="rm")
    for t in (1, 32, 64, 96, 128):
        horizontal, _ = point(t, lower)
        draw.line((horizontal, bottom, horizontal, bottom + 5), fill=MUTED, width=2)
        draw.text((horizontal, bottom + 9), str(t), fill=MUTED, font=REGULAR, anchor="mt")
    draw.line((left, top, left, bottom, right, bottom), fill=MUTED, width=2)
    draw.text(((left + right) / 2, bottom + 43), "Раунд", fill=MUTED, font=REGULAR, anchor="mm")
    for variant, trace in traces.items():
        draw.line([point(t, v) for t, v in enumerate(trace, 1)], fill=COLORS[variant], width=4)


def main():
    runs = {name: json.loads((RESULTS / f"{name}_trajectories.json").read_text()) for name in SCENARIOS}
    assert all(run["complete"] for group in runs.values() for run in group), "Plot coverage must match the caption"
    metrics = {"predictor_regret": "Регрет эксперта", "set_regret": "Регрет набора"}
    curves = {(name, metric): series(group, metric) for name, group in runs.items() for metric in metrics}
    values = list(chain.from_iterable(trace for group in curves.values() for trace in group.values()))
    ticks = list(range(10 * floor(min(0, min(values)) / 10), 10 * ceil(max(values) / 10) + 1, 10))
    figure, draw = canvas(
        "Накопленные регреты в пилоте Joint FTRL",
        "Средние по 12 полным повторам для каждого варианта и матрицы. Ось Y — регрет в единицах потерь.",
        915,
    )
    for column, (name, scenario) in enumerate(SCENARIOS.items()):
        for row, (metric, label) in enumerate(metrics.items()):
            panel(draw, 45 + 694 * column, 158 + 376 * row, f"{scenario} · {label}",
                  curves[(name, metric)], ticks, str)
    figure.save(RESULTS / "regrets.png")

    figure, draw = canvas(
        "Общий шаг обучения η(t) в пилоте Joint FTRL",
        "Шаг вычисляется до раунда. У каждого варианта одна кривая для всех 12 повторов.",
        540,
    )
    for column, (name, scenario) in enumerate(SCENARIOS.items()):
        panel(draw, 45 + 694 * column, 158, scenario, series(runs[name], "eta"),
              [0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda x: f"{x:.1f}".replace(".", ","))
    figure.save(RESULTS / "eta.png")


if __name__ == "__main__":
    main()
