"""Render section 5 tables and per-configuration comparisons from endpoint CSV."""
import csv
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("results")
NAMES = {"fixed": "Joint FTRL: фиксированный", "time": "Joint FTRL: по раунду",
         "adaptive": "Joint FTRL: адаптивный", "limited": "LimitedAdvice", "hinf": "H-INF"}
SCENARIOS = {"same_group": "Лучшие в одной группе", "split_groups": "Лучшие в разных группах",
             "switch": "Смена лидера", **{f"stationary_m{m}": f"Бернулли, M={m}" for m in (1, 2, 4, 8)}}


def fmt(value):
    return f"{float(value):.2f}".replace(".", ",").replace("-", "−")


def estimate(row):
    if not row["mean"]: return "нет данных"
    if not row["ci_low"]: return fmt(row["mean"]) + " (без интервала)"
    return f"{fmt(row['mean'])} [{fmt(row['ci_low'])}; {fmt(row['ci_high'])}]"


def main():
    with (OUT / "endpoints.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = {(r["scenario"], r["variant"], r["reference"], r["metric"]): r for r in rows}
    statuses = json.loads((OUT / "statuses.json").read_text())
    text = ["## 5. Сравнение пяти вариантов", "", "### 5.1. Результаты", "",
            "В таблицах приведены средние регреты и парные разности с приближёнными 95%-ми интервалами по общим завершённым повторам. В каждой паре из первого варианта вычтен второй; слева указан регрет эксперта, справа — регрет набора. Доля завершений вычислена по всем попыткам варианта.", ""]
    for sc, title in SCENARIOS.items():
        samples = statuses[sc]
        matched = index[(sc, "fixed", "", "expert")]["matched"]
        text += [f"**{title}: общих завершённых повторов {matched}/{len(samples)}.**", "", "| Вариант или разность | Регрет эксперта [95% ДИ] | Регрет набора [95% ДИ] | Завершено |", "| --- | ---: | ---: | ---: |"]
        for variant in NAMES:
            a, b = [index[(sc, variant, "", m)] for m in ("expert", "set")]
            text.append(f"| {NAMES[variant]} | {estimate(a)} | {estimate(b)} | {a['completed']}/{len(samples)} |")
        variants = list(NAMES)
        for i, left in enumerate(variants):
            for right in variants[i+1:]:
                a, b = [index[(sc, left, right, m)] for m in ("expert", "set")]
                text.append(f"| {NAMES[left]} − {NAMES[right]} | {estimate(a)} | {estimate(b)} | — |")
        text += [""]
    text += ["При остановках диагностика использует все повторы на общем префиксе L; эталоны каждого повтора выбираются по его первым L раундам.", "", "| Конфигурация | Вариант | L | Повторов | Регрет эксперта | Регрет набора |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    with (OUT / "prefix.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text.append(f"| {SCENARIOS[r['scenario']]} | {NAMES[r['variant']]} | {r['length']} | {r['replicates']} | {fmt(r['expert']) if r['expert'] else 'недоступно'} | {fmt(r['set']) if r['set'] else 'недоступно'} |")
    text += ["", "![Средние накопленные регреты пяти вариантов](assets/five_algorithm_comparison/regret_curves.png)", "", "Рисунок 3. Средние накопленные регреты и поточечные приближённые 95%-е интервалы при M=2. Вертикальная линия показывает смену потерь. [PDF](assets/five_algorithm_comparison/regret_curves.pdf).", "", "![Итоговые регреты пяти вариантов при разных квотах](assets/five_algorithm_comparison/regret_by_quota.png)", "", "Рисунок 4. Итоговые регреты и интервалы на потерях Бернулли. Под квотой указано число общих завершённых повторов. [PDF](assets/five_algorithm_comparison/regret_by_quota.pdf).", "", "### 5.2. Выводы", "", "Ниже приведены парные разности «новый вариант минус фиксированный Joint FTRL» и интервалы по обеим метрикам. Отрицательный знак означает меньший средний регрет нового варианта; интервал, включающий ноль, отмечен отдельно.", ""]
    for sc, title in SCENARIOS.items():
        text += [f"**{title}.**"]
        for variant in ("time", "adaptive"):
            # CSV has fixed minus variant; reverse both interval bounds.
            pieces = []
            for metric, label in (("expert", "эксперта"), ("set", "набора")):
                row = index[(sc, "fixed", variant, metric)]
                if not row["mean"]:
                    pieces.append(f"регрет {label}: недоступен"); continue
                mean = -float(row["mean"])
                low = -float(row["ci_high"]) if row["ci_high"] else None
                high = -float(row["ci_low"]) if row["ci_low"] else None
                sign = "отрицательная" if mean < 0 else "положительная" if mean > 0 else "нулевая"
                val = fmt(mean) + (f" [{fmt(low)}; {fmt(high)}]" if low is not None else " (без интервала)")
                includes = "; интервал включает ноль" if low is not None and low <= 0 <= high else ""
                pieces.append(f"регрет {label}: {sign} разность {val}{includes}")
            completed = sum(row[list(NAMES).index(variant)]["complete"] for row in statuses[sc])
            text.append(f"- {NAMES[variant]}: " + "; ".join(pieces) + f". Завершено {completed}/{len(statuses[sc])}.")
        for metric, label in (("expert", "эксперта"), ("set", "набора")):
            vals = [(v, index[(sc, v, "", metric)]["mean"]) for v in NAMES]
            if not vals[0][1]:
                text.append(f"- Минимум регрета {label}: сравнение недоступно.")
            else:
                best = min(float(x) for _, x in vals)
                names = [NAMES[v] for v, x in vals if float(x) == best]
                text.append(f"- Минимальный средний регрет {label}: {', '.join(names)} ({fmt(best)}).")
        text.append("")
    (OUT / "section5.md").write_text("\n".join(text) + "\n")
    print("Rendered section5.md")


if __name__ == "__main__": main()
