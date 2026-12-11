"""Run and audit the prespecified five variants after the saved preflight checks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare_regrets import SCENARIOS
from audit import audit
from runner import VARIANTS, run


def one(job):
    scenario, seed, output = job
    matrix = scenario.losses(seed)
    results = [run(matrix, scenario.quota, seed, v) for v in VARIANTS]
    checks = [audit(matrix, scenario.quota, r) for r in results]
    path = Path(output) / "runs" / scenario.name / f"{seed:03d}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"scenario": scenario.name, "seed": seed, "runs": results, "audit": checks}, f, separators=(",", ":"), allow_nan=False)
    series = np.full((5, 2, scenario.horizon), np.nan)
    for j, r in enumerate(results):
        n = r["recorded_actions"]
        series[j, 0, :n] = r["expert_regret"]
        series[j, 1, :n] = r["set_regret"]
    return series, [{key: r[key] for key in ("variant", "complete", "recorded_actions", "successful_updates", "failure")} for r in results], checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    pilot = json.loads((ROOT / "five_algorithm_comparison/pilot_checks.json").read_text())
    baseline = json.loads((ROOT / "five_algorithm_comparison/baseline_checks.json").read_text())
    diagnostic = json.loads((ROOT / "five_algorithm_comparison/diagnostic_checks.json").read_text())
    assert len(pilot["checks"]) == 4 and all(x["violations"] == 0 and x["rounds"] == 1536 for x in pilot["checks"])
    assert len(baseline) == 7 and all(x["violations"] == 0 for x in baseline)
    assert len(diagnostic) == 3 and all(x["violations"] == 0 for x in diagnostic.values())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print('started', datetime.now(timezone.utc).isoformat(), flush=True)
    series, statuses, audit_summary = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for scenario in SCENARIOS:
            data = list(pool.map(one, [(scenario, seed, str(output)) for seed in range(scenario.repeats)]))
            series[scenario.name] = np.stack([d[0] for d in data])
            statuses[scenario.name] = [d[1] for d in data]
            phase_totals = {v: Counter() for v in VARIANTS}
            check_totals = {v: Counter() for v in VARIANTS}
            for _, _, checks in data:
                for v, c in zip(VARIANTS, checks):
                    phase_totals[v].update(c["event_counts"])
                    check_totals[v].update(c["counts"])
            masks = np.array([all(r["complete"] for r in row) for row in statuses[scenario.name]])
            series[scenario.name + "_matched"] = masks
            audit_summary[scenario.name] = {"attempts": len(data) * 5, "matched": int(masks.sum()),
                                            "events": phase_totals, "checks": check_totals, "violations": 0}
            print(scenario.name, 'matched', masks.sum(), 'of', len(masks), flush=True)
            (output / "audit.partial.json").write_text(json.dumps(audit_summary, indent=2) + "\n")
    np.savez_compressed(output / "trajectories.npz", **series)
    (output / "statuses.json").write_text(json.dumps(statuses, indent=2, allow_nan=False) + "\n")
    (output / "audit.json").write_text(json.dumps(audit_summary, indent=2) + "\n")
    code = [*Path(__file__).resolve().parent.glob("*.py"), *(ROOT / n for n in ("joint_ftrl.py", "fixed_loss.py", "compare_regrets.py", "limited_advice.py", "h_inf.py"))]
    (output / "metadata.json").write_text(json.dumps({"variants": VARIANTS, "scenarios": [asdict(x) for x in SCENARIOS],
        "python": sys.version, "numpy": np.__version__, "source_sha256": {str(x.relative_to(ROOT)): sha256(x.read_bytes()).hexdigest() for x in code},
        "finished_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    print('finished', datetime.now(timezone.utc).isoformat(), flush=True)


if __name__ == "__main__":
    main()
