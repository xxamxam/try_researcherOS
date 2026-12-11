"""Check every achieved phase using reconstructed expectations and loss matrices."""
import math
from collections import Counter
from fractions import Fraction

from summary import validate_status

TOL = 1e-10


def audit(matrix, quota, result):
    tmax, k = len(matrix), len(matrix[0])
    validate_status(result, tmax, k)
    rank = sorted(range(k), key=lambda x: (math.fsum(row[x] for row in matrix), x))
    best, subset = rank[0], rank[:quota]
    events = {tuple(event) for event in result["events"]}
    keys, counts = set(), Counter()
    v = expert = group = 0.0
    joint = result["variant"] in ("fixed", "time", "adaptive")
    for rec in result["records"]:
        t = rec["round"]
        def checked(label):
            key = (t, label)
            assert key not in keys
            keys.add(key)
            counts[label] += 1

        if (t, "step") in events:
            denom = {"fixed": tmax, "time": t, "adaptive": 1 + v}[result["variant"]]
            eta = math.sqrt(2 * math.log(k) / (k * denom)) if k > 1 else 1.0
            assert abs(eta - rec["eta"]) <= TOL
            checked("step")
        if (t, "probabilities") in events:
            p, q = [[Fraction(x) for x in rec[name]] for name in ("p", "q")]
            assert len(p) == len(q) == k
            assert abs(float(sum(p)) - 1) <= TOL and abs(float(sum(q)) - quota) <= TOL
            assert all(-TOL <= float(a) <= 1 + TOL and -TOL <= float(b) <= 1 + TOL
                       and float(a) <= float(b) + TOL for a, b in zip(p, q))
            checked("probabilities")
        if (t, "action") in events:
            action = rec["action"]
            selected = action["experts"]
            assert len(selected) == len(set(selected)) == quota
            assert action["predictor"] in selected and all(0 <= x < k for x in selected)
            if result["variant"] == "hinf":
                size, extra = divmod(k, quota)
                start = 0
                for i in range(quota):
                    end = start + size + (i < extra)
                    assert sum(start <= x < end for x in selected) == 1
                    start = end
            checked("action")
        if (t, "observations") in events:
            feedback = rec["feedback"]
            assert sorted(x for x, _ in feedback) == sorted(selected)
            assert all(abs(loss - matrix[t-1][x]) <= TOL for x, loss in feedback)
            expert += matrix[t-1][action["predictor"]] - matrix[t-1][best]
            group += (math.fsum(matrix[t-1][x] for x in selected) - math.fsum(matrix[t-1][x] for x in subset)) / quota
            assert abs(expert - result["expert_regret"][t-1]) <= TOL
            assert abs(group - result["set_regret"][t-1]) <= TOL
            if quota == 1:
                assert abs(expert - group) <= TOL
            if quota == k:
                assert abs(group) <= TOL
            checked("observations")
            v += math.fsum(loss for _, loss in feedback) / quota
        if joint and (t, "update_started") in events:
            assert rec["q"] == rec["update_q"]
            checked("update_q")
    required = {"step": "step", "probabilities": "probabilities", "action": "action",
                "observations": "observations"}
    if joint:
        required["update_started"] = "update_q"
    expected = {(t, label) for t, phase in result["events"] for source, label in required.items() if phase == source}
    assert keys == expected
    return {"counts": dict(counts), "violations": 0, "event_counts": dict(Counter(phase for _, phase in result["events"]))}
