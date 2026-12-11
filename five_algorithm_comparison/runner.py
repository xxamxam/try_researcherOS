"""Round-level runner for the five-way comparison; preflight remains mandatory."""
import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fixed_loss import FixedLossEnvironment
from h_inf import HINF
from joint_ftrl import JointFTRL
from limited_advice import LimitedAdvice
from pilot_check import VariableJointFTRL

VARIANTS = ("fixed", "time", "adaptive", "limited", "hinf")
JOINT_PHASES = ("step", "probabilities", "action", "observations", "update_started", "update_succeeded")
OTHER_PHASES = ("action", "observations", "update_started", "update_succeeded")
FAILURE = re.compile(r"Round (\d+), expert (\d+): (weight must be positive and finite|loss estimate must be finite|accumulated loss must be finite)\.")


def run(matrix, quota, seed, variant, inject=None):
    horizon, k = len(matrix), len(matrix[0])
    if variant == "fixed":
        learner = JointFTRL(k, quota, horizon=horizon, seed=seed)
    elif variant in ("time", "adaptive"):
        learner = VariableJointFTRL(k, quota, horizon=horizon, seed=seed, rule=variant)
    elif variant == "limited":
        learner = LimitedAdvice(k, quota, seed=seed)
    elif variant == "hinf":
        learner = HINF(k, quota, horizon, seed=seed)
    else:
        raise ValueError("Unknown variant")
    joint = variant in VARIANTS[:3]
    env = FixedLossEnvironment(matrix, quota)
    events, records, failure = [], [], None
    successful = 0
    for t in range(1, horizon + 1):
        record = {"round": t}
        phase = "step" if joint else "action"
        try:
            if joint:
                record["eta"] = learner.learning_rate
                events.append((t, "step"))
                phase = "probabilities"
                if inject == (t, phase):
                    raise InjectedFailure(phase)
                p, q = learner.probabilities()
                record["p"] = [str(x) for x in p]
                record["q"] = [str(x) for x in q]
                events.append((t, "probabilities"))
            phase = "action"
            action = learner.choose()
            record["action"] = asdict(action)
            events.append((t, "action"))
            if joint:
                record["update_q"] = [str(x) for x in learner._pending[1]]
            phase = "observations"
            feedback = env.step(action)
            record["feedback"] = feedback
            events.append((t, "observations"))
            phase = "update_started"
            events.append((t, "update_started"))
            if inject == (t, phase):
                raise InjectedFailure(phase)
            learner.observe(feedback)
            successful += 1
            events.append((t, "update_succeeded"))
        except InjectedFailure as err:
            failure = {"round": t, "phase": phase, "reason": str(err), "expert": None}
        except ValueError as err:
            match = FAILURE.fullmatch(str(err))
            if not joint or not match or int(match[1]) != t:
                raise
            expected_phase = "probabilities" if match[3] == "weight must be positive and finite" else "update_started"
            if phase != expected_phase or not 0 <= int(match[2]) < k:
                raise
            failure = {"round": t, "phase": phase, "reason": match[3], "expert": int(match[2])}
        records.append(record)
        if failure:
            break
    evaluation = env.evaluate()
    return {"variant": variant, "seed": seed, "complete": successful == horizon and failure is None,
            "successful_updates": successful, "recorded_actions": len(env.history), "failure": failure,
            "events": events, "records": records,
            "expert_regret": evaluation.predictor_regret, "set_regret": evaluation.set_regret}


class InjectedFailure(Exception):
    pass
