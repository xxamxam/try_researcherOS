"""Reject malformed failure and phase records."""
from copy import deepcopy
from runner import run
from summary import validate_status

matrix = [[0, 1, 1, 0]] * 2 + [[1, 0, 0, 1]] * 3
base = run(matrix, 2, 0, "fixed", inject=(2, "update_started"))


def rejected(value):
    try:
        validate_status(value, 5, 4)
    except AssertionError:
        return
    raise AssertionError("Malformed status was accepted")


out_of_range = deepcopy(base)
out_of_range["failure"]["round"] = 6
rejected(out_of_range)
wrong_expert = deepcopy(base)
wrong_expert["failure"].update(reason="accumulated loss must be finite", expert=99)
rejected(wrong_expert)
wrong_phase = deepcopy(base)
wrong_phase["failure"].update(reason="weight must be positive and finite", expert=0)
rejected(wrong_phase)
duplicate = deepcopy(base)
duplicate["events"].insert(0, duplicate["events"][0])
rejected(duplicate)
for value in (True, 0.5, None):
    invalid = deepcopy(base)
    invalid["failure"].update(reason="accumulated loss must be finite", expert=value)
    rejected(invalid)
invalid_round = run(matrix, 2, 0, "fixed", inject=(1, "probabilities"))
invalid_round["failure"]["round"] = True
rejected(invalid_round)
invalid_variant = run(matrix, 2, 0, "limited", inject=(2, "update_started"))
invalid_variant["failure"].update(reason="accumulated loss must be finite", expert=0)
rejected(invalid_variant)
empty = run(matrix, 2, 0, "fixed")
empty["failure"] = {}
empty["complete"] = False
rejected(empty)
print("Malformed status checks passed")
