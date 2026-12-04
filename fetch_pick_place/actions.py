"""Grasp decisions use Gymnasium OneOf indices and a parameterless LIFT."""

ADJUST = 0
LIFT = 1
# Rollout storage holds four pre-tanh movement values and one binary decision.
PACKED_ACTION_DIM = 5


def unpack_grasp_action(packed):
    if packed[-1] == LIFT:
        return LIFT, ()
    if packed[-1] == ADJUST:
        return ADJUST, packed[:-1]
    raise ValueError("A grasp policy must emit a binary ADJUST/LIFT decision")
