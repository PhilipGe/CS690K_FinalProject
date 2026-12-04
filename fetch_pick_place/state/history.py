"""Raw touch plus how the key touch readings changed over recent steps."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from .grasp import GraspStateEncoder
from ..env import TOUCH_HISTORY_FIELDS, TOUCH_HISTORY_WIDTH


@dataclass(frozen=True)
class TouchHistoryEncoder(StateEncoder):
    """Raw touch (34 values), then 1-step and 3-step changes in touch (46 values).

    The changes cover TOUCH_HISTORY_FIELDS (normal force, slip speed, actuator
    effort; right then left): current minus the previous step, then current minus
    three steps ago. The environment keeps the history and clears it on reset, so
    this encoder stays stateless.
    """

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (GraspStateEncoder().expected_shape[0] + 2 * TOUCH_HISTORY_WIDTH,)

    def encode(self, observation) -> np.ndarray:
        current = np.concatenate([observation[key] for key in TOUCH_HISTORY_FIELDS])
        history = observation["touch_history"]  # Oldest first.
        return np.concatenate([
            GraspStateEncoder().encode(observation),
            current - history[-1],
            current - history[0],
        ]).astype(np.float32)
