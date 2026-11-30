"""Default Fetch observation encoder."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder


@dataclass(frozen=True)
class FetchGoalStateEncoder(StateEncoder):
    """Return the 25 Fetch features followed by the 3-vector from cube to target."""

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (28,)

    def encode(self, observation) -> np.ndarray:
        goal_delta = observation["desired_goal"] - observation["achieved_goal"]
        return np.concatenate((observation["observation"], goal_delta)).astype(np.float32)
