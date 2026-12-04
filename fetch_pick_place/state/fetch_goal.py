"""Default Fetch observation encoder."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .. import FETCH_OBSERVATION_SIZE
from .base import StateEncoder


@dataclass(frozen=True)
class FetchGoalStateEncoder(StateEncoder):
    """Return the Fetch features followed by the 3-vector from cube to target."""

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (FETCH_OBSERVATION_SIZE + 3,)

    def encode(self, observation) -> np.ndarray:
        goal_delta = observation["desired_goal"] - observation["achieved_goal"]
        return np.concatenate((observation["observation"], goal_delta)).astype(np.float32)
