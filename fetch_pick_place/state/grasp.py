"""Observation encoder for shape-conditioned grasp policies."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from ..env import NUM_OBJECTS


@dataclass(frozen=True)
class GraspStateEncoder(StateEncoder):
    """Append a one-hot shape identity to the 25 Fetch observation features."""

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (25 + NUM_OBJECTS,)

    def encode(self, observation) -> np.ndarray:
        shape = np.zeros(NUM_OBJECTS, dtype=np.float32)
        shape[int(observation["object_index"])] = 1.0
        return np.concatenate((observation["observation"], shape)).astype(np.float32)
