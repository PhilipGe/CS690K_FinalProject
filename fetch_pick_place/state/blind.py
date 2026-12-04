"""Proprioception-only encoder: no touch and no object information."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from .features import PROPRIOCEPTION_SIZE, proprioception


@dataclass(frozen=True)
class BlindStateEncoder(StateEncoder):
    """Gripper position and velocity, finger positions and velocities (10 values)."""

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (PROPRIOCEPTION_SIZE,)

    def encode(self, observation) -> np.ndarray:
        return proprioception(observation).astype(np.float32)
