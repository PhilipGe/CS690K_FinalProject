"""Observation encoder for grasps guided by proprioception and touch."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from ..tactile import FINGER_FEEDBACK_SHAPES


@dataclass(frozen=True)
class GraspStateEncoder(StateEncoder):
    """Gripper XYZ, XYZ velocity, finger positions and velocities, then pad feedback."""

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (34,)

    def encode(self, observation) -> np.ndarray:
        fetch = observation["observation"]
        proprioception = [fetch[:3], fetch[20:23], fetch[9:11], fetch[23:25]]
        feedback = [observation[key].ravel() for key in FINGER_FEEDBACK_SHAPES]
        return np.concatenate(proprioception + feedback).astype(np.float32)
