"""Observation encoder for grasps guided by proprioception and raw touch."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from .features import PROPRIOCEPTION_SIZE, proprioception
from ..tactile import FINGER_FEEDBACK_SHAPES

RAW_TOUCH_SIZE = sum(int(np.prod(shape)) for shape in FINGER_FEEDBACK_SHAPES.values())


@dataclass(frozen=True)
class GraspStateEncoder(StateEncoder):
    """Raw touch: proprioception, then all 24 pad feedback values (34 values).

    Indices 10-33 follow FINGER_FEEDBACK_SHAPES order, right finger before left:
    normal force, shear force, slip speed, contact position (xyz per pad), contact
    normal (xyz per pad), tip/proximal zone load per pad, actuator effort.
    """

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (PROPRIOCEPTION_SIZE + RAW_TOUCH_SIZE,)

    def encode(self, observation) -> np.ndarray:
        feedback = [observation[key].ravel() for key in FINGER_FEEDBACK_SHAPES]
        return np.concatenate([proprioception(observation)] + feedback).astype(np.float32)
