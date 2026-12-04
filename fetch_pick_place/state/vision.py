"""Simulated perfect vision: exact object pose and identity, but no touch."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .base import StateEncoder
from .features import PROPRIOCEPTION_SIZE, proprioception

NUM_OBJECT_TYPES = 6
VISION_SIZE = 3 + 6 + 3 + 3 + NUM_OBJECT_TYPES + 3


@dataclass(frozen=True)
class VisionStateEncoder(StateEncoder):
    """Proprioception plus object state in the gripper frame (34 values).

    Object features, in order:
      0-2    object centre minus grip site
      3-8    object orientation: first two columns of its rotation matrix (continuous,
             unlike roll/pitch/yaw, which jump at +-180 degrees)
      9-11   object linear velocity relative to the gripper (per control step)
      12-14  object angular velocity (per control step)
      15-20  object type one-hot (cube, sphere, cylinder, capsule, ellipsoid, prism)
      21-23  object geom size parameters (meaning depends on the type)
    """

    @property
    def expected_shape(self) -> Tuple[int, ...]:
        return (PROPRIOCEPTION_SIZE + VISION_SIZE,)

    def encode(self, observation) -> np.ndarray:
        fetch = observation["observation"]
        to_gripper = np.asarray(observation["gripper_rotation"]).T
        rotation = to_gripper @ np.asarray(observation["object_rotation"])
        identity = np.zeros(NUM_OBJECT_TYPES)
        identity[int(observation["object_index"])] = 1.0
        vision = np.concatenate([
            to_gripper @ fetch[6:9],
            rotation[:, 0],
            rotation[:, 1],
            to_gripper @ fetch[14:17],
            to_gripper @ fetch[17:20],
            identity,
            observation["object_size"],
        ])
        return np.concatenate([proprioception(observation), vision]).astype(np.float32)
