"""Distance-based reward."""

from dataclasses import dataclass

import numpy as np

from .base import Reward


@dataclass(frozen=True)
class DenseReward(Reward):
    """Reward the negative Euclidean distance to the goal."""

    def compute_reward(self, obs, info):
        reward = -np.asarray(info["distance_m"])
        if "grasp_success" in info:
            reward = reward + np.asarray(info["grasp_success"], dtype=np.float32)
        return reward
