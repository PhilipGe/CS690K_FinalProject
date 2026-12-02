"""Distance-based reward."""

from dataclasses import dataclass

import numpy as np

from .base import Reward, goal_distance


@dataclass(frozen=True)
class DenseReward(Reward):
    """Reward the negative Euclidean distance to the goal."""

    def compute_reward(self, achieved_goal, desired_goal, info):
        reward = -goal_distance(achieved_goal, desired_goal)
        if "grasp_success" in info:
            reward = reward + np.asarray(info["grasp_success"], dtype=np.float32)
        return reward
