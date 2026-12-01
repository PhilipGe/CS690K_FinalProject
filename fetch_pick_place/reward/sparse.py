"""Threshold-based reward."""

from dataclasses import dataclass

import numpy as np

from .base import DEFAULT_DISTANCE_THRESHOLD, Reward, goal_distance


@dataclass(frozen=True)
class SparseReward(Reward):
    """Return zero within the distance threshold and minus one outside it."""

    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD

    def compute_reward(self, achieved_goal, desired_goal, info):
        if "grasp_success" in info:
            return np.float32(not info["grasp_success"]) * -1.0
        distance = goal_distance(achieved_goal, desired_goal)
        return -(distance > self.distance_threshold).astype(np.float32)
