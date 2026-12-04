"""Threshold-based reward."""

from dataclasses import dataclass

import numpy as np

from .base import DEFAULT_DISTANCE_THRESHOLD, Reward


@dataclass(frozen=True)
class SparseReward(Reward):
    """Return zero within the distance threshold and minus one outside it."""

    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD

    def compute_reward(self, obs, info):
        if "grasp_success" in info:
            return -np.logical_not(info["grasp_success"]).astype(np.float32)
        distance = np.asarray(info["distance_m"])
        return -(distance > self.distance_threshold).astype(np.float32)
