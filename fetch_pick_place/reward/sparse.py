# ── Reward math ──────────────────────────────────────────────────
# Let d = ||achieved_goal - desired_goal||_2 and tau = distance_threshold.
#
# When grasp_success is provided:
#   R = 0  if grasp_success is true
#   R = -1 if grasp_success is false
#
# Otherwise:
#   R = 0  if d <= tau
#   R = -1 if d > tau
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass

import numpy as np

from .base import DEFAULT_DISTANCE_THRESHOLD, Reward, goal_distance


@dataclass(frozen=True)
class SparseReward(Reward):
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD

    def compute_reward(self, achieved_goal, desired_goal, info):
        if "grasp_success" in info:
            return np.float32(not info["grasp_success"]) * -1.0
        distance = goal_distance(achieved_goal, desired_goal)
        return -(distance > self.distance_threshold).astype(np.float32)
