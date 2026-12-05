# ── Reward math ──────────────────────────────────────────────────
# Let a = achieved_goal, g = desired_goal, and d = ||a - g||_2.
#
#   R = -d
#       + 1  if grasp_success is present and true
#       + 0  if grasp_success is present and false
#
# The success flag therefore shifts the full distance-based reward by
# a unit bonus, while also leaving goal distance as a dense shaping term.
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass

import numpy as np

from .base import Reward, goal_distance


@dataclass(frozen=True)
class DenseReward(Reward):
    def compute_reward(self, achieved_goal, desired_goal, info):
        reward = -goal_distance(achieved_goal, desired_goal)
        if "grasp_success" in info:
            reward = reward + np.asarray(info["grasp_success"], dtype=np.float32)
        return reward
