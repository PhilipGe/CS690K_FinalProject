# ── Reward geometry ───────────────────────────────────────────────
# Let a = achieved_goal and g = desired_goal.
#
#   d = ||a - g||_2 = sqrt(sum_i (a_i - g_i)^2)
#
# This Euclidean distance is the shared signal used by dense rewards,
# sparse thresholds, and grasp-reward fallbacks.
# ─────────────────────────────────────────────────────────────────

from abc import ABC, abstractmethod

import numpy as np

DEFAULT_DISTANCE_THRESHOLD = 0.05


def goal_distance(achieved_goal, desired_goal):
    return np.linalg.norm(achieved_goal - desired_goal, axis=-1)


class Reward(ABC):
    @abstractmethod
    def compute_reward(self, achieved_goal, desired_goal, info):
        raise NotImplementedError
