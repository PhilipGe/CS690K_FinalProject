# ── Reward math ──────────────────────────────────────────────────
# Let f_L, f_R = left/right finger forces, f_t = target_force,
# and f_max = max_force.
#
# Force quality:
#   Q  = sqrt(min(f_L/f_t, 1) · min(f_R/f_t, 1))
#   B  = min(f_L, f_R) / (max(f_L, f_R) + 1e-6)
#
# Excess-force penalty:
#   O  = max(0, max(f_L, f_R) - f_max) / f_max
#
# Combined:
#   R = Q
#       + w_b · B
#       - w_o · O
#       + success_bonus   if grasp_success
#       - 0.5             elif grasp_done
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .grasp_metrics import contact_quality, distance_fallback, force_signals, overload


@dataclass(frozen=True)
class ForceAwareReward(Reward):
    target_force: float = 600.0
    max_force: float = 1500.0
    balance_weight: float = 0.5
    overload_weight: float = 0.5
    success_bonus: float = 2.0

    def __post_init__(self):
        if self.target_force <= 0 or self.max_force <= self.target_force:
            raise ValueError("max_force must be greater than a positive target_force")
        if min(self.balance_weight, self.overload_weight, self.success_bonus) < 0:
            raise ValueError("Reward weights and success_bonus must be nonnegative")

    def compute_reward(self, achieved_goal, desired_goal, info):
        forces = force_signals(info)
        if forces is None:
            return distance_fallback(achieved_goal, desired_goal)
        left, right = forces
        bilateral, balance = contact_quality(left, right, self.target_force)
        reward = (
            bilateral
            + self.balance_weight * balance
            - self.overload_weight * overload(left, right, self.max_force)
        )
        if info.get("grasp_success"):
            reward += self.success_bonus
        elif info.get("grasp_done"):
            reward -= 0.5
        return np.float32(reward)
