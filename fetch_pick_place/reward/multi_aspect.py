# ── Reward math ──────────────────────────────────────────────────
# Let f_L, f_R = left/right finger forces, f_t = target_force,
# f_max = max_force, d = gripper_object_distance, h = lift_height,
# and l = object_lift_m.
#
# Per-component scores, each normalized to [0, 1]:
#
#   Q  = sqrt(min(f_L/f_t, 1) · min(f_R/f_t, 1))
#   B  = min(f_L, f_R) / (max(f_L, f_R) + 1e-6)
#   C  = exp(-d / 0.04)
#   L  = clip(l / h, 0, 1)
#   O  = max(0, max(f_L, f_R) - f_max) / f_max
#
# Combined:
#   R = 0.3·Q + 0.2·B + 0.2·C + 0.3·L - 0.25·O
#       + success_bonus   if grasp_success
#       - 0.5             elif grasp_done
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .grasp_metrics import contact_quality, distance_fallback, force_signals, overload


@dataclass(frozen=True)
class MultiAspectGraspReward(Reward):
    target_force: float = 600.0
    max_force: float = 1500.0
    lift_height: float = 0.12
    success_bonus: float = 2.0

    def __post_init__(self):
        if self.target_force <= 0 or self.max_force <= self.target_force:
            raise ValueError("max_force must be greater than a positive target_force")
        if self.lift_height <= 0:
            raise ValueError("lift_height must be positive")
        if self.success_bonus < 0:
            raise ValueError("success_bonus must be nonnegative")

    def compute_reward(self, achieved_goal, desired_goal, info):
        forces = force_signals(info)
        if forces is None or "gripper_object_distance" not in info:
            return distance_fallback(achieved_goal, desired_goal)
        left, right = forces
        bilateral, balance = contact_quality(left, right, self.target_force)
        center_distance = max(0.0, float(info["gripper_object_distance"]))
        centering = np.exp(-center_distance / 0.04)
        lift = np.clip(float(info.get("object_lift_m", 0.0)) / self.lift_height, 0.0, 1.0)
        reward = (
            0.3 * bilateral
            + 0.2 * balance
            + 0.2 * centering
            + 0.3 * lift
            - 0.25 * overload(left, right, self.max_force)
        )
        if info.get("grasp_success"):
            reward += self.success_bonus
        elif info.get("grasp_done"):
            reward -= 0.5
        return np.float32(reward)
