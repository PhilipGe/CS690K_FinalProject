# ── Reward math ──────────────────────────────────────────────────
# Let f_L, f_R = left/right finger forces, f_t = target_force f_max = max_force, h = lift_height, d = gripper_object_distance.
#
# Per-component scores, each normalized to [0, 1]:
#
#   C  = 1 if bilateral contact else 0
#        Measures whether BOTH fingers are touching the object
#
#   F  = sqrt( min(f_L/f_t, 1) · min(f_R/f_t, 1) )
#        Measures how close each finger is to the useful target force, capped at 1
#
#   Rt = clip(lift_contact_ratio, 0, 1)
#        Measures retention- the fraction of the lift during which finger contact was maintained
#
#   L  = clip(object_lift_m / h, 0, 1)
#        Measures how far the object was actually lifted, normalized by target lift_height
#
#   G  = exp(-d / 0.04)
#        Measures centering- how well the gripper is positioned around the object
#
# Combined:
#   base = (w_c·C + w_f·F + w_r·Rt + w_l·L + w_g·G) / (w_c + w_f + w_r + w_l + w_g)
#
#   R = base
#       − w_o · overload(f_L, f_R, f_max)           # crush penalty
#       + success_bonus   if grasp_success          # +2.0 default
#       − 0.5             elif grasp_done           # gave up
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .grasp_metrics import distance_fallback, force_signals, overload


@dataclass(frozen=True)
class WeightedGraspReward(Reward):
    target_force: float = 600.0
    max_force: float = 1500.0
    lift_height: float = 0.12
    contact_weight: float = 0.2
    force_weight: float = 0.2
    retention_weight: float = 0.3
    lift_weight: float = 0.2
    centering_weight: float = 0.1
    overload_weight: float = 0.1
    success_bonus: float = 2.0

    def __post_init__(self):
        if (not np.isfinite(self.target_force) or not np.isfinite(self.max_force) or self.target_force <= 0 or self.max_force <= self.target_force):
            raise ValueError("max_force must be greater than a positive target_force")
        if not np.isfinite(self.lift_height) or self.lift_height <= 0:
            raise ValueError("lift_height must be positive")
        
        weights = (
            self.contact_weight,
            self.force_weight,
            self.retention_weight,
            self.lift_weight,
            self.centering_weight,
            self.overload_weight,
            self.success_bonus,
        )
        if not all(np.isfinite(weight) and weight >= 0 for weight in weights):
            raise ValueError("Reward weights and success_bonus must be finite and nonnegative")
        if sum(weights[:5]) <= 0:
            raise ValueError("At least one component weight must be positive")

    def compute_reward(self, achieved_goal, desired_goal, info):
        forces = force_signals(info, grasp_phase=True)
        if forces is None:
            forces = force_signals(info)
        if forces is None:
            return distance_fallback(achieved_goal, desired_goal)

        left, right = forces
        bilateral_contact = info.get(
            "grasp_bilateral_contact",
            info.get("left_finger_contact", left > 0)
            and info.get("right_finger_contact", right > 0),
        )
        contact_score = float(bool(bilateral_contact))
        left_force_score = min(left / self.target_force, 1.0)
        right_force_score = min(right / self.target_force, 1.0)
        force_score = np.sqrt(left_force_score * right_force_score)
        retention = float(np.clip(info.get("lift_contact_ratio", 0.0), 0.0, 1.0))
        lift = float(np.clip(
            info.get("object_lift_m", 0.0) / self.lift_height, 0.0, 1.0
        ))
        distance = max(0.0, float(info.get("gripper_object_distance", np.inf)))
        centering = float(np.exp(-distance / 0.04))
    
        components = (
            (self.contact_weight, contact_score),
            (self.force_weight, force_score),
            (self.retention_weight, retention),
            (self.lift_weight, lift),
            (self.centering_weight, centering),
        )
        total_weight = sum(weight for weight, _ in components)
        reward = sum(weight * score for weight, score in components) / total_weight
        reward -= self.overload_weight * overload(left, right, self.max_force)
        if info.get("grasp_success"):
            reward += self.success_bonus
        elif info.get("grasp_done"):
            reward -= 0.5
        return np.float32(reward)
