"""Reward for delicate, quick grasps: success minus squeezing, pushing and time."""

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .features import check_nonnegative, check_positive, required_grip_force


@dataclass(frozen=True)
class GentleGraspReward(Reward):
    """Penalize squeezing beyond what holding needs, shoving the object, and slow grasps.

    Squeeze excess is measured in doublings above the reference force,
    log2(total pad force / (safety_factor * m * g / friction)), and is 0 below it.
    Disturbance is the object's horizontal displacement since the grasp began.

    ADJUST: -step_cost - force_weight * excess - disturbance_weight * min(disp / disturbance_scale_m, 5).
    LIFT: +1 on success, -1 otherwise, minus min(lift_force_weight * excess at handoff, 1).
    The scripted lift always closes fully, so squeeze at LIFT is measured when LIFT was
    requested (info["handoff_normal_force"]), not after the lift.
    """

    friction: float = 1.0
    safety_factor: float = 1.5
    step_cost: float = 0.01
    force_weight: float = 0.01
    lift_force_weight: float = 0.1
    disturbance_scale_m: float = 0.01
    disturbance_weight: float = 0.05

    def __post_init__(self):
        check_positive(
            friction=self.friction, safety_factor=self.safety_factor,
            disturbance_scale_m=self.disturbance_scale_m,
        )
        check_nonnegative(
            step_cost=self.step_cost, force_weight=self.force_weight,
            lift_force_weight=self.lift_force_weight, disturbance_weight=self.disturbance_weight,
        )

    def squeeze_excess(self, obs, pad_forces):
        reference = required_grip_force(obs, self.friction, self.safety_factor)
        total = max(float(np.sum(pad_forces)), 1e-9)
        return max(0.0, float(np.log2(total / reference)))

    def compute_reward(self, obs, info):
        if info["lift_requested"]:
            outcome = 1.0 if info["grasp_success"] else -1.0
            excess = self.squeeze_excess(obs, info["handoff_normal_force"])
            return outcome - min(self.lift_force_weight * excess, 1.0)
        excess = self.squeeze_excess(obs, obs["finger_normal_force"])
        displacement = np.linalg.norm(
            (np.asarray(obs["achieved_goal"]) - np.asarray(info["grasp_start_object_pos"]))[:2]
        )
        return float(
            -self.step_cost
            - self.force_weight * excess
            - self.disturbance_weight * min(displacement / self.disturbance_scale_m, 5.0)
        )
