"""Outcome reward for how rigidly the object rides with the gripper during the lift."""

from dataclasses import dataclass
from math import radians

import numpy as np

from .base import Reward
from .features import check_nonnegative, check_positive


@dataclass(frozen=True)
class LiftStabilityReward(Reward):
    """Score a successful lift by object drift and tilt relative to the gripper.

    ADJUST: -step_cost, so stalling until the timeout is worse than lifting.
    LIFT, failed grasp: -1.
    LIFT, successful grasp: clip(1 - drift / drift_scale_m - tilt / tilt_scale_rad, 0, 1),
    so any success beats any failure and a rigid hold scores 1.
    """

    drift_scale_m: float = 0.01
    tilt_scale_rad: float = radians(15.0)
    step_cost: float = 0.005

    def __post_init__(self):
        check_positive(drift_scale_m=self.drift_scale_m, tilt_scale_rad=self.tilt_scale_rad)
        check_nonnegative(step_cost=self.step_cost)

    def compute_reward(self, obs, info):
        if not info["lift_requested"]:
            return -self.step_cost
        if not info["grasp_success"]:
            return -1.0
        penalty = info["lift_drift_m"] / self.drift_scale_m + info["lift_tilt_rad"] / self.tilt_scale_rad
        return float(np.clip(1.0 - penalty, 0.0, 1.0))
