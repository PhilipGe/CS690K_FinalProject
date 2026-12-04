"""Grasp reward from finger contact and gripper height relative to handoff."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .base import Reward
from .tactile import TactileReward


@dataclass(frozen=True)
class TactileLiftReward(Reward):
    """Give ADJUST a small contact penalty and score LIFT from grip quality and rise."""

    target_rise_m: float = 0.12
    tactile: TactileReward = field(default_factory=TactileReward)

    def __post_init__(self):
        if not isfinite(self.target_rise_m) or self.target_rise_m <= 0:
            raise ValueError("target_rise_m must be positive and finite")

    def compute_reward(self, obs, info):
        tactile_score = self.tactile.compute_reward(obs)
        grip_quality = 1.0 + tactile_score  # 0 for an unloaded pad, 1 for a stable grip.
        gripper_z = np.asarray(obs)[..., 2]
        rise_fraction = np.clip((gripper_z - info["grasp_start_gripper_z"]) / self.target_rise_m, 0, 1)
        adjust_reward = 0.01 * tactile_score
        lift_reward = 2.0 * grip_quality * rise_fraction - 1.0
        return np.where(info["lift_requested"], lift_reward, adjust_reward)[()]
