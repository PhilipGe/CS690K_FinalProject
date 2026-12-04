"""Grasp reward from finger contact and gripper height relative to handoff."""

from dataclasses import dataclass, field

import numpy as np

from .base import Reward
from .features import check_positive
from .tactile import TactileReward


@dataclass(frozen=True)
class TactileLiftReward(Reward):
    """Give ADJUST a small contact penalty and score LIFT from grip quality and rise."""

    target_rise_m: float = 0.12
    tactile: TactileReward = field(default_factory=TactileReward)

    def __post_init__(self):
        check_positive(target_rise_m=self.target_rise_m)

    def compute_reward(self, obs, info):
        tactile_score = self.tactile.compute_reward(obs)
        if not info["lift_requested"]:
            return 0.01 * tactile_score
        grip_quality = 1.0 + tactile_score  # 0 for an unloaded pad, 1 for a stable grip.
        gripper_z = float(np.asarray(obs["observation"])[2])
        rise_fraction = np.clip((gripper_z - info["grasp_start_gripper_z"]) / self.target_rise_m, 0.0, 1.0)
        return float(2.0 * grip_quality * rise_fraction - 1.0)
