"""Grasp reward based on inward pad loading and surface slip."""

from dataclasses import dataclass

import numpy as np

from .base import Reward
from .features import check_positive, pad_grip_credit


@dataclass(frozen=True)
class TactileReward(Reward):
    """Score the weaker pad's grip in the range [-1, 0] from the raw touch readings."""

    full_load_n: float = 20.0
    half_credit_slip_mps: float = 0.02

    def __post_init__(self):
        check_positive(full_load_n=self.full_load_n, half_credit_slip_mps=self.half_credit_slip_mps)

    def compute_reward(self, obs, info=None):
        credit = pad_grip_credit(obs, self.full_load_n, self.half_credit_slip_mps)
        return float(np.min(credit) - 1.0)
