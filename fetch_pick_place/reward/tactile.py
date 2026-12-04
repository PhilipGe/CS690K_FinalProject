"""Grasp reward based on inward pad loading and surface slip."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .base import Reward


@dataclass(frozen=True)
class TactileReward(Reward):
    """Score the raw 34-value GraspStateEncoder output in the range [-1, 0]."""

    full_load_n: float = 20.0
    half_credit_slip_mps: float = 0.02

    def __post_init__(self):
        for value in (self.full_load_n, self.half_credit_slip_mps):
            if not isfinite(value) or value <= 0:
                raise ValueError("Tactile reward load and slip scales must be positive and finite")

    def compute_reward(self, obs, info=None):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape[-1:] != (34,):
            raise ValueError("TactileReward requires the 34-value GraspStateEncoder layout")

        normal_force = obs[..., 10:12]
        slip_speed = obs[..., 14:16]
        # The normals point from pad to contacted surface. The inner faces point
        # along local -Y on the right finger and +Y on the left finger.
        inward_alignment = np.stack((-obs[..., 23], obs[..., 26]), axis=-1)
        inward_load = normal_force * np.clip(inward_alignment, 0.0, 1.0)
        load_credit = np.clip(inward_load / self.full_load_n, 0.0, 1.0)
        pad_credit = load_credit / (1.0 + slip_speed / self.half_credit_slip_mps)
        return np.min(pad_credit, axis=-1) - 1.0
