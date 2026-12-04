"""Weighted combination of goal-distance and tactile grasp rewards."""

from dataclasses import dataclass, field
from math import isfinite

from .base import Reward
from .dense import DenseReward
from .tactile import TactileReward


@dataclass(frozen=True)
class DenseTactileReward(Reward):
    """Add the weighted dense and tactile scores for the same transition."""

    dense_weight: float = 1.0
    tactile_weight: float = 1.0
    tactile: TactileReward = field(default_factory=TactileReward)
    dense: DenseReward = field(default_factory=DenseReward)

    def __post_init__(self):
        if not (isfinite(self.dense_weight) and isfinite(self.tactile_weight)):
            raise ValueError("Reward weights must be finite")

    def compute_reward(self, obs, info):
        dense_score = self.dense.compute_reward(obs, info)
        tactile_score = self.tactile.compute_reward(obs, info)
        return self.dense_weight * dense_score + self.tactile_weight * tactile_score
