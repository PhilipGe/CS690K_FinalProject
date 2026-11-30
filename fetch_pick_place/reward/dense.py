"""Distance-based reward."""

from dataclasses import dataclass

from .base import Reward, goal_distance


@dataclass(frozen=True)
class DenseReward(Reward):
    """Reward the negative Euclidean distance to the goal."""

    def compute_reward(self, achieved_goal, desired_goal, info):
        return -goal_distance(achieved_goal, desired_goal)
