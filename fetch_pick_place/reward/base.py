"""The reward interface and shared goal geometry."""

from abc import ABC, abstractmethod

import numpy as np

DEFAULT_DISTANCE_THRESHOLD = 0.05


def goal_distance(achieved_goal, desired_goal):
    return np.linalg.norm(achieved_goal - desired_goal, axis=-1)


class Reward(ABC):
    """Compute a reward for one achieved and desired goal pair or a batch."""

    @abstractmethod
    def compute_reward(self, achieved_goal, desired_goal, info):
        """Return the reward using the supplied goals and optional step information."""
        raise NotImplementedError
