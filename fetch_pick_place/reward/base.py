"""The reward interface and shared goal geometry."""

from abc import ABC, abstractmethod

import numpy as np

DEFAULT_DISTANCE_THRESHOLD = 0.05


def goal_distance(achieved_goal, desired_goal):
    return np.linalg.norm(achieved_goal - desired_goal, axis=-1)


class Reward(ABC):
    """Score an encoded post-action observation, or a batch along its leading axes."""

    @abstractmethod
    def compute_reward(self, obs, info):
        """Use raw policy features (before normalization) and transition metadata.

        info includes achieved_goal, desired_goal and distance_m for the scored
        transition. Grasp training also supplies lift_requested, grasp_success,
        and the gripper height at handoff (grasp_start_gripper_z).
        """
        raise NotImplementedError
