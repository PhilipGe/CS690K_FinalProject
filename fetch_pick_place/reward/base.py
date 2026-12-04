"""The reward interface and shared goal geometry."""

from abc import ABC, abstractmethod

import numpy as np

DEFAULT_DISTANCE_THRESHOLD = 0.05


def goal_distance(achieved_goal, desired_goal):
    return np.linalg.norm(achieved_goal - desired_goal, axis=-1)


class Reward(ABC):
    """Score one transition from the raw post-action observation and its metadata."""

    @abstractmethod
    def compute_reward(self, obs, info):
        """Return a scalar reward.

        obs is the environment's raw observation dict after the action (see
        FetchPickAndPlaceEnv._get_obs), independent of the PPO state encoder, so
        any reward can be paired with any encoder. On LIFT it is the state after
        the scripted lift.

        info always includes achieved_goal, desired_goal and distance_m. Grasp
        training also supplies lift_requested, grasp_success, adjust_steps,
        grasp_start_gripper_z, grasp_start_object_pos, handoff_normal_force (pad
        loads when LIFT was requested), and lift_drift_m / lift_tilt_rad (how far
        the object moved and rotated relative to the gripper during the lift).
        """
        raise NotImplementedError
