"""Shape Fetch rewards by progress toward the pre-action phase's subgoal."""

from dataclasses import dataclass, field

import numpy as np

from ..state import FetchPhaseStateEncoder
from .base import Reward, TransitionReward, goal_distance
from .dense import DenseReward


@dataclass(frozen=True)
class PhaseAwareReward(TransitionReward):
    """Add signed phase progress to the reward for the resulting goal pair."""

    shaping_weight: float = 2.0
    phase_encoder: FetchPhaseStateEncoder = field(default_factory=FetchPhaseStateEncoder)
    base_reward: Reward = field(default_factory=DenseReward)

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self.base_reward.compute_reward(achieved_goal, desired_goal, info)

    def compute_transition_reward(self, before, after, info):
        phase = self.phase_encoder.infer_phase(before)
        before_error, after_error = self._subgoal_errors(phase, before, after)
        base = self.compute_reward(after["achieved_goal"], after["desired_goal"], info)
        return base + self.shaping_weight * (before_error - after_error)

    def _subgoal_errors(self, phase, before, after):
        old_features = before["observation"]
        new_features = after["observation"]
        old_cube = before["achieved_goal"]
        new_cube = after["achieved_goal"]
        settings = self.phase_encoder

        if phase in ("APPROACH", "DESCEND"):
            target = old_cube.copy()
            if phase == "APPROACH":
                target[2] += settings.hover_height
            return goal_distance(old_features[:3], target), goal_distance(new_features[:3], target)
        if phase == "GRASP":
            return self._grasp_error(before), self._grasp_error(after)
        if phase == "LIFT":
            target_z = settings.tabletop_cube_z + settings.lift_height
            return max(0.0, target_z - old_cube[2]), max(0.0, target_z - new_cube[2])

        goal = before["desired_goal"]
        return goal_distance(old_cube, goal), goal_distance(new_cube, goal)

    def _grasp_error(self, observation):
        features = observation["observation"]
        settings = self.phase_encoder
        alignment = np.linalg.norm(features[6:9])
        finger_gap = np.maximum(0.0, features[9:11] - settings.max_grasp_finger_position)
        lift_start_z = settings.tabletop_cube_z + settings.position_tolerance
        clearance = max(0.0, lift_start_z - observation["achieved_goal"][2])
        return alignment + np.mean(finger_gap) + clearance
