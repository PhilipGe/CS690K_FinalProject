"""Single-object grasp episodes used to train the grasp policy."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .actions import LIFT
from .env import FetchPickAndPlaceEnv, MAX_EPISODE_STEPS, LIFT_HEIGHT
from .reward import DenseReward, Reward, goal_distance
from .scripted import PickAndPlaceController


class GraspTrainingEnv(gym.Env):
    """Train grasp actions after a scripted approach and descend."""

    metadata = {"render_modes": [], "render_fps": 25}

    def __init__(self, *, reward: Reward = None):
        super().__init__()
        if reward is not None and not isinstance(reward, Reward):
            raise TypeError("reward must be a Reward instance")
        self.reward = reward if reward is not None else DenseReward()
        self.sim = FetchPickAndPlaceEnv(advance_on_success=False)
        self.action_space = spaces.OneOf((self.sim.action_space, spaces.Tuple(())))
        self.observation_space = self.sim.observation_space
        self.model = self.sim.model
        self.data = self.sim.data
        self.dt = self.sim.dt
        self._done = False
        self._grasp_goal = None
        self._grasp_start_gripper_z = None
        self._grasp_start_object_pos = None
        self._adjust_steps = 0
        self._last_normal_force = np.zeros(2)

    def _format_observation(self, observation):
        result = dict(observation)
        if self._grasp_goal is not None:
            result["desired_goal"] = self._grasp_goal.copy()
        return result

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, _ = self.sim.reset(seed=seed, options=options)
        controller = PickAndPlaceController()
        for _ in range(200):
            if controller.phase == "GRASP":
                break
            obs, _, terminated, _, _ = self.sim.step(controller(obs))
            if terminated:
                raise RuntimeError("The task ended before scripted grasp preparation completed.")
        else:
            raise RuntimeError("Scripted approach and descend exceeded 200 simulation actions.")

        self._done = False
        self._grasp_goal = obs["achieved_goal"] + np.array([0.0, 0.0, LIFT_HEIGHT])
        self._grasp_start_gripper_z = float(obs["observation"][2])
        self._grasp_start_object_pos = obs["achieved_goal"].copy()
        self._adjust_steps = 0
        self._last_normal_force = obs["finger_normal_force"].copy()
        self._object_index = self.sim.active_object_index
        return self._format_observation(obs), {"object_index": self._object_index}

    def step(self, action):
        if self._done:
            raise RuntimeError("The grasp attempt is complete; call reset() before stepping again.")
        if not self.action_space.contains(action):
            raise ValueError("Expected (ADJUST, four bounded movement values) or (LIFT, ())")
        mode, movement = action
        grasp_success = False
        lift_drift_m = lift_tilt_rad = 0.0
        handoff_normal_force = self._last_normal_force.copy()
        if mode == LIFT:
            controller = PickAndPlaceController()
            command = controller.begin_lift(self.data.site_xpos[self.sim._grip_site])
            start_offset, start_rotation = self._object_pose_in_gripper()
            for _ in range(MAX_EPISODE_STEPS):
                obs, _, _, _, info = self.sim.step(command)
                offset, rotation = self._object_pose_in_gripper()
                lift_drift_m = max(lift_drift_m, float(np.linalg.norm(offset - start_offset)))
                cos_angle = (np.trace(start_rotation.T @ rotation) - 1.0) / 2.0
                lift_tilt_rad = max(lift_tilt_rad, float(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
                command = controller(obs)
                if controller.phase != "LIFT":
                    break
            object_pos = self.sim.object_position(self._object_index)
            gripper_pos = self.data.site_xpos[self.sim._grip_site]
            grasp_success = bool(
                object_pos[2] >= self.sim.table_object_height + LIFT_HEIGHT * 0.5
                and np.linalg.norm(object_pos - gripper_pos) < 0.08
            )
            self._done = True
        else:
            obs, _, _, _, info = self.sim.step(movement)
            self._adjust_steps += 1
            self._last_normal_force = obs["finger_normal_force"].copy()

        obs = self._format_observation(obs)
        info = dict(info)
        info.update({
            "object_index": self._object_index,
            "achieved_goal": obs["achieved_goal"],
            "desired_goal": obs["desired_goal"],
            "distance_m": float(goal_distance(obs["achieved_goal"], obs["desired_goal"])),
            "grasp_start_gripper_z": self._grasp_start_gripper_z,
            "grasp_start_object_pos": self._grasp_start_object_pos,
            "adjust_steps": self._adjust_steps,
            "handoff_normal_force": handoff_normal_force,
            "lift_drift_m": lift_drift_m,
            "lift_tilt_rad": lift_tilt_rad,
            "lift_requested": mode == LIFT,
            "grasp_success": grasp_success,
            "is_success": grasp_success,
            "task_success": grasp_success,
        })
        reward = float(self.reward.compute_reward(obs, info))
        return obs, reward, self._done, False, info

    def _object_pose_in_gripper(self):
        """Active object position and orientation expressed in the grip site's frame."""
        grip_rotation = self.data.site_xmat[self.sim._grip_site].reshape(3, 3)
        object_site = self.sim._object_site_ids[self._object_index]
        offset = grip_rotation.T @ (self.data.site_xpos[object_site] - self.data.site_xpos[self.sim._grip_site])
        rotation = grip_rotation.T @ self.data.site_xmat[object_site].reshape(3, 3)
        return offset, rotation

    def close(self):
        self.sim.close()
