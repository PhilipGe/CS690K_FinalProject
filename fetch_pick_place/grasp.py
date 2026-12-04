"""Single-object grasp episodes used to train the grasp policy."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .actions import LIFT
from .env import FetchPickAndPlaceEnv, MAX_EPISODE_STEPS, LIFT_HEIGHT
from .reward import DenseReward, Reward, goal_distance
from .scripted import PickAndPlaceController
from .state import GraspStateEncoder


class GraspTrainingEnv(gym.Env):
    """Train grasp actions after a scripted approach and descend."""

    metadata = {"render_modes": [], "render_fps": 25}

    def __init__(self, *, reward: Reward = None, state_encoder=None):
        super().__init__()
        if reward is not None and not isinstance(reward, Reward):
            raise TypeError("reward must be a Reward instance")
        self.reward = reward if reward is not None else DenseReward()
        self.state_encoder = state_encoder if state_encoder is not None else GraspStateEncoder()
        self.sim = FetchPickAndPlaceEnv(advance_on_success=False)
        self.action_space = spaces.OneOf((self.sim.action_space, spaces.Tuple(())))
        self.observation_space = self.sim.observation_space
        self.model = self.sim.model
        self.data = self.sim.data
        self.dt = self.sim.dt
        self._done = False
        self._grasp_goal = None
        self._grasp_start_gripper_z = None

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
        self._object_index = self.sim.active_object_index
        return self._format_observation(obs), {"object_index": self._object_index}

    def step(self, action):
        if self._done:
            raise RuntimeError("The grasp attempt is complete; call reset() before stepping again.")
        if not self.action_space.contains(action):
            raise ValueError("Expected (ADJUST, four bounded movement values) or (LIFT, ())")
        mode, movement = action
        grasp_success = False
        if mode == LIFT:
            controller = PickAndPlaceController()
            command = controller.begin_lift(self.data.site_xpos[self.sim._grip_site])
            for _ in range(MAX_EPISODE_STEPS):
                obs, _, _, _, info = self.sim.step(command)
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

        obs = self._format_observation(obs)
        info = dict(info)
        info.update({
            "object_index": self._object_index,
            "achieved_goal": obs["achieved_goal"],
            "desired_goal": obs["desired_goal"],
            "distance_m": float(goal_distance(obs["achieved_goal"], obs["desired_goal"])),
            "grasp_start_gripper_z": self._grasp_start_gripper_z,
            "lift_requested": mode == LIFT,
            "grasp_success": grasp_success,
            "is_success": grasp_success,
            "task_success": grasp_success,
        })
        reward = self.reward.compute_reward(self.state_encoder.encode_checked(obs), info)
        return obs, reward, self._done, False, info

    def close(self):
        self.sim.close()
