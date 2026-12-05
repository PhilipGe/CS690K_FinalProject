"""Single-object grasp episodes used to train the grasp policy."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .env import FetchPickAndPlaceEnv, GRASP_STEPS, LIFT_HEIGHT
from .reward import DenseReward, Reward
from .scripted import PickAndPlaceController


class GraspTrainingEnv(gym.Env):
    """Train grasp actions after a scripted approach and descend."""

    metadata = {"render_modes": [], "render_fps": 25}

    def __init__(self, *, reward: Reward = None, grasp_steps=GRASP_STEPS):
        super().__init__()
        if grasp_steps < 1:
            raise ValueError("grasp_steps must be positive")
        if reward is not None and not isinstance(reward, Reward):
            raise TypeError("reward must be a Reward instance")
        self.reward = reward if reward is not None else DenseReward()
        self.sim = FetchPickAndPlaceEnv(
            reward=self.reward,
            advance_on_success=False,
        )
        self.grasp_steps = grasp_steps
        self.action_space = self.sim.action_space
        self.observation_space = self.sim.observation_space
        self.model = self.sim.model
        self.data = self.sim.data
        self.dt = self.sim.dt
        self._steps = 0
        self._done = False
        self._grasp_goal = None
        self._initial_object_height = None

    def _format_observation(self, observation):
        result = dict(observation)
        if self._grasp_goal is not None:
            result["desired_goal"] = self._grasp_goal.copy()
        return result

    def _grasp_metrics(self):
        object_pos = self.sim.object_position(self._object_index)
        gripper_pos = self.data.site_xpos[self.sim._grip_site]
        metrics = self.sim.grasp_contact_forces(self._object_index)
        metrics["gripper_object_distance"] = float(
            np.linalg.norm(object_pos - gripper_pos)
        )
        metrics["object_lift_m"] = max(
            0.0, float(object_pos[2] - self._initial_object_height)
        )
        return metrics

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, _ = self.sim.reset(seed=seed, options=options)
        controller = PickAndPlaceController(grasp_steps=self.grasp_steps)
        for _ in range(200):
            if controller.phase == "GRASP":
                break
            obs, _, terminated, _, _ = self.sim.step(controller(obs))
            if terminated:
                raise RuntimeError("The task ended before scripted grasp preparation completed.")
        else:
            raise RuntimeError("Scripted approach and descend exceeded 200 simulation actions.")

        self._steps = 0
        self._done = False
        self._grasp_goal = obs["achieved_goal"] + np.array([0.0, 0.0, LIFT_HEIGHT])
        self._initial_object_height = float(obs["achieved_goal"][2])
        self._object_index = self.sim.active_object_index
        return self._format_observation(obs), {"object_index": self._object_index}

    def step(self, action):
        if self._done:
            raise RuntimeError("The grasp attempt is complete; call reset() before stepping again.")
        obs, _, _, _, info = self.sim.step(action)
        self._steps += 1
        grasp_metrics = self._grasp_metrics()
        info.update(grasp_metrics)
        grasp_success = False
        if self._steps >= self.grasp_steps:
            lift_contact_samples = []
            for _ in range(int(np.ceil(LIFT_HEIGHT / 0.05))):
                obs, _, _, _, info = self.sim.step(
                    np.array([0.0, 0.0, 1.0, -1.0], dtype=np.float32)
                )
                lift_metrics = self._grasp_metrics()
                lift_contact_samples.append(
                    lift_metrics["grasp_bilateral_contact"]
                )
                info.update(lift_metrics)
            object_pos = self.sim.object_position(self._object_index)
            gripper_pos = self.data.site_xpos[self.sim._grip_site]
            grasp_metrics = dict(grasp_metrics)
            info.update({
                "grasp_left_finger_force": grasp_metrics["left_finger_force"],
                "grasp_right_finger_force": grasp_metrics["right_finger_force"],
                "grasp_left_finger_contact": grasp_metrics["left_finger_contact"],
                "grasp_right_finger_contact": grasp_metrics["right_finger_contact"],
                "grasp_bilateral_contact": grasp_metrics["grasp_bilateral_contact"],
                "lift_contact_ratio": float(np.mean(lift_contact_samples)),
                "lift_contact_samples": len(lift_contact_samples),
            })
            grasp_success = bool(
                object_pos[2] >= self.sim.table_object_height + LIFT_HEIGHT * 0.5
                and np.linalg.norm(object_pos - gripper_pos) < 0.08
            )
            self._done = True

        obs = self._format_observation(obs)
        info = dict(info)
        info.update({
            "object_index": self._object_index,
            "grasp_success": grasp_success,
            "grasp_done": self._done,
            "is_success": grasp_success,
            "task_success": grasp_success,
        })
        reward = self.reward.compute_reward(
            obs["achieved_goal"], self._grasp_goal, info
        )
        return obs, reward, self._done, False, info

    def close(self):
        self.sim.close()
