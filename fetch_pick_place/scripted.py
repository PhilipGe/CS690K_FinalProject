# The MIT License
#
# Copyright (c) 2022 Farama Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Hand-written Fetch baseline and episode recording."""

from dataclasses import dataclass

import numpy as np

from .env import DEFAULT_SEED, MAX_EPISODE_STEPS, make_env
from .replay import EpisodeRecording, capture_state


class PickAndPlaceController:
    GRIPPER_OPEN = 1.0
    GRIPPER_CLOSED = -1.0

    def __init__(self, gain=10.0, hover_height=0.08, lift_height=0.05,
                 pos_tol=0.01, grasp_steps=8):
        self.gain = gain
        self.hover_height = hover_height
        self.lift_height = lift_height
        self.pos_tol = pos_tol
        self.grasp_steps = grasp_steps
        self.reset()

    def reset(self):
        self.phase = "APPROACH"
        self.grasp_counter = 0
        self.lift_target = None

    def _move_toward(self, grip_pos, target, gripper_cmd):
        delta = np.clip(self.gain * (target - grip_pos), -1.0, 1.0)
        return np.append(delta, gripper_cmd).astype(np.float32)

    def __call__(self, obs):
        o = obs["observation"]
        grip_pos = o[0:3]
        object_pos = o[3:6]
        goal = obs["desired_goal"]

        if self.phase == "APPROACH":
            target = object_pos + np.array([0.0, 0.0, self.hover_height])
            if np.linalg.norm(target - grip_pos) < self.pos_tol:
                self.phase = "DESCEND"
            return self._move_toward(grip_pos, target, self.GRIPPER_OPEN)

        if self.phase == "DESCEND":
            target = object_pos.copy()
            if np.linalg.norm(target - grip_pos) < self.pos_tol:
                self.phase = "GRASP"
            return self._move_toward(grip_pos, target, self.GRIPPER_OPEN)

        if self.phase == "GRASP":
            self.grasp_counter += 1
            if self.grasp_counter >= self.grasp_steps:
                self.phase = "LIFT"
                self.lift_target = grip_pos + np.array([0.0, 0.0, self.lift_height])
            return np.array([0.0, 0.0, 0.0, self.GRIPPER_CLOSED], dtype=np.float32)

        if self.phase == "LIFT":
            if np.linalg.norm(self.lift_target - grip_pos) < self.pos_tol:
                self.phase = "TRANSPORT"
            return self._move_toward(grip_pos, self.lift_target, self.GRIPPER_CLOSED)

        if self.phase == "TRANSPORT":
            # Drive the *object* (not the gripper) to the goal.
            target = grip_pos + (goal - object_pos)
            if np.linalg.norm(goal - object_pos) < self.pos_tol:
                self.phase = "HOLD"
            return self._move_toward(grip_pos, target, self.GRIPPER_CLOSED)

        # HOLD
        target = grip_pos + (goal - object_pos)
        return self._move_toward(grip_pos, target, self.GRIPPER_CLOSED)


@dataclass
class ScriptedEpisode:
    recording: EpisodeRecording
    initial_gripper: np.ndarray
    initial_cube: np.ndarray
    goal: np.ndarray
    rewards: list
    distances: list
    successes: list


def run_scripted_episode(seed=DEFAULT_SEED, episode_steps=MAX_EPISODE_STEPS):
    env = make_env(episode_steps)
    try:
        sim = env.unwrapped
        obs, _ = env.reset(seed=seed)
        initial_gripper = obs["observation"][:3].copy()
        initial_cube = obs["achieved_goal"].copy()
        goal = obs["desired_goal"].copy()
        controller = PickAndPlaceController()
        states = [capture_state(sim)]
        phases, rewards, distances, successes = [], [], [], []

        finished = False
        while not finished:
            phases.append(controller.phase)
            obs, reward, terminated, truncated, info = env.step(controller(obs))
            rewards.append(reward)
            distances.append(np.linalg.norm(obs["achieved_goal"] - goal))
            successes.append(bool(info["is_success"]))
            states.append(capture_state(sim))
            finished = terminated or truncated

        recording = EpisodeRecording(
            sim.model, np.stack(states), sim.dt, "Scripted controller", phase_names=phases
        )
        return ScriptedEpisode(recording, initial_gripper, initial_cube, goal, rewards, distances, successes)
    finally:
        env.close()
