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

"""Fetch Pick and Place scene and Gymnasium environment."""

from copy import deepcopy
from pathlib import Path
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from . import FETCH_OBSERVATION_SIZE
from .reward import DEFAULT_DISTANCE_THRESHOLD, Reward, SparseReward, TransitionReward, goal_distance

ASSET = Path(__file__).resolve().parents[1] / "assets" / "fetch" / "pick_and_place.xml"
DEFAULT_SEED = 0
MAX_EPISODE_STEPS = 100


class FetchPickAndPlaceEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 25}
    n_substeps = 20
    distance_threshold = DEFAULT_DISTANCE_THRESHOLD
    gripper_rotation = np.array([1.0, 0.0, 1.0, 0.0])

    def __init__(self, model_path=ASSET, reward: Optional[Reward] = None):
        super().__init__()
        if reward is not None and not isinstance(reward, Reward):
            raise TypeError("reward must be a Reward instance")
        self.reward = reward if reward is not None else SparseReward(self.distance_threshold)
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, (FETCH_OBSERVATION_SIZE,), dtype=np.float64),
            "finger_contact_forces": spaces.Box(0.0, np.inf, (2,), dtype=np.float64),
            "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float64),
            "desired_goal": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float64),
        })

        self._mocap_id = self.model.body("robot0:mocap").mocapid.item()
        self._gripper_id = self.model.body("robot0:gripper_link").id
        self._grip_site = self.model.site("robot0:grip").id
        self._object_site = self.model.site("object0").id
        self._target_site = self.model.site("target0").id
        self._object_joint = "object0:joint"

        # Observations use joint order (right, left). Controls use actuator order.
        fingers = [self.model.joint(f"robot0:{side}_gripper_finger_joint")
                   for side in ("r", "l")]
        self._finger_qpos = [joint.qposadr.item() for joint in fingers]
        self._finger_qvel = [joint.dofadr.item() for joint in fingers]
        self._finger_body_indices = {joint.bodyid.item(): i for i, joint in enumerate(fingers)}
        self._cube_body = self.model.site_bodyid[self._object_site]
        self._actuator_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]

        self._setup_simulation()

    @property
    def dt(self):
        return self.model.opt.timestep * self.n_substeps

    def _setup_simulation(self):
        initial_qpos = {
            "robot0:slide0": 0.405,
            "robot0:slide1": 0.48,
            "robot0:slide2": 0.0,
            self._object_joint: [1.25, 0.53, 0.4, 1.0, 0.0, 0.0, 0.0],
        }
        for name, position in initial_qpos.items():
            self.data.joint(name).qpos[:] = position

        # The scene's single equality constraint welds the gripper to the mocap body.
        weld = self.model.eq_data[0]
        weld[3:6] = weld[:3]
        weld[6:10] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

        offset = np.array([-0.498, 0.005, -0.431 + 0.2])
        self.data.mocap_pos[self._mocap_id] = self.data.site_xpos[self._grip_site] + offset
        self.data.mocap_quat[self._mocap_id] = self.gripper_rotation
        mujoco.mj_step(self.model, self.data, nstep=10 * self.n_substeps)

        self._initial_time = self.data.time
        self._initial_qpos = self.data.qpos.copy()
        self._initial_qvel = self.data.qvel.copy()
        self._initial_grip = self.data.site_xpos[self._grip_site].copy()
        self._table_object_height = self.data.site_xpos[self._object_site, 2]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = self._initial_time
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = self._initial_qvel

        offset = self.np_random.uniform(-0.15, 0.15, size=2)
        while np.linalg.norm(offset) < 0.1:
            offset = self.np_random.uniform(-0.15, 0.15, size=2)
        self.data.joint(self._object_joint).qpos[:2] = self._initial_grip[:2] + offset

        self.goal = self._initial_grip + self.np_random.uniform(-0.15, 0.15, size=3)
        self.goal[2] = self._table_object_height
        if self.np_random.uniform() < 0.5:
            self.goal[2] += self.np_random.uniform(0.0, 0.45)

        # target0 belongs to the floor body, whose orientation is the world orientation.
        target_parent = self.model.site_bodyid[self._target_site]
        self.model.site_pos[self._target_site] = self.goal - self.model.body_pos[target_parent]
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _set_action(self, action):
        # The finger actuators take position targets relative to the current joints.
        self.data.ctrl[:] = self.data.qpos[self._actuator_qpos] + action[3]

        # Match Fetch's mocap action convention, including its additive quaternion update.
        self.data.mocap_pos[self._mocap_id] = (
            self.data.xpos[self._gripper_id] + 0.05 * action[:3]
        )
        self.data.mocap_quat[self._mocap_id] = (
            self.data.xquat[self._gripper_id] + self.gripper_rotation
        )

    def _site_velocity(self, site_id):
        jac_linear = np.zeros((3, self.model.nv))
        jac_angular = np.zeros_like(jac_linear)
        mujoco.mj_jacSite(self.model, self.data, jac_linear, jac_angular, site_id)
        return (jac_linear @ self.data.qvel) * self.dt, (jac_angular @ self.data.qvel) * self.dt

    def cube_relative_to_gripper(self):
        return self.data.site_xpos[self._object_site] - self.data.site_xpos[self._grip_site]

    def _finger_cube_contacts(self, cube, rotation):
        """Summarize right and left contacts in N, m/s, and cube-frame geometry."""
        forces = np.zeros(2)
        slip_speeds = np.zeros(2)
        positions = np.zeros((2, 3))
        normals = np.zeros((2, 3))
        wrench = np.empty(6)
        jac_linear = np.empty((3, self.model.nv))
        geom_bodies = self.model.geom_bodyid
        for i, contact in enumerate(self.data.contact):
            if contact.efc_address < 0 or np.any(contact.geom < 0):
                continue
            body1, body2 = geom_bodies[contact.geom]
            # Orient the normal consistently from the cube toward the finger.
            cube_is_first = body1 == self._cube_body
            finger_body = body2 if cube_is_first else body1
            other_body = body1 if cube_is_first else body2
            finger = self._finger_body_indices.get(finger_body)
            if other_body != self._cube_body or finger is None:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            normal_force = wrench[0]
            if normal_force <= 0:
                continue
            frame = contact.frame.reshape(3, 3)
            normal = frame[0] if cube_is_first else -frame[0]
            forces[finger] += normal_force
            positions[finger] += normal_force * (rotation.T @ (contact.pos - cube))
            normals[finger] += normal_force * (rotation.T @ normal)

            # The velocity at the common contact point includes body rotation.
            mujoco.mj_jac(self.model, self.data, jac_linear, None, contact.pos, finger_body)
            finger_velocity = jac_linear @ self.data.qvel
            mujoco.mj_jac(self.model, self.data, jac_linear, None, contact.pos, self._cube_body)
            relative_velocity = finger_velocity - jac_linear @ self.data.qvel
            slip = np.linalg.norm(frame[1:] @ relative_velocity)
            slip_speeds[finger] = max(slip_speeds[finger], slip)

        loaded = forces > 0
        positions[loaded] /= forces[loaded, None]
        normals[loaded] /= forces[loaded, None]
        return forces, slip_speeds, positions, normals

    def _get_obs(self):
        grip = self.data.site_xpos[self._grip_site]
        cube = self.data.site_xpos[self._object_site]
        grip_linear, _ = self._site_velocity(self._grip_site)
        cube_linear, cube_angular = self._site_velocity(self._object_site)

        # XYZ Euler angles in the convention used by Gymnasium Robotics.
        rotation = self.data.site_xmat[self._object_site].reshape(3, 3)
        cy = np.hypot(rotation[2, 2], rotation[1, 2])
        pitch = np.arctan2(rotation[0, 2], cy)
        if cy > 4 * np.finfo(np.float64).eps:
            roll = -np.arctan2(rotation[1, 2], rotation[2, 2])
            yaw = -np.arctan2(rotation[0, 1], rotation[0, 0])
        else:
            roll = 0.0
            yaw = -np.arctan2(-rotation[1, 0], rotation[1, 1])

        forces, slip_speeds, positions, normals = self._finger_cube_contacts(cube, rotation)
        # Finger feature groups use right then left. Positions are in meters,
        # normals are dimensionless, and the slide joints' effort is in newtons.
        return {
            "observation": np.concatenate([
                grip, cube, cube - grip, self.data.qpos[self._finger_qpos],
                [roll, pitch, yaw], cube_linear - grip_linear, cube_angular,
                grip_linear, self.data.qvel[self._finger_qvel] * self.dt,
                forces, slip_speeds, positions.ravel(), normals.ravel(),
                self.data.qfrc_actuator[self._finger_qvel],
            ]),
            "finger_contact_forces": forces,
            "achieved_goal": cube.copy(),
            "desired_goal": self.goal.copy(),
        }

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self.reward.compute_reward(achieved_goal, desired_goal, info)

    def step(self, action):
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape (4,), got {action.shape}")
        transition_reward = isinstance(self.reward, TransitionReward)
        if transition_reward:
            before = self._get_obs()

        self._set_action(np.clip(action, self.action_space.low, self.action_space.high))
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)

        obs = self._get_obs()
        achieved, goal = obs["achieved_goal"], obs["desired_goal"]
        info = {"is_success": np.float32(goal_distance(achieved, goal) < self.distance_threshold)}
        if transition_reward:
            reward = self.reward.compute_transition_reward(before, obs, info)
        else:
            reward = self.compute_reward(achieved, goal, info)
        return obs, reward, False, False, info


def make_env(max_episode_steps=MAX_EPISODE_STEPS, *, reward: Optional[Reward] = None):
    return gym.wrappers.TimeLimit(
        FetchPickAndPlaceEnv(reward=reward), max_episode_steps=max_episode_steps
    )


def make_ppo_env(config):
    return make_env(config.episode_steps, reward=deepcopy(config.reward))
