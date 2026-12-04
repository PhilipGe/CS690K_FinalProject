"""Six-object Fetch pick-and-place simulation."""

from pathlib import Path
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .reward import DEFAULT_DISTANCE_THRESHOLD, Reward, SparseReward, goal_distance
from .tactile import FINGER_FEEDBACK_SHAPES, finger_feedback

ASSET = Path(__file__).resolve().parents[1] / "assets" / "fetch" / "pick_and_place.xml"
DEFAULT_SEED = 0
NUM_OBJECTS = 6
MAX_EPISODE_STEPS = 600
HOLD_STEPS = 3
LIFT_HEIGHT = 0.12
OBJECT_NAMES = (
    "cube", "sphere", "cylinder", "capsule", "ellipsoid", "triangular_prism",
)
OBJECT_BODY_NAMES = tuple(f"object_{name}" for name in OBJECT_NAMES)
OBJECT_SITE_NAMES = tuple(f"object{index}" for index in range(NUM_OBJECTS))
OBJECT_JOINT_NAMES = tuple(f"{name}:joint" for name in OBJECT_BODY_NAMES)
TARGET_SITE_NAMES = tuple(f"target{index}" for index in range(NUM_OBJECTS))
TARGET_MARKER_SITE_NAMES = tuple(
    (f"target{index}_x0", f"target{index}_x1")
    for index in range(NUM_OBJECTS)
)
# Touch readings from earlier control steps, oldest first, each in this field order.
TOUCH_HISTORY_STEPS = 3
TOUCH_HISTORY_FIELDS = ("finger_normal_force", "finger_slip_speed", "finger_actuator_effort")
TOUCH_HISTORY_WIDTH = sum(FINGER_FEEDBACK_SHAPES[key][0] for key in TOUCH_HISTORY_FIELDS)


class FetchPickAndPlaceEnv(gym.Env):
    """Sequentially pick six shapes and place each at its episode-assigned target."""

    metadata = {"render_modes": [], "render_fps": 25}
    n_substeps = 20
    distance_threshold = DEFAULT_DISTANCE_THRESHOLD
    gripper_rotation = np.array([1.0, 0.0, 1.0, 0.0])

    def __init__(
        self, model_path=ASSET, reward: Optional[Reward] = None, *,
        advance_on_success=True,
    ):
        super().__init__()
        if reward is not None and not isinstance(reward, Reward):
            raise TypeError("reward must be a Reward instance")
        self.reward = reward if reward is not None else SparseReward(self.distance_threshold)
        self.advance_on_success = advance_on_success
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, (25,), dtype=np.float64),
            "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float64),
            "desired_goal": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float64),
            "object_index": spaces.Discrete(NUM_OBJECTS),
            "target_index": spaces.Discrete(NUM_OBJECTS),
            "gripper_rotation": spaces.Box(-1.0, 1.0, (3, 3), dtype=np.float64),
            "object_rotation": spaces.Box(-1.0, 1.0, (3, 3), dtype=np.float64),
            "object_size": spaces.Box(0.0, np.inf, (3,), dtype=np.float64),
            "object_mass": spaces.Box(0.0, np.inf, (1,), dtype=np.float64),
            "touch_history": spaces.Box(
                -np.inf, np.inf, (TOUCH_HISTORY_STEPS, TOUCH_HISTORY_WIDTH), dtype=np.float64
            ),
            **{key: spaces.Box(-np.inf, np.inf, shape, dtype=np.float64)
               for key, shape in FINGER_FEEDBACK_SHAPES.items()},
        })

        self._mocap_id = self.model.body("robot0:mocap").mocapid.item()
        self._gripper_id = self.model.body("robot0:gripper_link").id
        self._grip_site = self.model.site("robot0:grip").id
        self._object_body_ids = [self.model.body(name).id for name in OBJECT_BODY_NAMES]
        self._object_site_ids = [self.model.site(name).id for name in OBJECT_SITE_NAMES]
        self._object_geom_ids = [
            self.model.geom(f"{name}_geom").id for name in OBJECT_BODY_NAMES
        ]
        self._target_site_ids = [self.model.site(name).id for name in TARGET_SITE_NAMES]
        self._target_marker_site_ids = [
            [self.model.site(name).id for name in names]
            for names in TARGET_MARKER_SITE_NAMES
        ]

        # Observations use joint order (right, left); controls use actuator order.
        fingers = [self.model.joint(f"robot0:{side}_gripper_finger_joint")
                   for side in ("r", "l")]
        self._finger_qpos = [joint.qposadr.item() for joint in fingers]
        self._finger_qvel = [joint.dofadr.item() for joint in fingers]
        self._pad_indices = {
            self.model.geom(f"robot0:{side}_gripper_finger_link").id: index
            for index, side in enumerate(("r", "l"))
        }
        self._finger_actuators = [self.model.actuator(joint.name).id for joint in fingers]
        self._actuator_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self._sequence_position = 0
        self._active_success_steps = 0
        self._done = False
        self._placed = np.zeros(NUM_OBJECTS, dtype=bool)
        self._frozen_object_qpos = [None] * NUM_OBJECTS
        self._touch_history = np.zeros((TOUCH_HISTORY_STEPS, TOUCH_HISTORY_WIDTH))
        self._current_touch = np.zeros(TOUCH_HISTORY_WIDTH)
        self.object_order = np.arange(NUM_OBJECTS)
        self.target_for_object = np.arange(NUM_OBJECTS)
        self.object_positions = np.zeros((NUM_OBJECTS, 3))
        self.target_positions = np.zeros((NUM_OBJECTS, 3))

        self._setup_simulation()

    @property
    def dt(self):
        return self.model.opt.timestep * self.n_substeps

    @property
    def active_object_index(self):
        return int(self.object_order[min(self._sequence_position, NUM_OBJECTS - 1)])

    @property
    def active_target_index(self):
        return int(self.target_for_object[self.active_object_index])

    @property
    def task_complete(self):
        return self._done

    @property
    def table_object_height(self):
        return self._table_object_height

    def object_position(self, object_index):
        return self.data.site_xpos[self._object_site_ids[object_index]].copy()

    def _setup_simulation(self):
        initial_qpos = {
            "robot0:slide0": 0.405,
            "robot0:slide1": 0.48,
            "robot0:slide2": 0.0,
        }
        for name, position in initial_qpos.items():
            self.data.joint(name).qpos[:] = position

        start_positions = (
            (1.15, 0.50), (1.25, 0.50), (1.35, 0.50),
            (1.15, 0.70), (1.25, 0.70), (1.35, 0.70),
        )
        for joint_name, (x, y) in zip(OBJECT_JOINT_NAMES, start_positions):
            qpos = self.data.joint(joint_name).qpos
            qpos[:] = [x, y, 0.425, 1.0, 0.0, 0.0, 0.0]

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
        self._initial_mocap_pos = self.data.mocap_pos.copy()
        self._initial_mocap_quat = self.data.mocap_quat.copy()
        self._initial_grip = self.data.site_xpos[self._grip_site].copy()
        self._table_object_height = float(np.mean([
            self.data.site_xpos[site_id, 2] for site_id in self._object_site_ids
        ]))

    def _sample_layout(self):
        grid = np.array([
            (x, y)
            for x in (1.13, 1.25, 1.37, 1.49)
            for y in (0.52, 0.68, 0.84, 1.00)
        ])
        slots = self.np_random.choice(len(grid), size=2 * NUM_OBJECTS, replace=False)
        positions = grid[slots] + self.np_random.uniform(
            -0.008, 0.008, size=(2 * NUM_OBJECTS, 2)
        )
        self.object_positions = np.column_stack((
            positions[:NUM_OBJECTS],
            np.full(NUM_OBJECTS, self._table_object_height),
        ))
        self.target_positions = np.column_stack((
            positions[NUM_OBJECTS:],
            np.full(NUM_OBJECTS, self._table_object_height),
        ))
        self.object_order = self.np_random.permutation(NUM_OBJECTS)
        self.target_for_object = self.np_random.permutation(NUM_OBJECTS)

    def _update_target_markers(self):
        for object_index, target_index in enumerate(self.target_for_object):
            geom_id = self._object_geom_ids[object_index]
            material_id = self.model.geom_matid[geom_id]
            color = (
                self.model.mat_rgba[material_id]
                if material_id >= 0
                else self.model.geom_rgba[geom_id]
            )
            marker_position = self.target_positions[target_index].copy()
            marker_position[2] -= 0.024
            for marker_id in self._target_marker_site_ids[target_index]:
                parent_id = self.model.site_bodyid[marker_id]
                self.model.site_pos[marker_id] = (
                    marker_position - self.model.body_pos[parent_id]
                )
                self.model.site_rgba[marker_id] = color

    def _set_active_object_collision(self):
        active = self.active_object_index
        for object_index, geom_id in enumerate(self._object_geom_ids):
            enabled = object_index == active
            collision_mask = 1 if enabled else 0
            self.model.geom_contype[geom_id] = collision_mask
            self.model.geom_conaffinity[geom_id] = collision_mask

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = self._initial_time
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = self._initial_qvel
        self.data.mocap_pos[:] = self._initial_mocap_pos
        self.data.mocap_quat[:] = self._initial_mocap_quat

        self._sample_layout()
        for joint_name, position in zip(OBJECT_JOINT_NAMES, self.object_positions):
            self.data.joint(joint_name).qpos[:] = [
                *position, 1.0, 0.0, 0.0, 0.0,
            ]
        for target_id, position in zip(self._target_site_ids, self.target_positions):
            parent_id = self.model.site_bodyid[target_id]
            self.model.site_pos[target_id] = position - self.model.body_pos[parent_id]
        self._update_target_markers()

        self._sequence_position = 0
        self._active_success_steps = 0
        self._done = False
        self._placed[:] = False
        self._frozen_object_qpos = [
            self.data.joint(name).qpos.copy() for name in OBJECT_JOINT_NAMES
        ]
        self._set_active_object_collision()
        self._touch_history[:] = 0.0
        self._current_touch[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _set_action(self, action):
        self.data.ctrl[:] = self.data.qpos[self._actuator_qpos] + action[3]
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

    def active_object_relative_to_gripper(self):
        return (
            self.data.site_xpos[self._object_site_ids[self.active_object_index]]
            - self.data.site_xpos[self._grip_site]
        )

    def _get_obs(self, object_index=None):
        if object_index is None:
            object_index = self.active_object_index
        object_site = self._object_site_ids[object_index]
        target_index = int(self.target_for_object[object_index])
        target_site = self._target_site_ids[target_index]
        grip = self.data.site_xpos[self._grip_site]
        obj = self.data.site_xpos[object_site]
        grip_linear, _ = self._site_velocity(self._grip_site)
        object_linear, object_angular = self._site_velocity(object_site)

        rotation = self.data.site_xmat[object_site].reshape(3, 3)
        object_geom = self._object_geom_ids[object_index]
        cy = np.hypot(rotation[2, 2], rotation[1, 2])
        pitch = np.arctan2(rotation[0, 2], cy)
        if cy > 4 * np.finfo(np.float64).eps:
            roll = -np.arctan2(rotation[1, 2], rotation[2, 2])
            yaw = -np.arctan2(rotation[0, 1], rotation[0, 0])
        else:
            roll = 0.0
            yaw = -np.arctan2(-rotation[1, 0], rotation[1, 1])

        feedback = finger_feedback(self.model, self.data, self._pad_indices, self._finger_actuators)
        self._current_touch = np.concatenate([feedback[key] for key in TOUCH_HISTORY_FIELDS])
        return {
            "observation": np.concatenate([
                grip, obj, obj - grip, self.data.qpos[self._finger_qpos],
                [roll, pitch, yaw], object_linear - grip_linear, object_angular,
                grip_linear, self.data.qvel[self._finger_qvel] * self.dt,
            ]),
            "achieved_goal": obj.copy(),
            "desired_goal": self.data.site_xpos[target_site].copy(),
            "object_index": np.int64(object_index),
            "target_index": np.int64(target_index),
            "gripper_rotation": self.data.site_xmat[self._grip_site].reshape(3, 3).copy(),
            "object_rotation": rotation.copy(),
            "object_size": self.model.geom_size[object_geom].copy(),
            "object_mass": np.array([self.model.body_mass[self._object_body_ids[object_index]]]),
            "touch_history": self._touch_history.copy(),
            **feedback,
        }

    def compute_reward(self, obs, info):
        return self.reward.compute_reward(obs, info)

    def step(self, action):
        if self._done:
            raise RuntimeError("The six-object episode is complete; call reset() before stepping again.")
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape (4,), got {action.shape}")
        active_object = self.active_object_index
        goal = self.data.site_xpos[self._target_site_ids[self.active_target_index]].copy()
        for object_index, joint_name in enumerate(OBJECT_JOINT_NAMES):
            if object_index != active_object:
                self.data.joint(joint_name).qpos[:] = self._frozen_object_qpos[object_index]
                self.data.joint(joint_name).qvel[:] = 0.0

        # The reading from the previous observation becomes the newest history row.
        self._touch_history = np.roll(self._touch_history, -1, axis=0)
        self._touch_history[-1] = self._current_touch
        self._set_action(np.clip(action, self.action_space.low, self.action_space.high))
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        for object_index, joint_name in enumerate(OBJECT_JOINT_NAMES):
            if object_index != active_object:
                self.data.joint(joint_name).qpos[:] = self._frozen_object_qpos[object_index]
                self.data.joint(joint_name).qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs(active_object)
        object_pos = obs["achieved_goal"]
        distance = float(goal_distance(object_pos, goal))
        is_success = distance < self.distance_threshold
        if is_success and self.advance_on_success:
            self._active_success_steps += 1
        else:
            self._active_success_steps = 0
        object_completed = (
            self.advance_on_success and self._active_success_steps >= HOLD_STEPS
        )
        info = {
            "object_index": active_object,
            "target_index": int(self.target_for_object[active_object]),
            "distance_m": distance,
            "achieved_goal": object_pos,
            "desired_goal": goal,
            "is_success": is_success,
            "object_completed": object_completed,
        }
        reward = self.compute_reward(obs, info)
        terminated = False
        if object_completed:
            self._placed[active_object] = True
            self._frozen_object_qpos[active_object] = (
                self.data.joint(OBJECT_JOINT_NAMES[active_object]).qpos.copy()
            )
            self._sequence_position += 1
            self._active_success_steps = 0
            self._done = self._sequence_position == NUM_OBJECTS
            terminated = self._done
            if not self._done:
                self._set_active_object_collision()
                mujoco.mj_forward(self.model, self.data)
                obs = self._get_obs()
        info["task_success"] = self._done
        return obs, reward, terminated, False, info


def make_env(max_episode_steps=MAX_EPISODE_STEPS, *, reward: Optional[Reward] = None):
    return gym.wrappers.TimeLimit(
        FetchPickAndPlaceEnv(reward=reward), max_episode_steps=max_episode_steps
    )


def make_ppo_env(config):
    from .grasp import GraspTrainingEnv

    return gym.wrappers.TimeLimit(
        GraspTrainingEnv(reward=config.reward),
        max_episode_steps=config.episode_steps,
    )
