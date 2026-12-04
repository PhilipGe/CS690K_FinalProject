"""Scripted pick-and-place phases with an optional learned grasp phase."""

from dataclasses import dataclass

import numpy as np

from .actions import ADJUST, LIFT
from .env import DEFAULT_SEED, MAX_EPISODE_STEPS, LIFT_HEIGHT, make_env
from .replay import EpisodeRecording, capture_state


class PickAndPlaceController:
    GRIPPER_OPEN = 1.0
    GRIPPER_CLOSED = -1.0

    def __init__(
        self, gain=10.0, hover_height=0.25, lift_height=LIFT_HEIGHT,
        pos_tol=0.01, grasp_policy=None,
    ):
        self.gain = gain
        self.hover_height = hover_height
        self.lift_height = lift_height
        self.pos_tol = pos_tol
        self.grasp_policy = grasp_policy
        self.reset()

    def reset(self):
        self.phase = "APPROACH"
        self.lift_target = None

    def _move_toward(self, grip_pos, target, gripper_cmd):
        delta = np.clip(self.gain * (target - grip_pos), -1.0, 1.0)
        return np.append(delta, gripper_cmd).astype(np.float32)

    def begin_lift(self, grip_pos):
        self.phase = "LIFT"
        self.lift_target = grip_pos + np.array([0.0, 0.0, self.lift_height])
        return self._move_toward(grip_pos, self.lift_target, self.GRIPPER_CLOSED)

    def __call__(self, obs):
        features = obs["observation"]
        grip_pos = features[:3]
        object_pos = obs["achieved_goal"]
        goal = obs["desired_goal"]

        if self.phase in ("LIFT", "TRANSPORT", "HOLD") and np.linalg.norm(features[6:9]) > 0.12:
            self.reset()
            return self(obs)

        if self.phase == "APPROACH":
            target = object_pos + np.array([0.0, 0.0, self.hover_height])
            if np.linalg.norm(target - grip_pos) < self.pos_tol:
                self.phase = "DESCEND"
            return self._move_toward(grip_pos, target, self.GRIPPER_OPEN)

        if self.phase == "DESCEND":
            if np.linalg.norm(object_pos - grip_pos) < self.pos_tol:
                self.phase = "GRASP"
            return self._move_toward(grip_pos, object_pos, self.GRIPPER_OPEN)

        if self.phase == "GRASP":
            if self.grasp_policy is not None:
                mode, movement = self.grasp_policy(obs)
                if mode == LIFT:
                    return self.begin_lift(grip_pos)
                if mode != ADJUST or np.shape(movement) != (4,):
                    raise ValueError("Expected LIFT or ADJUST with four movement values")
                return np.asarray(movement, dtype=np.float32)
            # The scripted demonstration closes until both pads are loaded.
            if np.all(obs["finger_normal_force"] > 0) or np.all(features[9:11] < 0.001):
                return self.begin_lift(grip_pos)
            return np.array([0.0, 0.0, 0.0, self.GRIPPER_CLOSED], dtype=np.float32)

        if self.phase == "LIFT":
            if np.linalg.norm(self.lift_target - grip_pos) < self.pos_tol:
                self.phase = "TRANSPORT"
            return self._move_toward(grip_pos, self.lift_target, self.GRIPPER_CLOSED)

        if self.phase == "TRANSPORT":
            target = grip_pos + (goal - object_pos)
            if np.linalg.norm(goal - object_pos) < 0.05:
                self.phase = "HOLD"
            return self._move_toward(grip_pos, target, self.GRIPPER_CLOSED)

        target = grip_pos + (goal - object_pos)
        return self._move_toward(grip_pos, target, self.GRIPPER_CLOSED)


@dataclass
class ScriptedEpisode:
    recording: EpisodeRecording
    initial_gripper: np.ndarray
    object_positions: np.ndarray
    target_positions: np.ndarray
    object_order: np.ndarray
    target_for_object: np.ndarray
    object_indices: list
    rewards: list
    distances: list
    successes: list


def run_scripted_episode(
    seed=DEFAULT_SEED,
    episode_steps=MAX_EPISODE_STEPS,
    *,
    grasp_policy=None,
):
    env = make_env(episode_steps)
    try:
        sim = env.unwrapped
        obs, _ = env.reset(seed=seed)
        initial_gripper = obs["observation"][:3].copy()
        object_positions = sim.object_positions.copy()
        target_positions = sim.target_positions.copy()
        object_order = sim.object_order.copy()
        target_for_object = sim.target_for_object.copy()
        controller = PickAndPlaceController(grasp_policy=grasp_policy)
        states = [capture_state(sim)]
        phases, object_indices, rewards, distances, successes = [], [], [], [], []

        finished = False
        while not finished:
            phases.append(controller.phase)
            object_indices.append(sim.active_object_index)
            obs, reward, terminated, truncated, info = env.step(controller(obs))
            rewards.append(reward)
            distances.append(info["distance_m"])
            successes.append(bool(info["is_success"]))
            states.append(capture_state(sim))
            if info["object_completed"] and not terminated:
                controller.reset()
            finished = terminated or truncated

        recording = EpisodeRecording(
            sim.model, np.stack(states), sim.dt, "Six-object pick and place",
            phase_names=phases,
        )
        return ScriptedEpisode(
            recording,
            initial_gripper,
            object_positions,
            target_positions,
            object_order,
            target_for_object,
            object_indices,
            rewards,
            distances,
            successes,
        )
    finally:
        env.close()
