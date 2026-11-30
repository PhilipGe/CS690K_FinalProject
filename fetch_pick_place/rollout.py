"""Persistent simulations and the batches they return to the PPO learner."""

from dataclasses import dataclass, fields
from typing import List, Tuple

import numpy as np

from .env import make_ppo_env


@dataclass
class RolloutBatch:
    """Arrays indexed by timestep and environment, plus completed episodes."""

    obs: np.ndarray
    raw_obs: np.ndarray
    final_obs: np.ndarray
    latent: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    reward: np.ndarray
    reach_potential: np.ndarray
    final_reach_potential: np.ndarray
    terminated: np.ndarray
    ended: np.ndarray
    episodes: List[Tuple[int, int, float, bool]]

    @classmethod
    def join(cls, batches):
        arrays = {
            field.name: np.concatenate(
                [getattr(batch, field.name) for batch in batches], axis=1
            )
            for field in fields(cls)
            if field.name != "episodes"
        }
        episodes = sorted(event for batch in batches for event in batch.episodes)
        return cls(**arrays, episodes=episodes)


class RolloutWorker:
    """Advance one Fetch environment without importing Torch."""

    def __init__(self, config, env_index):
        self.steps = config.rollout_steps
        self.env_index = env_index
        seed = config.seed + env_index
        self.rng = np.random.default_rng(seed)
        self.state_encoder = config.state_encoder
        self.env = make_ppo_env(config)
        try:
            obs, _ = self.env.reset(seed=seed)
            self.current_obs = self.state_encoder.encode_checked(obs)[None, :].copy()
            self.reach_potential = self._reach_potential()
        except BaseException:
            self.close()
            raise
        self.episode_return = 0.0

    def ready(self):
        return self.env_index

    def _reach_potential(self):
        offset = self.env.unwrapped.cube_relative_to_gripper().astype(np.float32)
        return -np.linalg.norm(offset, axis=-1)

    def collect(self, policy):
        obs_shape = (self.steps, *self.current_obs.shape)
        scalar_shape = (self.steps, 1)
        action_dim = self.env.action_space.shape[0]
        batch = RolloutBatch(
            obs=np.empty(obs_shape, dtype=np.float32),
            raw_obs=np.empty(obs_shape, dtype=np.float32),
            final_obs=np.empty(obs_shape, dtype=np.float32),
            latent=np.empty((self.steps, 1, action_dim), dtype=np.float32),
            logp=np.empty(scalar_shape, dtype=np.float32),
            value=np.empty(scalar_shape, dtype=np.float32),
            reward=np.empty(scalar_shape, dtype=np.float32),
            reach_potential=np.empty(scalar_shape, dtype=np.float32),
            final_reach_potential=np.empty(scalar_shape, dtype=np.float32),
            terminated=np.empty(scalar_shape, dtype=bool),
            ended=np.empty(scalar_shape, dtype=bool),
            episodes=[],
        )
        for t in range(self.steps):
            batch.raw_obs[t] = self.current_obs
            batch.obs[t] = policy.normalize(self.current_obs)
            batch.reach_potential[t, 0] = self.reach_potential
            noise = self.rng.standard_normal((1, action_dim), dtype=np.float32)
            actions, batch.latent[t], batch.logp[t], batch.value[t] = policy.action_and_value(
                batch.obs[t], noise
            )
            obs, reward, terminated, truncated, info = self.env.step(actions[0])
            next_state = self.state_encoder.encode_checked(obs)
            self.reach_potential = self._reach_potential()
            batch.final_obs[t, 0] = next_state
            batch.final_reach_potential[t, 0] = self.reach_potential
            batch.reward[t, 0] = reward
            batch.terminated[t, 0] = terminated
            ended = terminated or truncated
            batch.ended[t, 0] = ended
            self.episode_return += reward
            if ended:
                batch.episodes.append(
                    (t, self.env_index, self.episode_return, bool(info["is_success"]))
                )
                self.episode_return = 0.0
                obs, _ = self.env.reset()
                next_state = self.state_encoder.encode_checked(obs)
                self.reach_potential = self._reach_potential()
            self.current_obs[0] = next_state
        return batch

    def close(self):
        self.env.close()
