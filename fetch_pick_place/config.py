"""Configuration shared by the trainer and CPU-only rollout workers."""

import math
import os
from dataclasses import dataclass, field
from numbers import Integral
from typing import Tuple

from .env import MAX_EPISODE_STEPS
from .reward import DenseReward, Reward
from .state import GraspStateEncoder, StateEncoder


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 0
    total_timesteps: int = 1_200_000
    num_envs: int = 8
    rollout_steps: int = 256
    episode_steps: int = MAX_EPISODE_STEPS  # Truncate a stalled episode without requesting LIFT.
    minibatch_size: int = 256
    update_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    local_rollout_threads: int = 0  # 0 uses available CPUs, capped at num_envs.
    local_learner_threads: int = 0  # 0 uses available CPUs.
    policy_hidden_sizes: Tuple[int, ...] = (64, 64)
    critic_hidden_sizes: Tuple[int, ...] = (64, 64)
    initial_policy_log_std: float = -0.5
    # Snapshot the policy each time training passes a multiple of this many
    # environment steps, and at the end. 0 disables checkpoints.
    checkpoint_every_steps: int = 0
    reward: Reward = field(default_factory=DenseReward)
    state_encoder: StateEncoder = field(default_factory=GraspStateEncoder)

    def __post_init__(self):
        if not isinstance(self.reward, Reward):
            raise TypeError("reward must be a Reward instance")
        if not isinstance(self.state_encoder, StateEncoder):
            raise TypeError("state_encoder must be a StateEncoder instance")
        shape = self.state_encoder.expected_shape
        if not isinstance(shape, tuple) or len(shape) != 1 or not isinstance(shape[0], Integral) or shape[0] < 1:
            raise ValueError("PPO state encoders must declare a nonempty flat state vector")
        if min(self.num_envs, self.rollout_steps, self.episode_steps,
               self.update_epochs, self.minibatch_size) < 1:
            raise ValueError("Environment, rollout, and optimizer counts must be positive")
        if self.checkpoint_every_steps < 0:
            raise ValueError("checkpoint_every_steps must be nonnegative (0 disables checkpoints)")
        if min(self.local_rollout_threads, self.local_learner_threads) < 0:
            raise ValueError("Local thread counts must be nonnegative (0 means auto)")
        if any(width < 1 for sizes in (self.policy_hidden_sizes, self.critic_hidden_sizes)
               for width in sizes):
            raise ValueError("Policy and critic hidden layer widths must be positive")
        if not math.isfinite(self.initial_policy_log_std):
            raise ValueError("initial_policy_log_std must be finite")
        if not self.num_updates:
            raise ValueError("total_timesteps must cover at least one complete rollout batch")

    @property
    def batch_size(self):
        return self.num_envs * self.rollout_steps

    @property
    def num_updates(self):
        return self.total_timesteps // self.batch_size


def available_cpu_count():
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
