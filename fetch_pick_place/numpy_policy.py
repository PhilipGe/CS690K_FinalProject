"""Torch-free policy input processing and rollout inference."""

import math
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


def normalize_policy_observation(obs, mean, variance):
    scaled = (obs - mean) / np.sqrt(variance + 1e-8)
    return np.clip(scaled, -10.0, 10.0).astype(np.float32)


@dataclass(frozen=True)
class NumpyMLP:
    """Frozen linear layers with tanh between adjacent layers."""

    layers: Tuple[Tuple[np.ndarray, np.ndarray], ...]
    squeeze_output: bool = False

    def __call__(self, obs):
        for weight, bias in self.layers[:-1]:
            obs = np.tanh(obs @ weight.T + bias)
        weight, bias = self.layers[-1]
        output = obs @ weight.T + bias
        return output.squeeze(-1) if self.squeeze_output else output


@dataclass(frozen=True)
class NumpyGaussianPolicy:
    mean: NumpyMLP
    log_std: np.ndarray

    def __call__(self, obs, noise):
        mean = self.mean(obs)
        std = np.exp(self.log_std)
        latent = mean + std * noise
        actions = np.tanh(latent)
        # Match the learner's diagonal Gaussian density and stable tanh correction.
        standardized = (latent - mean) / std
        gaussian_logp = -0.5 * standardized**2 - np.log(std) - 0.5 * math.log(2 * math.pi)
        log_jacobian = 2 * (math.log(2.0) - latent - np.logaddexp(0.0, -2 * latent))
        logp = (gaussian_logp - log_jacobian).sum(axis=-1)
        return actions, latent, logp


@dataclass(frozen=True)
class NumpyGraspPolicy:
    movement: NumpyGaussianPolicy
    lift_logits: NumpyMLP

    def __call__(self, obs, rng):
        logits = self.lift_logits(obs)
        lift_probability = np.exp(-np.logaddexp(0.0, -logits))
        lift = rng.random(logits.shape) < lift_probability
        noise = rng.standard_normal((*logits.shape, self.movement.log_std.size), dtype=np.float32)
        movement, latent, move_logp = self.movement(obs, noise)
        gate = lift[..., None].astype(np.float32)
        actions = np.concatenate((np.where(lift[..., None], 0, movement), gate), axis=-1)
        latent = np.concatenate((np.where(lift[..., None], 0, latent), gate), axis=-1)
        mode_logp = -np.logaddexp(0.0, np.where(lift, -logits, logits))
        return actions, latent, mode_logp + np.where(lift, 0, move_logp)


@dataclass(frozen=True)
class NumpyPolicy:
    """Frozen actor, critic, and observation statistics for one PPO update."""

    actor: Callable
    critic: Callable
    obs_mean: np.ndarray
    obs_var: np.ndarray

    def normalize(self, obs):
        return normalize_policy_observation(obs, self.obs_mean, self.obs_var)

    def action_and_value(self, obs, rng):
        actions, latent, logp = self.actor(obs, rng)
        return actions, latent, logp, self.critic(obs)
