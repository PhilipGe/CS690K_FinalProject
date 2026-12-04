"""Trainable PyTorch actor–critic and running observation statistics."""

import math
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .critic import Critic, MLPCritic
from .networks import build_mlp, export_numpy_mlp
from .numpy_policy import NumpyGaussianPolicy, NumpyGraspPolicy, NumpyPolicy, normalize_policy_observation


class RunningMeanStd:
    def __init__(self, size):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch):
        batch = np.asarray(batch, dtype=np.float64)
        count = len(batch)
        total = self.count + count
        delta = batch.mean(axis=0) - self.mean
        self.var = (
            self.var * self.count
            + batch.var(axis=0) * count
            + delta**2 * self.count * count / total
        ) / total
        self.mean += delta * count / total
        self.count = total

    def normalize(self, obs):
        return normalize_policy_observation(obs, self.mean, self.var)


class Policy(nn.Module, ABC):
    """A policy with learner and rollout inference."""

    def forward(self, obs):
        return self.deterministic_action(obs)

    @abstractmethod
    def action_and_log_prob(self, obs, latent_action=None):
        """Return bounded actions, same-shaped latent actions, and their log probabilities."""
        raise NotImplementedError

    @abstractmethod
    def deterministic_action(self, obs):
        """Return the action used for evaluation."""
        raise NotImplementedError

    @abstractmethod
    def numpy_snapshot(self):
        """Export a Torch-free sampler for rollouts."""
        raise NotImplementedError


class TanhGaussianPolicy(Policy):
    def __init__(self, obs_dim, action_dim, hidden_sizes=(64, 64), initial_log_std=-0.5):
        super().__init__()
        self.mean = build_mlp(obs_dim, action_dim, output_gain=0.1, hidden_sizes=hidden_sizes)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(initial_log_std)))

    def action_and_log_prob(self, obs, latent_action=None):
        mean = self.mean(obs)
        distribution = Normal(mean, self.log_std.clamp(-5.0, 2.0).exp())
        if latent_action is None:
            latent_action = distribution.sample()
        action = latent_action.tanh()

        # Stable log of the tanh Jacobian. Store the pre-tanh action so the
        # update can score exactly the action that generated the reward.
        log_jacobian = 2 * (math.log(2.0) - latent_action - F.softplus(-2 * latent_action))
        log_prob = (distribution.log_prob(latent_action) - log_jacobian).sum(-1)
        return action, latent_action, log_prob

    def deterministic_action(self, obs):
        return self.mean(obs).tanh()

    def numpy_snapshot(self):
        log_std = self.log_std.detach().clamp(-5.0, 2.0).cpu().numpy().copy()
        return NumpyGaussianPolicy(export_numpy_mlp(self.mean), log_std)


class GraspPolicy(Policy):
    """Bernoulli LIFT decision and a conditional four-dimensional ADJUST policy."""

    def __init__(self, obs_dim, action_dim, hidden_sizes=(64, 64), initial_log_std=-0.5):
        super().__init__()
        self.movement = TanhGaussianPolicy(obs_dim, action_dim - 1, hidden_sizes, initial_log_std)
        self.lift_logits = build_mlp(obs_dim, 1, output_gain=0.1, hidden_sizes=hidden_sizes)

    def action_and_log_prob(self, obs, latent_action=None):
        logits = self.lift_logits(obs)
        if latent_action is None:
            gate = torch.bernoulli(logits.sigmoid()).detach()
            move_latent = None
        else:
            gate = latent_action[..., -1:]
            move_latent = latent_action[..., :-1]
        move, move_latent, move_logp = self.movement.action_and_log_prob(obs, move_latent)
        lift = gate.bool()
        mode_logp = F.logsigmoid(torch.where(lift, logits, -logits)).squeeze(-1)
        logp = mode_logp + torch.where(lift.squeeze(-1), 0.0, move_logp)
        action = torch.cat((torch.where(lift, 0.0, move), gate), dim=-1)
        latent = torch.cat((torch.where(lift, 0.0, move_latent), gate), dim=-1)
        return action, latent, logp

    def deterministic_action(self, obs):
        lift = self.lift_logits(obs) >= 0
        move = self.movement.deterministic_action(obs)
        return torch.cat((torch.where(lift, 0.0, move), lift.to(move.dtype)), dim=-1)

    def numpy_snapshot(self):
        return NumpyGraspPolicy(self.movement.numpy_snapshot(),
                                export_numpy_mlp(self.lift_logits, squeeze_output=True))


class PPOActorCritic(nn.Module):
    """Compose a policy and a critic for the PPO learner."""

    def __init__(self, obs_dim, action_dim, *, policy=None, critic=None):
        super().__init__()
        if policy is not None and not isinstance(policy, Policy):
            raise TypeError("policy must implement Policy")
        if critic is not None and not isinstance(critic, Critic):
            raise TypeError("critic must implement Critic")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.policy = policy if policy is not None else GraspPolicy(obs_dim, action_dim)
        self.critic = critic if critic is not None else MLPCritic(obs_dim)

    def value(self, obs):
        return self.critic(obs)

    def action_and_value(self, obs, latent_action=None):
        action, latent, logp = self.policy.action_and_log_prob(obs, latent_action)
        return action, latent, logp, self.value(obs)

    def deterministic_action(self, obs):
        return self.policy.deterministic_action(obs)

    def snapshot(self, normalizer):
        return NumpyPolicy(
            self.policy.numpy_snapshot(),
            self.critic.numpy_snapshot(),
            normalizer.mean.copy(),
            normalizer.var.copy(),
        )
