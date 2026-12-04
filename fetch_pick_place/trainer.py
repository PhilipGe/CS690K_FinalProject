"""Single-learner PPO training for local and Ray grasp rollouts."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .actions import PACKED_ACTION_DIM
from .checkpoints import checkpoint_payload
from .config import PPOConfig
from .critic import MLPCritic
from .policy import GraspPolicy, PPOActorCritic, RunningMeanStd


@dataclass
class TrainingRun:
    config: PPOConfig
    agent: PPOActorCritic
    normalizer: RunningMeanStd
    logs: list

    def timing_summary(self):
        rows = self.logs[1:] or self.logs
        rollout_seconds = sum(row["rollout_seconds"] for row in rows)
        update_seconds = sum(row["update_seconds"] for row in rows)
        return {
            "rollout_seconds": rollout_seconds / len(rows),
            "update_seconds": update_seconds / len(rows),
            "steps_per_second": len(rows) * self.config.batch_size / (rollout_seconds + update_seconds),
        }


class PPOTrainer:
    """Collect synchronous rollout batches and apply the PPO updates."""

    def __init__(self, config, *, policy_factory=None, critic_factory=None, checkpoint_sink=None):
        """checkpoint_sink, if given, receives checkpoint payloads (see checkpoints.py)
        every config.checkpoint_every_steps environment steps and after the last update."""
        self.config = config
        self.policy_factory = policy_factory
        self.critic_factory = critic_factory
        self.checkpoint_sink = checkpoint_sink

    def build_agent(self, obs_dim, action_dim):
        """Build from config, or call factories with (obs_dim, action_dim) and (obs_dim,)."""
        if self.policy_factory is None:
            policy = GraspPolicy(
                obs_dim, action_dim,
                hidden_sizes=self.config.policy_hidden_sizes,
                initial_log_std=self.config.initial_policy_log_std,
            )
        else:
            policy = self.policy_factory(obs_dim, action_dim)
        if self.critic_factory is None:
            critic = MLPCritic(obs_dim, hidden_sizes=self.config.critic_hidden_sizes)
        else:
            critic = self.critic_factory(obs_dim)
        return PPOActorCritic(obs_dim, action_dim, policy=policy, critic=critic)

    def fit(self, backend):
        """Train with a matching backend and close its workers on exit."""
        if backend.config != self.config:
            raise ValueError("The trainer and rollout backend must use the same PPO config")
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(backend.learner_threads)
        try:
            return self._fit(backend)
        finally:
            try:
                backend.close()
            finally:
                torch.set_num_threads(previous_threads)

    def _fit(self, backend):
        config = self.config
        torch.manual_seed(config.seed)
        rng = np.random.default_rng(config.seed)

        obs_dim = config.state_encoder.expected_shape[0]
        normalizer = RunningMeanStd(obs_dim)
        agent = self.build_agent(obs_dim, PACKED_ACTION_DIM)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)
        steps, count = config.rollout_steps, config.num_envs
        batch_size, num_updates = config.batch_size, config.num_updates
        logs = []
        recent_returns = deque(maxlen=100)
        recent_successes = deque(maxlen=100)
        backend.start()

        for update in range(1, num_updates + 1):
            fraction = 1.0 - (update - 1) / num_updates
            optimizer.param_groups[0]["lr"] = fraction * config.learning_rate
            rollout_started = perf_counter()
            batch = backend.collect(agent.snapshot(normalizer))
            rollout_seconds = perf_counter() - rollout_started

            update_started = perf_counter()
            for _, _, ep_return, success in batch.episodes:
                recent_returns.append(ep_return)
                recent_successes.append(success)

            obs_buf = torch.from_numpy(batch.obs)
            latent_buf = torch.from_numpy(batch.latent)
            logp_buf = torch.from_numpy(batch.logp)
            value_buf = torch.from_numpy(batch.value)
            raw_obs, final_obs = batch.raw_obs, batch.final_obs
            base_rewards = batch.reward
            terminated, episode_ended = batch.terminated, batch.ended

            rewards = torch.from_numpy(base_rewards)
            bootstrap = torch.from_numpy(~terminated)
            trace = torch.from_numpy(~episode_ended)
            with torch.no_grad():
                next_values = agent.value(torch.from_numpy(normalizer.normalize(final_obs)))
                advantages = torch.empty_like(rewards)
                gae = torch.zeros(count)
                for t in reversed(range(steps)):
                    delta = rewards[t] + config.gamma * bootstrap[t] * next_values[t] - value_buf[t]
                    gae = delta + config.gamma * config.gae_lambda * trace[t] * gae
                    advantages[t] = gae
                returns = advantages + value_buf

            train_obs = obs_buf.flatten(0, 1)
            train_latent = latent_buf.flatten(0, 1)
            old_logp = logp_buf.flatten()
            old_values = value_buf.flatten()
            returns = returns.flatten()
            advantages = advantages.flatten()
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            for _ in range(config.update_epochs):
                epoch_kl = []
                batches = rng.permutation(batch_size)
                for start in range(0, batch_size, config.minibatch_size):
                    mb = torch.from_numpy(batches[start:start + config.minibatch_size])
                    _, _, new_logp, new_values = agent.action_and_value(train_obs[mb], train_latent[mb])
                    log_ratio = new_logp - old_logp[mb]
                    ratio = log_ratio.exp()
                    clipped_ratio = ratio.clamp(1 - config.clip_coef, 1 + config.clip_coef)
                    policy_loss = -torch.minimum(
                        ratio * advantages[mb], clipped_ratio * advantages[mb]
                    ).mean()
                    clipped_values = old_values[mb] + (new_values - old_values[mb]).clamp(
                        -config.clip_coef, config.clip_coef
                    )
                    value_loss = 0.5 * torch.maximum(
                        (new_values - returns[mb]).square(),
                        (clipped_values - returns[mb]).square(),
                    ).mean()

                    with torch.no_grad():
                        epoch_kl.append(((ratio - 1) - log_ratio).mean().item())
                    optimizer.zero_grad()
                    (policy_loss + config.value_coef * value_loss).backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
                    optimizer.step()

                approx_kl = float(np.mean(epoch_kl))
                if approx_kl > config.target_kl:
                    break

            normalizer.update(raw_obs.reshape(-1, obs_dim))
            update_seconds = perf_counter() - update_started
            row = {
                "steps": update * batch_size,
                "return": float(np.mean(recent_returns)) if recent_returns else np.nan,
                "final_success": float(np.mean(recent_successes)) if recent_successes else np.nan,
                "approx_kl": approx_kl,
                "rollout_seconds": rollout_seconds,
                "update_seconds": update_seconds,
                "steps_per_second": batch_size / (rollout_seconds + update_seconds),
            }
            logs.append(row)
            every = config.checkpoint_every_steps
            if self.checkpoint_sink is not None and every and (
                row["steps"] // every > (row["steps"] - batch_size) // every or update == num_updates
            ):
                self.checkpoint_sink(checkpoint_payload(
                    agent, normalizer, update=update, steps=row["steps"], logs=logs,
                ))
            if update == 1 or update % 10 == 0 or update == num_updates:
                print(
                    f"Steps {row['steps']:>8,} | episode return {row['return']:7.2f} | "
                    f"final success {row['final_success']:6.1%} | KL {approx_kl:.3f} | "
                    f"rollout {rollout_seconds:.2f}s | update {update_seconds:.2f}s | "
                    f"{row['steps_per_second']:.0f} steps/s",
                    flush=True,
                )

        return TrainingRun(config, agent.eval(), normalizer, logs)
