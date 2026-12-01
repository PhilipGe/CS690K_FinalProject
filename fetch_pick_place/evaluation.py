"""Deterministic PPO evaluation and selection of episodes for replay."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .env import make_ppo_env
from .replay import EpisodeRecording, capture_state


@dataclass
class EpisodeResult:
    seed: int
    episode_return: float
    final_distance_m: float
    final_success: bool
    ever_success: bool
    recording: Optional[EpisodeRecording] = None


class PPOEvaluator:
    def __init__(self, run):
        self.run = run

    @torch.no_grad()
    def grasp_action(self, observation):
        state = self.run.config.state_encoder.encode_checked(observation)
        normalized = self.run.normalizer.normalize(state)
        return self.run.agent.deterministic_action(
            torch.from_numpy(normalized)
        ).numpy()

    @torch.no_grad()
    def _run_episode(self, env, seed, replay_title=None):
        obs, _ = env.reset(seed=seed)
        sim = env.unwrapped
        states = [capture_state(sim)] if replay_title is not None else None
        episode_return = 0.0
        ever_succeeded = False
        finished = False
        while not finished:
            state = self.run.config.state_encoder.encode_checked(obs)
            features = self.run.normalizer.normalize(state)
            action = self.run.agent.deterministic_action(torch.from_numpy(features)).numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            ever_succeeded |= bool(info["is_success"])
            finished = terminated or truncated
            if states is not None:
                states.append(capture_state(sim))

        recording = (
            EpisodeRecording(sim.model, np.stack(states), sim.dt, replay_title)
            if states is not None else None
        )
        return EpisodeResult(
            seed,
            episode_return,
            np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]),
            bool(info["is_success"]),
            ever_succeeded,
            recording,
        )

    def score_episodes(self, episodes=20, first_seed=10_000):
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        env = make_ppo_env(self.run.config)
        try:
            return [
                self._run_episode(env, seed)
                for seed in range(first_seed, first_seed + episodes)
            ]
        finally:
            env.close()

    def evaluate(self, episodes=20, first_seed=10_000):
        rows = self.score_episodes(episodes, first_seed)
        return {
            "return": float(np.mean([row.episode_return for row in rows])),
            "final_distance_m": float(np.mean([row.final_distance_m for row in rows])),
            "final_success": float(np.mean([row.final_success for row in rows])),
            "ever_success": float(np.mean([row.ever_success for row in rows])),
        }

    def record(self, seed, label=None):
        title = f"Deterministic PPO · Seed {seed}"
        if label is not None:
            title = f"{label} by episode return · {title}"
        env = make_ppo_env(self.run.config)
        try:
            return self._run_episode(env, seed, replay_title=title)
        finally:
            env.close()

    def record_selected(self, selection, first_seed=10_000, episodes=20):
        if selection == "seed":
            return [self.record(first_seed)]
        if selection not in ("best", "worst", "both"):
            raise ValueError('selection must be "seed", "best", "worst", or "both"')

        print(f"Scoring {episodes} episodes from seed {first_seed} by episode return.")
        rows = self.score_episodes(episodes, first_seed)
        ranked = [
            ("Best", max(rows, key=lambda row: row.episode_return)),
            ("Worst", min(rows, key=lambda row: row.episode_return)),
        ]
        return [
            self.record(row.seed, label)
            for label, row in ranked
            if selection in ("both", label.lower())
        ]
