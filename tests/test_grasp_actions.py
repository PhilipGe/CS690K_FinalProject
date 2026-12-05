import unittest

import numpy as np
import torch

from fetch_pick_place.actions import ADJUST, LIFT, PACKED_ACTION_DIM
from fetch_pick_place.config import PPOConfig
from fetch_pick_place.env import make_ppo_env
from fetch_pick_place.policy import GraspPolicy


class GraspActionTests(unittest.TestCase):
    def test_only_lift_terminates_the_grasp(self):
        env = make_ppo_env(PPOConfig(episode_steps=16))
        self.addCleanup(env.close)
        adjust = (ADJUST, np.zeros(4, dtype=np.float32))
        for adjustments in (0, 12):
            env.reset(seed=3)
            for _ in range(adjustments):
                _, _, terminated, truncated, _ = env.step(adjust)
                self.assertFalse(terminated or truncated)
            _, _, terminated, truncated, info = env.step((LIFT, ()))
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertIn("grasp_success", info)

        env.reset(seed=3)
        for _ in range(16):
            _, _, terminated, truncated, info = env.step(adjust)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["grasp_success"])

    def test_rollout_and_learner_score_the_same_branch(self):
        rng = np.random.default_rng(23)
        obs = np.zeros((64, 34), dtype=np.float32)
        policy = GraspPolicy(obs.shape[-1], PACKED_ACTION_DIM)
        actions, latent, rollout_logp = policy.numpy_snapshot()(obs, rng)
        self.assertEqual(set(actions[:, -1]), {ADJUST, LIFT})
        scored_actions, _, learner_logp = policy.action_and_log_prob(
            torch.from_numpy(obs), torch.from_numpy(latent)
        )
        np.testing.assert_allclose(scored_actions.detach(), actions, atol=1e-6)
        np.testing.assert_allclose(learner_logp.detach(), rollout_logp, atol=1e-5)
        learner_logp[actions[:, -1] == LIFT].sum().backward()
        for param in policy.movement.parameters():
            self.assertTrue(param.grad is None or torch.count_nonzero(param.grad) == 0)
