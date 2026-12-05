import math
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import torch

from fetch_pick_place.actions import ADJUST, LIFT
from fetch_pick_place.checkpoints import list_checkpoints, load_checkpoint
from fetch_pick_place.config import PPOConfig
from fetch_pick_place.env import TOUCH_HISTORY_FIELDS, make_env, make_ppo_env
from fetch_pick_place.experiment import ENCODERS, REWARDS, grid
from fetch_pick_place.training import train

CLOSE = (ADJUST, np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))


class EncoderTests(unittest.TestCase):
    def test_every_encoder_matches_its_shape_in_both_environments(self):
        grasp_env = make_ppo_env(PPOConfig())
        task_env = make_env()
        self.addCleanup(grasp_env.close)
        self.addCleanup(task_env.close)
        grasp_obs, _ = grasp_env.reset(seed=5)
        contact_obs, *_ = grasp_env.step(CLOSE)
        task_obs, _ = task_env.reset(seed=5)
        for name, make_encoder in ENCODERS.items():
            encoder = make_encoder()
            for obs in (grasp_obs, contact_obs, task_obs):
                with self.subTest(encoder=name):
                    state = encoder.encode_checked(obs)
                    self.assertEqual(state.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(state)))

    def test_touch_history_shifts_by_one_step_and_clears_on_reset(self):
        env = make_ppo_env(PPOConfig())
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=2)
        previous = np.concatenate([obs[key] for key in TOUCH_HISTORY_FIELDS])
        for _ in range(4):
            obs, *_ = env.step(CLOSE)
            np.testing.assert_allclose(obs["touch_history"][-1], previous)
            previous = np.concatenate([obs[key] for key in TOUCH_HISTORY_FIELDS])
        sim = env.unwrapped.sim
        reset_obs, _ = sim.reset(seed=2)
        self.assertFalse(np.any(reset_obs["touch_history"]))


class RewardTests(unittest.TestCase):
    def test_every_reward_is_finite_for_adjust_lift_and_timeout(self):
        for name, make_reward in REWARDS.items():
            env = make_ppo_env(PPOConfig(reward=make_reward(), episode_steps=4))
            self.addCleanup(env.close)
            with self.subTest(reward=name):
                env.reset(seed=7)
                for _ in range(3):
                    _, reward, *_ = env.step(CLOSE)
                    self.assertTrue(math.isfinite(reward))
                _, reward, terminated, _, info = env.step((LIFT, ()))
                self.assertTrue(terminated and math.isfinite(reward))
                self.assertGreaterEqual(info["lift_drift_m"], 0.0)
                env.reset(seed=7)
                for _ in range(4):
                    _, reward, _, truncated, _ = env.step(CLOSE)
                self.assertTrue(truncated and math.isfinite(reward))

    def test_successful_lift_beats_failed_lift(self):
        env = make_ppo_env(PPOConfig())
        self.addCleanup(env.close)
        env.reset(seed=3)
        for _ in range(6):
            env.step(CLOSE)
        good_obs, _, _, _, good_info = env.step((LIFT, ()))
        env.reset(seed=3)
        bad_obs, _, _, _, bad_info = env.step((LIFT, ()))  # Lift without closing the gripper.
        self.assertTrue(good_info["grasp_success"])
        self.assertFalse(bad_info["grasp_success"])
        for name, make_reward in REWARDS.items():
            reward = make_reward()
            with self.subTest(reward=name):
                self.assertGreater(
                    reward.compute_reward(good_obs, good_info), reward.compute_reward(bad_obs, bad_info)
                )


class CheckpointTests(unittest.TestCase):
    def test_last_checkpoint_matches_the_returned_run(self):
        variant = grid()[-1]
        config = PPOConfig(
            total_timesteps=48, num_envs=2, rollout_steps=8, minibatch_size=8, update_epochs=1,
            checkpoint_every_steps=20, local_rollout_threads=1, local_learner_threads=1,
        )
        config = replace(config, reward=variant.reward, state_encoder=variant.encoder)
        with tempfile.TemporaryDirectory() as directory:
            run = train(config, checkpoint_dir=directory)
            checkpoints = list_checkpoints(directory)
            # Crossing 20 and 40 steps, plus the final update at 48.
            self.assertEqual([steps for steps, _ in checkpoints], [32, 48])
            restored = load_checkpoint(checkpoints[-1][1])
        self.assertEqual(restored.config, run.config)
        for key, value in run.agent.state_dict().items():
            self.assertTrue(torch.equal(value, restored.agent.state_dict()[key]), key)
        np.testing.assert_array_equal(restored.normalizer.mean, run.normalizer.mean)
        self.assertEqual(len(restored.logs), len(run.logs))


if __name__ == "__main__":
    unittest.main()
