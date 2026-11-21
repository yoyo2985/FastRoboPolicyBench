from contextlib import redirect_stdout
import importlib.util
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(importlib.util.find_spec("diffusion_policy"), "requires the locked RTI-DP source")
class FastDiffusionTests(unittest.TestCase):
    def setUp(self):
        from diffusers import DDPMScheduler
        from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy

        class NoiseModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.1))
                self.timesteps = []

            def forward(self, sample, timestep, local_cond=None, global_cond=None):
                self.timesteps.append(int(timestep))
                return self.weight * sample

        original = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2",
                                 variance_type="fixed_small", prediction_type="epsilon", clip_sample=True)
        with redirect_stdout(io.StringIO()):
            self.dp = DiffusionUnetLowdimPolicy(NoiseModel(), original, horizon=16,
                                                obs_dim=20, action_dim=2, n_action_steps=8,
                                                n_obs_steps=2, oa_step_convention=True).eval()
        self.dp.normalizer.fit({"obs": torch.tensor([[0.0] * 20, [10.0] * 20]),
                                "action": torch.tensor([[10.0, -50.0], [30.0, 150.0]])})

    @torch.no_grad()
    def test_preserves_alphas_weights_inpainting_and_action_slice(self):
        from reproductions.adapters.fast_diffusion import configure_ddim, profiler_free_sampler

        state = {name: value.clone() for name, value in self.dp.state_dict().items()}
        alphas = self.dp.noise_scheduler.alphas_cumprod.clone()
        execution = configure_ddim(self.dp, "pusht", 20, 4)
        self.dp.conditional_sample, _ = profiler_free_sampler(self.dp)
        self.assertEqual(execution["timesteps"], list(range(95, -1, -5)))
        self.assertEqual(execution["eta"], 0.0)
        self.assertEqual(execution["first_action_index"], 1)
        torch.testing.assert_close(alphas, self.dp.noise_scheduler.alphas_cumprod, rtol=0, atol=0)
        for name, value in self.dp.state_dict().items():
            torch.testing.assert_close(state[name], value, rtol=0, atol=0)

        obs = torch.linspace(1, 8, 2 * 20).reshape(1, 2, 20)
        with redirect_stdout(io.StringIO()):
            result = self.dp.predict_action({"obs": obs})
        self.assertEqual(result["action"].shape, (1, 4, 2))
        torch.testing.assert_close(result["action"], result["action_pred"][:, 1:5], rtol=0, atol=0)
        torch.testing.assert_close(result["obs_pred"][:, :2], obs)
        normalized = self.dp.normalizer["action"].normalize(result["action"])
        self.assertTrue(normalized.isfinite().all())
        self.assertLessEqual(normalized.abs().max().item(), 1.000001)
        self.assertEqual(self.dp.model.timesteps, execution["timesteps"])

    @torch.no_grad()
    def test_batch_matches_single_given_the_same_trajectory_noise(self):
        from reproductions.adapters.baselines import FrozenPolicy
        from reproductions.adapters.fast_diffusion import configure_ddim, profiler_free_sampler

        execution = configure_ddim(self.dp, "pusht", 10, 8)
        self.dp.conditional_sample, _ = profiler_free_sampler(self.dp)
        policy = FrozenPolicy(self.dp, self.dp, "ddim", "pusht", torch.device("cpu"), 8, execution)
        obs = np.arange(200, dtype=np.float32).reshape(10, 20) / 20
        noise = torch.linspace(-3, 3, 10 * 16 * 22).reshape(10, 16, 22)
        policy.reset(10, 42)
        with patch("torch.randn", return_value=noise.clone()):
            batch = policy.predict(obs)
        self.assertEqual(batch.shape, (10, 8, 2))
        self.assertEqual(policy.get_stats()["nfe"], 10)
        for i, row in enumerate(obs):
            with self.subTest(row=i):
                policy.reset(1, 42)
                self.assertEqual(policy.get_stats()["nfe"], 0)
                self.assertFalse(policy.history)
                with patch("torch.randn", return_value=noise[i:i+1].clone()):
                    single = policy.predict(row)
                np.testing.assert_array_equal(batch[i], single)
                self.assertEqual(policy.get_stats()["nfe"], 10)

    def test_rejects_invalid_budget_and_chunk_without_mutating_dp(self):
        from reproductions.adapters.fast_diffusion import configure_ddim

        original = self.dp.noise_scheduler
        for steps, chunk in ((0, 8), (101, 8), (20, 0), (20, 16)):
            with self.subTest(steps=steps, chunk=chunk), self.assertRaises(ValueError):
                configure_ddim(self.dp, "pusht", steps, chunk)
        self.assertIs(self.dp.noise_scheduler, original)
        self.assertEqual(self.dp.n_action_steps, 8)
