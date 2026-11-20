import importlib.util
import unittest

import numpy as np
import torch


@unittest.skipUnless(importlib.util.find_spec("diffusion_policy"), "requires the CPS SDP environment")
class SDPBufferTests(unittest.TestCase):
    def test_native_buffer_retains_future_slots_and_refills_with_max_noise(self):
        if importlib.util.find_spec("diffusion_policy.policy.tedi_unet_lowdim_policy") is None:
            self.skipTest("requires the official TEDi source")

        from diffusion_policy.model.common.normalizer import LinearNormalizer
        from reproductions.adapters.sdp import PushTSDPPolicy, create_sdp

        class ZeroNoisePrediction(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.schedule = []

            def forward(self, sample, timestep, **kwargs):
                self.schedule.append(timestep.clone())
                return torch.zeros_like(sample)

        settings = {"task": "pusht", "n_obs_steps": 2, "n_action_steps": 8, "horizon": 20,
                    "noise_steps": 4, "down_dims": [8, 16], "diffusion_step_embed_dim": 16,
                    "buffer_init": "zero"}
        device = torch.device("cpu")
        native = create_sdp(settings, device).eval()
        native.model = ZeroNoisePrediction()
        norm = LinearNormalizer()
        norm.fit({"obs": torch.stack([torch.zeros(20), torch.ones(20)]),
                  "action": torch.stack([torch.zeros(2), torch.ones(2)])}, mode="limits")
        native.set_normalizer(norm)
        policy = PushTSDPPolicy(native, device)
        obs = np.zeros(20, dtype=np.float32)
        start_noise = [1] * 9 + [3] * 11

        policy.reset(1, 42)
        torch.manual_seed(42)
        first = policy.predict(obs)
        self.assertEqual(first.shape, (8, 2))
        self.assertTrue(np.isfinite(first).all())
        self.assertEqual(native.model.schedule[0].tolist(), [start_noise])
        self.assertEqual(native.buffer_diff_steps.tolist(), [start_noise])
        future = native.action_buffer[:, 1:9].clone()
        # The next call starts with the future actions retained by the previous shift.
        actual = []
        hook = native.model.register_forward_pre_hook(lambda _module, args: actual.append(args[0].clone()))
        for _ in range(8):
            policy.observe(obs)
        try:
            policy.predict(obs)
        finally:
            hook.remove()
        torch.testing.assert_close(actual[0][:, 1:9], future)
        self.assertEqual(native.model.schedule[2].tolist(), [start_noise])
        self.assertEqual(policy.get_stats()["nfe"], 4)

        policy.reset(1, 42)
        self.assertIsNone(native.action_buffer)
        self.assertIsNone(native.buffer_diff_steps)
        self.assertEqual(policy.get_stats()["nfe"], 0)
        torch.manual_seed(42)
        np.testing.assert_array_equal(policy.predict(obs), first)
