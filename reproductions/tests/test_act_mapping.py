import importlib.util
import unittest

import torch


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "requires the CPS ACT environment")
class ACTStateMappingTests(unittest.TestCase):
    def test_blockpush_retains_all_coordinates_and_accepts_the_official_training_batch(self):
        from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
        from reproductions.adapters.act import act_inputs, create_act

        settings = {"task": "blockpush", "chunk_size": 11, "n_action_steps": 2,
                    "dim_model": 32, "dim_feedforward": 64, "learning_rate": 1e-4}
        model = create_act(settings, torch.device("cpu"))
        model.train()
        obs = torch.arange(16, dtype=torch.float32).repeat(2, 1) / 16
        mapped = act_inputs(obs, model)
        self.assertTrue(torch.equal(mapped[OBS_STATE], obs[..., 6:10]))
        self.assertTrue(torch.equal(mapped[OBS_ENV_STATE], torch.cat([obs[..., :6], obs[..., 10:]], -1)))
        action = torch.zeros((2, 11, 2))
        padding = torch.zeros((2, 11), dtype=torch.bool)
        padding[0, 8:] = True
        loss, components = model({**mapped, ACTION: action, "action_is_pad": padding})
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("kld_loss", components)
