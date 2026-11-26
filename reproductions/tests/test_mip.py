"""Behavioral tests for the project interface around pinned author MIP."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from reproductions.adapters.mip_policy import MIPPolicy, build
from reproductions.datasets.step_windows import StepWindows
from reproductions.train.train_mip import StatefulBatches


class MIPTests(unittest.TestCase):
    def test_sampler_restores_exact_next_batches(self):
        first = StatefulBatches(17, 4, 42)
        first.next(); first.next()
        saved = first.state_dict()
        second = StatefulBatches(17, 4, 99); second.load_state_dict(saved)
        for _ in range(12):
            self.assertEqual(first.next(), second.next())

    def test_causal_alignment_and_boundary(self):
        e = SimpleNamespace(obs=np.arange(60).reshape(3, 20), action=np.array([[10, 11], [20, 21], [30, 31]]), episode_id=0)
        d = StepWindows([e], 16, 2, 1)
        np.testing.assert_equal(d[1]['obs'], e.obs[:2])
        np.testing.assert_equal(d[1]['action'][1], e.action[1])
        np.testing.assert_equal(d[0]['obs'][0], d[0]['obs'][1])
        np.testing.assert_equal(d[2]['action'][-1], e.action[-1])

    def test_normalization_history_chunk_and_reset(self):
        class Net(torch.nn.Module):
            def forward(self, *args):
                return None
        class Flow(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.net = Net()
        inputs = []
        def sample(cfg, flow, encoder, zeros, obs):
            inputs.append(obs.clone()); flow.net(); flow.net()
            return torch.arange(32).reshape(1, 16, 2).float()
        norm = {'obs.scale': torch.ones(20)*2, 'obs.offset': torch.ones(20),
                'action.scale': torch.ones(2)*.5, 'action.offset': torch.ones(2)*3}
        p = MIPPolicy(Flow(), torch.nn.Identity(), None, sample, norm, 'cpu')
        a = p.predict(np.zeros((1, 20)))
        np.testing.assert_equal(a[0, 0], [-2, 0])  # output index 1, inverse scale
        self.assertEqual(p.get_stats()['nfe'], 2)
        p.observe(np.ones((1, 20))); p.predict(np.ones((1, 20)))
        torch.testing.assert_close(inputs[-1][0, 0], torch.ones(20))
        torch.testing.assert_close(inputs[-1][0, 1], torch.ones(20)*3)
        p.reset(1, 42); p.predict(np.ones((1, 20))*4)
        torch.testing.assert_close(inputs[-1][:, 0], inputs[-1][:, 1])
        self.assertEqual(p.get_stats()['teacher_calls'], 0)
        self.assertEqual(p.get_stats()['nfe'], 2)

    @unittest.skipUnless(os.environ.get('MIP_UPSTREAM'), 'Set MIP_UPSTREAM for author core test')
    def test_author_real_shapes_gradient_and_strict_reload(self):
        flow, encoder, cfg, loss_fn, sampler = build(Path(os.environ['MIP_UPSTREAM']), 'cpu')
        x, y = torch.randn(2, 2, 20), torch.randn(2, 16, 2)
        loss, _ = loss_fn(cfg, flow, encoder, None, y, x, torch.ones(2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in flow.parameters()))
        flow.eval(); encoder.eval()
        with torch.no_grad():
            first = sampler(cfg, flow, encoder, torch.zeros_like(y), x)
        replacement, replacement_encoder, _, _, _ = build(Path(os.environ['MIP_UPSTREAM']), 'cpu')
        replacement.load_state_dict(flow.state_dict(), strict=True)
        replacement_encoder.load_state_dict(encoder.state_dict(), strict=True)
        replacement.eval(); replacement_encoder.eval()
        with torch.no_grad():
            second = sampler(cfg, replacement, replacement_encoder, torch.zeros_like(y), x)
        self.assertEqual(tuple(first.shape), (2, 16, 2))
        torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
