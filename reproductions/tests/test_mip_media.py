import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from reproductions.acceleration_methods.evaluate_mip import audit_media


class MediaParityTests(unittest.TestCase):
    def test_roundoff_permitted_but_changed_action_or_success_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for phase in ('statistics', 'media'):
                (root/phase).mkdir()
                (root/phase/'episodes.json').write_text(json.dumps([
                    dict(seed=1, success=False, steps=1, score=.5)]))
            first = dict(**{'0_states': np.zeros((2,20)), '0_actions': np.ones((1,2)),
                            '0_rewards': np.array([.5]), '0_terminations': np.array([False])})
            second = {k: v.copy() for k,v in first.items()}
            second['0_rewards'][0] += 5e-16
            np.savez(root/'statistics/trajectories.npz', **first)
            np.savez(root/'media/trajectories.npz', **second)
            self.assertTrue(audit_media(root)['behavior_equal'])
            second['0_actions'][0,0] += 1e-8
            np.savez(root/'media/trajectories.npz', **second)
            self.assertFalse(audit_media(root)['behavior_equal'])
            np.savez(root/'media/trajectories.npz', **first)
            (root/'media/episodes.json').write_text(json.dumps([
                dict(seed=1, success=True, steps=1, score=.5)]))
            self.assertFalse(audit_media(root)['behavior_equal'])


if __name__ == '__main__':
    unittest.main()
