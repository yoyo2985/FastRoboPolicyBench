import unittest
from types import SimpleNamespace
import numpy as np
from reproductions.datasets.step_windows import StepWindows


def episode(offset=0, length=5):
    return SimpleNamespace(episode_id=offset, obs=np.arange(length)[:, None] + offset,
                           action=np.arange(length)[:, None] + offset + 100)


class StepWindowTests(unittest.TestCase):
    def test_history_is_strictly_past_and_observations_end_now(self):
        sample = StepWindows([episode()], horizon=4, history=2)[3]
        np.testing.assert_array_equal(sample['obs'][:, 0], [2, 3])
        np.testing.assert_array_equal(sample['prev_action'][:, 0], [101, 102])
        np.testing.assert_array_equal(sample['action'][:, 0], [102, 103, 104, 104])
        np.testing.assert_array_equal(sample['target_valid'], [True, True, True, False])

    def test_initial_history_has_no_future_labels(self):
        sample = StepWindows([episode()], horizon=4, history=2)[0]
        np.testing.assert_array_equal(sample['prev_action'], [[0], [0]])
        self.assertFalse(sample['history_valid'].any())
        np.testing.assert_array_equal(sample['obs'], [[0], [0]])
        np.testing.assert_array_equal(sample['target_valid'], [False, True, True, True])

    def test_single_step_episode_masks_padded_targets(self):
        sample = StepWindows([episode(length=1)], horizon=4, history=2)[0]
        np.testing.assert_array_equal(sample['target_valid'], [False, True, False, False])
        np.testing.assert_array_equal(sample['action'], [[100]] * 4)

    def test_new_episode_never_inherits_previous_actions(self):
        samples = StepWindows([episode(), episode(1000)], history=2)
        first = samples[5]
        self.assertEqual(first['episode_id'], 1000)
        self.assertFalse(first['history_valid'].any())
        np.testing.assert_array_equal(first['prev_action'], [[0], [0]])
        np.testing.assert_array_equal(first['obs'], [[1000], [1000]])

    def test_mutating_future_actions_does_not_change_inputs(self):
        source = episode()
        samples = StepWindows([source], horizon=4, history=2)
        before = samples[2]
        source.action[2:] = -999
        after = samples[2]
        np.testing.assert_array_equal(before['prev_action'], after['prev_action'])
        np.testing.assert_array_equal(before['obs'], after['obs'])
        self.assertFalse(np.array_equal(before['action'], after['action']))

    def test_invalid_horizons_and_empty_episode_rejected(self):
        for args in [dict(history=0), dict(horizon=1, n_obs_steps=2)]:
            with self.assertRaises(ValueError):
                StepWindows([episode()], **args)
        with self.assertRaises(ValueError):
            StepWindows([episode(length=0)])


if __name__ == '__main__':
    unittest.main()
