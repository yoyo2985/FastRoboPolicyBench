import unittest

import numpy as np
import torch

from reproductions.datasets.chunks import FutureChunks
from reproductions.datasets.cps_tasks import decode_absolute_action, encode_absolute_action
from reproductions.datasets.episodes import Episode, Normalization, SequenceWindows, episode_split
from reproductions.evaluation.rollout import episode_score, rollout_episode
from reproductions.evaluation.pusht import batched_rollout


class DataTests(unittest.TestCase):
    def test_chunk_padding_does_not_cross_episode(self):
        values = np.arange(8, dtype=np.float32)[:, None]
        episodes = [Episode(i, "pusht", values[4*i:4*i+4], values[4*i:4*i+4], "test fixture")
                    for i in range(2)]
        norm = Normalization.fit(episodes)
        replay = FutureChunks(episodes, 3, norm, torch.device("cpu"))
        _, actions, mask = replay.batch(torch.tensor([2, 3, 4]))
        np.testing.assert_allclose(norm.decode_action(actions.numpy())[..., 0],
                                   [[2, 3, 3], [3, 3, 3], [4, 5, 6]], atol=1e-6)
        self.assertEqual(mask.tolist(), [[False, False, True], [False, True, True], [False, False, False]])

    def test_absolute_rotation_and_grippers_round_trip(self):
        original = np.array([[.4, -.2, .8, .1, .2, -.3, -1, .3, .6, .5, -.4, .9, .1, 1]],
                            dtype=np.float32)
        encoded = encode_absolute_action(original, 2)
        self.assertEqual(encoded.shape, (1, 20))
        np.testing.assert_array_equal(encoded[0, [9, 19]], [-1, 1])
        np.testing.assert_allclose(decode_absolute_action(encoded, 2), original, atol=1e-6)

    def test_windows_follow_episode_and_time_order(self):
        episodes = [
            Episode(i, "pusht", np.arange(i * 10, i * 10 + 4, dtype=np.float32)[:, None],
                    np.arange(i * 10, i * 10 + 4, dtype=np.float32)[:, None], "test fixture")
            for i in range(4)
        ]
        train, valid = episode_split(episodes, seed=42, val_ratio=0.25)
        self.assertFalse({ep.episode_id for ep in train} & {ep.episode_id for ep in valid})
        norm = Normalization.fit(train)
        windows = SequenceWindows(train, 3, norm)
        self.assertEqual(len(windows), 2 * len(train))
        for index, (episode_id, offset) in enumerate(windows.windows):
            actual = norm.decode_action(windows[index]["actions"])
            np.testing.assert_allclose(actual, episodes[episode_id].action[offset:offset + 3], atol=1e-6)


class EnvironmentFixture:
    def __init__(self, stop):
        self.stop = stop

    def seed(self, seed):
        self.initial_seed = seed

    def reset(self):
        self.actions = []
        return np.array([0.0])

    def step(self, action):
        self.actions.append(action.item())
        done = len(self.actions) == self.stop
        return np.array([len(self.actions)]), float(done), done, {}


class ChunkPolicyFixture:
    def reset(self, batch_size, seed):
        self.calls = 0
        self.initial_seed = seed

    def predict(self, obs):
        self.calls += 1
        return np.array([[self.calls * 2.0 - 1], [self.calls * 2.0]])

    def get_stats(self):
        return {"calls": self.calls}


class EvaluationTests(unittest.TestCase):
    def test_batch_stops_done_slots_without_dropping_live_observations(self):
        class PushTFixture(EnvironmentFixture):
            def state(self):
                return np.r_[np.full(20, len(self.actions)), np.ones(20)]

            def reset(self):
                super().reset()
                return self.state()

            def step(self, action):
                _, reward, done, info = super().step(action[:1])
                return self.state(), reward, done, info

        class BatchedPolicy:
            def reset(self, batch_size, seed):
                self.size = batch_size
                self.decisions = []
                self.history = []

            def predict(self, obs):
                self.decisions.append(obs[:, 0].tolist())
                return np.ones((self.size, 2, 2))

            def observe(self, obs):
                self.history.append(obs[:, 0].tolist())

        envs = [PushTFixture(stop=1), PushTFixture(stop=3)]
        policy = BatchedPolicy()
        results, counts, _ = batched_rollout(envs, policy, "pusht", 13, 42)
        self.assertEqual([r["first_success_step"] for r in results], [1, 3])
        self.assertEqual(counts, [3, 1])
        self.assertEqual(policy.decisions, [[0, 0], [1, 2]])
        self.assertEqual(policy.history, [[1, 1], [1, 2], [1, 3]])

    def test_two_actions_then_new_prediction_and_early_termination(self):
        env = EnvironmentFixture(stop=3)
        policy = ChunkPolicyFixture()
        details = rollout_episode("pusht", env, policy, max_steps=300, scene_seed=13, inference_seed=42)
        self.assertEqual(env.actions, [1, 2, 3])
        self.assertEqual((env.initial_seed, policy.initial_seed), (13, 42))
        self.assertEqual(details["policy"]["calls"], 2)
        self.assertEqual(details["first_success_step"], 3)

    def test_chunk_is_shortened_at_max_steps(self):
        env = EnvironmentFixture(stop=30)
        details = rollout_episode(
            "pusht", env, ChunkPolicyFixture(), max_steps=1, scene_seed=13, inference_seed=42)
        self.assertEqual(env.actions, [1])
        self.assertIsNone(details["first_success_step"])

    def test_historical_reward_rules(self):
        self.assertEqual(episode_score("blockpush", [0.0, 0.49, 0.49]), (0.49, False))
        self.assertEqual(episode_score("blockpush", [0.0, 0.49, 0.5]), (0.99, True))
        self.assertEqual(episode_score("pusht", [0.4, 0.99, 0.1]), (0.99, False))
        self.assertEqual(episode_score("transport", [0, 1, 0]), (1.0, True))


if __name__ == "__main__":
    unittest.main()
