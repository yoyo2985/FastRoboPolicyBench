"""Gather padded, contiguous action targets without crossing episode boundaries."""
import numpy as np
import torch


class FutureChunks:
    def __init__(self, episodes, chunk_size, norm, device):
        ends = np.cumsum([len(episode.obs) for episode in episodes])
        obs = np.concatenate([episode.obs for episode in episodes])
        acts = np.concatenate([episode.action for episode in episodes])
        self.obs = torch.from_numpy(norm.encode_obs(obs)).to(device)
        self.action = torch.from_numpy(norm.encode_action(acts)).to(device)
        self.last = torch.from_numpy(np.repeat(ends - 1, np.diff(ends, prepend=0))).to(device)
        self.delta = torch.arange(chunk_size, device=device)

    def batch(self, starts):
        indices = starts[:, None] + self.delta[None, :]
        last = self.last[starts, None]
        return self.obs[starts], self.action[torch.minimum(indices, last)], indices > last
