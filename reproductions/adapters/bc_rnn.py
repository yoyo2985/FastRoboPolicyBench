"""Use the original robomimic BC_RNN with the CPS policy interface."""
import numpy as np
import torch

from reproductions.datasets.episodes import PUSHT_ACTION_BOUNDS


class PushTBCPolicy:
    def __init__(self, algo, norm, device, action_chunk=1, bounds=PUSHT_ACTION_BOUNDS):
        self.algo = algo
        self.norm = norm
        self.device = device
        self.action_chunk = action_chunk
        self.bounds = bounds
        self.forward_calls = 0

    def reset(self, batch_size: int, seed: int):
        self.batch_size = batch_size
        self.algo.reset()
        self.forward_calls = 0

    @torch.no_grad()
    def predict(self, obs):
        state = np.asarray(obs, dtype=np.float32)
        single = state.ndim == 1
        state = np.atleast_2d(state)
        if state.shape != (self.batch_size, self.norm.obs_mean.size) or not np.isfinite(state).all():
            raise ValueError("Unexpected state shape or non-finite input")
        encoded = torch.from_numpy(self.norm.encode_obs(state)).to(self.device)
        # In C=2, the second native recurrent prediction advances hidden state
        # with the last sampled observation held, before either action is sent.
        action = torch.stack([self.algo.get_action({"state": encoded}) for _ in range(self.action_chunk)], dim=1)
        self.forward_calls += self.action_chunk
        if action.shape != (self.batch_size, self.action_chunk, self.norm.action_center.size) or not torch.isfinite(action).all():
            raise ValueError("Unexpected BC-RNN action shape or non-finite output")
        decoded = self.norm.decode_action(action.cpu().numpy())
        if self.bounds is not None:
            decoded = decoded.clip(*self.bounds)
        return decoded[0] if single else decoded

    def get_stats(self):
        return {"model_forward_calls": self.forward_calls, "nfe": 0, "action_chunk": self.action_chunk}
