"""Author-compatible padding bounds, retaining the project's causal layout."""
from reproductions.datasets.step_windows import StepWindows


class PolicyWindows(StepWindows):
    def __init__(self, episodes):
        super().__init__(episodes,horizon=16,n_obs_steps=2,history=1)
        self.index=[(i,t) for i,t in self.index if t<=len(self.episodes[i].obs)-8]
        if not self.index:
            raise ValueError('No windows under pad_before1/pad_after7')
