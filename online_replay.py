"""CPU replay of synchronous online transitions with task-balanced sequence sampling."""
from collections import deque
import numpy as np
import torch


class OnlineReplay:
    def __init__(self, cfg):
        self.device = cfg.device
        self.tasks = len(cfg.tasks)
        self.capacity = cfg.replay_per_task
        self.horizon, self.batch = cfg.horizon, cfg.batch_size
        self.steps = 0
        self.streak = [0] * self.tasks
        self.starts = [deque() for _ in cfg.tasks]
        shape = (self.capacity, self.tasks)
        self.storage = {
            "obs": torch.empty(*shape, cfg.obs_shape["state"][0]),
            "next_obs": torch.empty(*shape, cfg.obs_shape["state"][0]),
            "action": torch.empty(*shape, cfg.action_dim),
            "reward": torch.empty(*shape, 1),
            "terminated": torch.empty(*shape, 1),
        }

    def add(self, obs, action, reward, terminated, next_obs, done):
        index = self.steps % self.capacity
        for key, value in (("obs", obs), ("action", action), ("reward", reward),
                           ("terminated", terminated), ("next_obs", next_obs)):
            self.storage[key][index].copy_(value)
        for i, windows in enumerate(self.starts):
            if windows and windows[0] <= self.steps - self.capacity:
                windows.popleft()
            self.streak[i] += 1
            if self.streak[i] >= self.horizon:
                windows.append(self.steps - self.horizon + 1)
            if done[i]:
                self.streak[i] = 0
        self.steps += 1

    def ready(self):
        return all(self.starts)

    def sample(self):
        per_task = self.batch // self.tasks
        starts = [w[k] for w in self.starts for k in np.random.randint(len(w), size=per_task)]
        tasks = torch.arange(self.tasks).repeat_interleave(per_task)
        indices = (torch.arange(self.horizon)[:, None] + torch.tensor(starts)) % self.capacity
        obs = torch.cat([self.storage["obs"][indices, tasks],
                         self.storage["next_obs"][indices[-1:], tasks]])
        fields = [obs] + [self.storage[k][indices, tasks] for k in ("action", "reward", "terminated")] + [tasks]
        return tuple(x.to(self.device) for x in fields)

    def state(self):
        count = min(self.steps, self.capacity)
        return dict(steps=self.steps, starts=[list(w) for w in self.starts],
                    storage={k: v[:count].clone() for k, v in self.storage.items()})

    def restore(self, state):
        self.steps = state["steps"]
        self.starts = [deque(w) for w in state["starts"]]
        for k, v in state["storage"].items():
            self.storage[k][:len(v)].copy_(v)
        # On restart each simulator begins a fresh episode. Never span the restart.
        self.streak = [0] * self.tasks
