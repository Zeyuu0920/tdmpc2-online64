from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

try:
    import gym as legacy_gym
except ImportError:  # pragma: no cover - optional compatibility import
    legacy_gym = None


def _is_box_space(space) -> bool:
    box_types = [gym.spaces.Box]
    if legacy_gym is not None:
        box_types.append(legacy_gym.spaces.Box)
    return isinstance(space, tuple(box_types))


def _is_dict_space(space) -> bool:
    dict_types = [gym.spaces.Dict]
    if legacy_gym is not None:
        dict_types.append(legacy_gym.spaces.Dict)
    return isinstance(space, tuple(dict_types))


class PaddedTargetWrapper(gym.Wrapper):
    """
    Wrap one real target environment so that its observations and actions use
    the same padded representation as the pretrained multitask TD-MPC2 model.

    The wrapped environment itself remains a single real task, e.g. walker-run.
    """

    def __init__(
        self,
        env,
        *,
        padded_obs_dim: int,
        padded_action_dim: int,
    ):
        super().__init__(env)

        obs_space = env.observation_space
        self._obs_key = None

        if _is_dict_space(obs_space):
            if "state" not in obs_space.spaces:
                raise TypeError(
                    "PaddedTargetWrapper dict observations must contain "
                    "a 'state' field."
                )
            obs_space = obs_space.spaces["state"]
            self._obs_key = "state"

        if not _is_box_space(obs_space):
            raise TypeError(
                "PaddedTargetWrapper supports Box observations, or Dict "
                "observations with a Box 'state' field."
            )

        if not _is_box_space(env.action_space):
            raise TypeError(
                "PaddedTargetWrapper currently supports Box actions only."
            )

        if len(obs_space.shape) != 1:
            raise ValueError(
                "Expected one-dimensional state observations, got "
                f"{obs_space.shape}."
            )

        if len(env.action_space.shape) != 1:
            raise ValueError(
                "Expected one-dimensional actions, got "
                f"{env.action_space.shape}."
            )

        self._raw_obs_dim = int(obs_space.shape[0])
        self._raw_action_dim = int(env.action_space.shape[0])

        self._padded_obs_dim = int(padded_obs_dim)
        self._padded_action_dim = int(padded_action_dim)

        if self._raw_obs_dim > self._padded_obs_dim:
            raise ValueError(
                "Target observation is larger than multitask padded size: "
                f"raw={self._raw_obs_dim}, "
                f"padded={self._padded_obs_dim}."
            )

        if self._raw_action_dim > self._padded_action_dim:
            raise ValueError(
                "Target action is larger than multitask padded size: "
                f"raw={self._raw_action_dim}, "
                f"padded={self._padded_action_dim}."
            )

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._padded_obs_dim,),
            dtype=np.float32,
        )

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._padded_action_dim,),
            dtype=np.float32,
        )

    def _state_obs(self, obs):
        if self._obs_key is not None:
            if self._obs_key not in obs:
                raise KeyError(
                    f"Expected observation to contain {self._obs_key!r}."
                )
            obs = obs[self._obs_key]
        return obs

    def _pad_obs(self, obs) -> torch.Tensor:
        obs = self._state_obs(obs)

        if not torch.is_tensor(obs):
            obs = torch.as_tensor(
                np.asarray(obs, dtype=np.float32),
                dtype=torch.float32,
            )

        if obs.ndim != 1:
            raise ValueError(
                "Expected one-dimensional observation, got "
                f"{tuple(obs.shape)}."
            )

        if obs.shape[0] != self._raw_obs_dim:
            raise ValueError(
                "Unexpected raw observation dimension: "
                f"expected {self._raw_obs_dim}, got {obs.shape[0]}."
            )

        padded_obs = torch.zeros(
            self._padded_obs_dim,
            dtype=obs.dtype,
            device=obs.device,
        )
        padded_obs[:self._raw_obs_dim] = obs

        return padded_obs

    def rand_act(self) -> torch.Tensor:
        raw_action = self.env.rand_act()

        if not torch.is_tensor(raw_action):
            raise TypeError(
                f"Expected tensor random action, got {type(raw_action)}."
            )

        padded_action = torch.zeros(
            self._padded_action_dim,
            dtype=raw_action.dtype,
            device=raw_action.device,
        )
        padded_action[:self._raw_action_dim] = raw_action

        return padded_action

    def reset(self):
        obs = self.env.reset()
        return self._pad_obs(obs)

    def step(self, action: torch.Tensor):
        if not torch.is_tensor(action):
            raise TypeError(
                f"Expected tensor action, got {type(action)}."
            )

        if action.ndim != 1:
            raise ValueError(
                "Expected one-dimensional padded action, got "
                f"{tuple(action.shape)}."
            )

        if action.shape[0] != self._padded_action_dim:
            raise ValueError(
                "Unexpected padded action dimension: "
                f"expected {self._padded_action_dim}, "
                f"got {action.shape[0]}."
            )

        raw_action = action[:self._raw_action_dim].detach().cpu().contiguous()

        obs, reward, done, info = self.env.step(raw_action)

        return self._pad_obs(obs), reward, done, info
