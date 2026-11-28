import gymnasium as gym
import numpy as np

from common.bisk_myohand import BISK_HOLDOUTS, BISK_VARIANTS


class BiskWrapper(gym.Env):
    """Expose Bisk's state, native episode boundaries and task score to TD-MPC2."""

    def __init__(self, env, seed):
        self.env = env
        self._reset_seed = seed
        self.max_episode_steps = env.spec.max_episode_steps
        action = env.action_space
        self.action_space = gym.spaces.Box(action.low, action.high, dtype=np.float32)
        self.action_space.seed(seed)
        space = env.observation_space
        self.keys = ()
        if hasattr(space, "spaces"):
            # Keep the body's state first across tasks. RunDir already returns a vector.
            self.keys = ("observation", *sorted(set(space.spaces) - {"observation"}))
            size = sum(np.prod(space[key].shape) for key in self.keys)
        else:
            size = np.prod(space.shape)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (int(size),), np.float32)

    def _state(self, obs):
        if self.keys:
            obs = np.concatenate([np.ravel(obs[key]) for key in self.keys])
        return np.asarray(obs, dtype=np.float32)

    def _observation(self, obs):
        state = self._state(obs)
        if np.isfinite(state).all():
            return state
        task = self.env.unwrapped
        physics = task.p
        if not np.isfinite(physics.data.cfrc_ext).all():
            # Bisk reads external wrenches after dm_control's split step. Solve
            # contacts at the current state without advancing simulation time.
            import mujoco
            physics.forward()
            mujoco.mj_rnePostConstraint(physics.model.ptr, physics.data.ptr)
            mujoco.mj_subtreeVel(physics.model.ptr, physics.data.ptr)
            state = self._state(task.get_observation())
        if not np.isfinite(state).all():
            raise FloatingPointError(f"Non-finite state in {self.env.spec.id}")
        return state

    def reset(self):
        obs, _ = self.env.reset(seed=self._reset_seed)
        self._reset_seed = None
        return self._observation(obs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["terminated"] = terminated
        info["truncated"] = truncated
        # Bisk publishes a per-step score on most tasks, not a binary episode success.
        info["success"] = np.nan
        return self._observation(obs), reward, terminated or truncated, info

    def close(self):
        self.env.close()


def make_env(cfg):
    _, body, skill = cfg.task.split("-", 2)
    if body not in BISK_HOLDOUTS or skill not in BISK_VARIANTS:
        raise ValueError(f"Unknown Bisk environment: {cfg.task}")
    if cfg.obs != "state":
        raise ValueError("Bisk tasks require state observations")
    import bisk  # Register the environments in legacy Gym.
    import gym as legacy_gym

    env_id = f"Bisk{BISK_VARIANTS[skill]}{body.title()}-v1"
    return BiskWrapper(legacy_gym.make(env_id), cfg.seed)
