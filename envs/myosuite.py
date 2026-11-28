import numpy as np
import gymnasium as gym
from common.bisk_myohand import ADDITIONAL_MYOHAND_ENVS, LIMB_ENVS
from envs.wrappers.timeout import Timeout


MYOSUITE_TASKS = {
	'myo-reach': 'myoHandReachFixed-v0',
	'myo-reach-hard': 'myoHandReachRandom-v0',
	'myo-pose': 'myoHandPoseFixed-v0',
	'myo-pose-hard': 'myoHandPoseRandom-v0',
	'myo-obj-hold': 'myoHandObjHoldFixed-v0',
	'myo-obj-hold-hard': 'myoHandObjHoldRandom-v0',
	'myo-key-turn': 'myoHandKeyTurnFixed-v0',
	'myo-key-turn-hard': 'myoHandKeyTurnRandom-v0',
	'myo-pen-twirl': 'myoHandPenTwirlFixed-v0',
	'myo-pen-twirl-hard': 'myoHandPenTwirlRandom-v0',
	'myo-reorient-8': 'myoHandReorient8-v0',
	'myo-reorient-100': 'myoHandReorient100-v0',
	'myo-reorient-ood': 'myoHandReorientOOD-v0',
	'myo-die-reorient-p1': 'myoChallengeDieReorientP1-v0',
	'myo-die-reorient-p2': 'myoChallengeDieReorientP2-v0',
	'myo-baoding-p1': 'myoChallengeBaodingP1-v1',
	'myo-baoding-p2': 'myoChallengeBaodingP2-v1',
	**ADDITIONAL_MYOHAND_ENVS,
	**LIMB_ENVS,
}


class MyoSuiteWrapper(gym.Wrapper):
	def __init__(self, env, cfg):
		super().__init__(env)
		self.env = env
		self.cfg = cfg
		self.camera_id = -1 if cfg.task in LIMB_ENVS else 'hand_side_inter'

	def reset(self):
		return self.env.reset()[0]

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action.copy())
		info['success'] = info['solved']
		if self.cfg.get('myosuite_native_episodes', False):
			info['terminated'] = terminated
			info['truncated'] = truncated
			return obs, reward, terminated or truncated, info
		return obs, reward, False, info

	@property
	def unwrapped(self):
		return self.env.unwrapped

	def render(self, *args, **kwargs):
		return self.env.sim.renderer.render_offscreen(
			width=384, height=384, camera_id=self.camera_id
		).copy()


def make_env(cfg):
	"""
	Make Myosuite environment.
	"""
	if not cfg.task in MYOSUITE_TASKS:
		raise ValueError('Unknown task:', cfg.task)
	assert cfg.obs == 'state', 'This task only supports state observations.'
	import myosuite
	from myosuite.utils import gym as gym_utils
	env = gym_utils.make(MYOSUITE_TASKS[cfg.task], seed=cfg.seed)
	env.action_space.seed(cfg.seed)
	horizon = env.spec.max_episode_steps if cfg.get('myosuite_native_episodes', False) else 100
	env = MyoSuiteWrapper(env, cfg)
	return Timeout(env, max_episode_steps=horizon)
