"""Check the task split, state/action padding and episode boundaries on CPU.

From the shared workspace root, with the local Bisk 2.0 and MyoSuite 2.5 runtimes:
    PYTHONPATH=tdmpc2/.runtime/bisk:tdmpc2/.runtime/myohand25 MUJOCO_GL=egl \
        newt/.conda/envs/newt/bin/python tdmpc2/tdmpc2/verify_bisk_myohand34.py

Pass --config-name=config_bisk_myo_dog64 for the 64-task split. Its two reserved
evaluation slots are exercised with every candidate until selections are made.
"""

import copy
from collections import Counter

import hydra
import torch

from common.bisk_myohand import (
    ADAPTATION_SOURCES_50, ADAPTATION_SOURCES_64, BISK_HOLDOUTS, BISK_VARIANTS,
    ELBOW_ENVS, EXO_ELBOW_ENVS, EXPANDED_HELD_OUT_TASKS, FINGER_ENVS, HELD_OUT_TASKS,
    MOTOR_FINGER_ENVS, PRETRAIN_TASKS, RESERVED_ADAPTATION_SLOTS_64,
)
from common.parser import parse_cfg
from common.world_model import WorldModel
from envs import make_env
from envs.myosuite import MYOSUITE_TASKS
from envs.wrappers.padded_target import PaddedTargetWrapper


def check_split(tasks, holdouts, num_train, num_holdout):
    train = set(tasks)
    held_out = set(holdouts)
    assert len(tasks) == len(train) == num_train
    assert len(held_out) == len(holdouts) == num_holdout
    assert train.isdisjoint(held_out)
    assert list(tasks[:34]) == PRETRAIN_TASKS
    for body in BISK_HOLDOUTS:
        expected = {f"bisk-{body}-{skill}" for skill in BISK_VARIANTS}
        assert len(expected & train) == 10 and len(expected & held_out) == 2
    assert set(BISK_HOLDOUTS["walker"]) & set(BISK_HOLDOUTS["humanoid"]) == {"gaps"}
    if num_train in (50, 64):
        adaptation_sources = ADAPTATION_SOURCES_50 if num_train == 50 else ADAPTATION_SOURCES_64
        for sources in adaptation_sources.values():
            assert sources and train.issuperset(sources)
        assert {t for t in train if t.startswith("dog-")} == {"dog-stand", "dog-walk", "dog-fetch", "dog-run"}
        assert {t for t in held_out if t.startswith("dog-")} == {"dog-trot"}
        assert sum(t.startswith("myo-") for t in held_out) == (4 if num_train == 50 else 8)
    elif num_train == 54:
        assert {t for t in train if t.startswith("dog-")} == {"dog-stand", "dog-walk", "dog-trot", "dog-run"}
        assert {t for t in held_out if t.startswith("dog-")} == {"dog-fetch"}
        assert {t for t in held_out if t.startswith("myo-")} == {"myo-key-turn", "myo-pen-twirl", "myo-reorient-ood"}
    if num_train == 64:
        for group, holdout, count in ((FINGER_ENVS, "myo-finger-reach-random", 11),
                                      (ELBOW_ENVS, "myo-elbow-pose-random", 5)):
            assert (group.keys() & held_out) == {holdout}
            assert (group.keys() & train) == group.keys() - {holdout}
            assert len(group.keys() & train) == count
        assert len(RESERVED_ADAPTATION_SLOTS_64) + num_holdout == 16
        assert [len(group) for group in RESERVED_ADAPTATION_SLOTS_64.values()] == [4, 6]
        candidates = [task for group in RESERVED_ADAPTATION_SLOTS_64.values() for task in group]
        all_tasks = [*tasks, *holdouts, *candidates]
        ids = [MYOSUITE_TASKS.get(task, task) for task in all_tasks]
        assert len(set(ids)) == len(all_tasks)


def myo_action_dim(task):
    if task in FINGER_ENVS or task in MOTOR_FINGER_ENVS:
        return 5
    if task in ELBOW_ENVS:
        return 6
    if task in EXO_ELBOW_ENVS:
        return 7
    return 39


def rollout(task, env, obs, raw_obs_dim, raw_action_dim, horizon, padded_shape):
    for step in range(1, horizon + 1):
        assert obs.dtype == torch.float32 and obs.shape == padded_shape
        assert torch.isfinite(obs).all() and not obs[raw_obs_dim:].any()
        action = torch.rand(env.action_space.shape) * 2 - 1
        action[raw_action_dim:] = 0
        obs, reward, done, info = env.step(action)
        assert torch.isfinite(reward) and torch.isfinite(obs).all(), (
            task, step, reward, torch.where(~torch.isfinite(obs))[0].tolist()
        )
        if task.startswith(("bisk-", "myo-")):
            assert done == bool(info["terminated"] or info["truncated"])
        if done:
            print(f"{task}: obs={raw_obs_dim} act={raw_action_dim} episode={step}/{horizon}", flush=True)
            return
    raise AssertionError(f"{task} exceeded its episode limit of {horizon}")


@hydra.main(version_base=None, config_name="config_bisk_myohand34", config_path=".")
def verify(raw_cfg):
    cfg = parse_cfg(raw_cfg)
    num_train, num_holdout, holdouts, expected_actions = {
        "bisk_myohand34": (34, 7, HELD_OUT_TASKS, {21: 12, 6: 10, 39: 12}),
        "bisk_myo_dog": (54, 9, EXPANDED_HELD_OUT_TASKS, {21: 12, 6: 10, 39: 28, 38: 4}),
        "bisk_myo_dog50": (50, 10, tuple(ADAPTATION_SOURCES_50), {21: 12, 6: 10, 39: 24, 38: 4}),
        "bisk_myo_dog64": (64, 14, tuple(ADAPTATION_SOURCES_64), {21: 12, 6: 15, 39: 22, 38: 4, 5: 11}),
    }[cfg.task]
    check_split(cfg.tasks, holdouts, num_train, num_holdout)
    torch.manual_seed(cfg.seed)
    env = make_env(cfg)
    shape = env.observation_space.shape
    model = WorldModel(cfg)
    assert cfg.episode_length == max(cfg.episode_lengths)
    assert Counter(cfg.action_dims) == expected_actions
    assert cfg.action_dim == 39
    assert model._task_emb.num_embeddings == len(cfg.tasks)
    for i, task in enumerate(cfg.tasks):
        obs = env.reset(i)
        assert env.task == task and env.task_idx == i
        if task.startswith("myo-"):
            assert cfg.action_dims[i] == myo_action_dim(task)
        if task.startswith("dog-"):
            assert cfg.action_dims[i] == 38 and cfg.obs_shapes[i] == (232 if task == "dog-fetch" else 223)
        mask = model._action_masks[i]
        assert torch.equal(mask.bool(), torch.arange(cfg.action_dim) < cfg.action_dims[i])
        with torch.no_grad():
            action, _ = model.pi(model.encode(obs.unsqueeze(0), i), i)
        assert torch.isfinite(action).all() and not action[:, cfg.action_dims[i]:].any()
        rollout(task, env, obs, cfg.obs_shapes[i], cfg.action_dims[i], cfg.episode_lengths[i], shape)

    candidates = []
    if cfg.task == "bisk_myo_dog64":
        candidates = [task for group in RESERVED_ADAPTATION_SLOTS_64.values() for task in group]
    for task in [*holdouts, *candidates]:
        target = copy.deepcopy(cfg)
        target.task, target.multitask = task, False
        raw = make_env(target)
        assert raw.action_space.shape[0] <= 39
        if task.startswith("myo-"):
            assert raw.action_space.shape == (myo_action_dim(task),)
        if task.startswith("dog-"):
            assert raw.action_space.shape == (38,)
            assert raw.observation_space.shape == ((232,) if task == "dog-fetch" else (223,))
        padded = PaddedTargetWrapper(raw, padded_obs_dim=shape[0], padded_action_dim=cfg.action_dim)
        rollout(task, padded, padded.reset(), raw.observation_space.shape[0],
                raw.action_space.shape[0], raw.max_episode_steps, shape)
    print(f"Verified {len(cfg.tasks)} pretraining tasks and {len(holdouts)} held-out tasks; padded shape {shape[0]}/{cfg.action_dim}.")
    if candidates:
        print(f"Checked {len(candidates)} candidates for the 2 reserved adaptation slots.")


if __name__ == "__main__":
    verify()
