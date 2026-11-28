"""Local, synchronous multi-task TD-MPC2. All experience comes from live simulators."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import copy
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from common.bisk_myohand import PRETRAIN_TASKS_64
from common.newt_multi_env import ConcurrentMultiEnv
from common.parser import parse_cfg
from common.seed import set_seed
from envs import make_env
from envs.wrappers.padded_target import PaddedTargetWrapper
from online_replay import OnlineReplay
from parallel_policy import ParallelPolicy
from tdmpc2 import TDMPC2


def append_row(path, fields):
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        if new:
            writer.writeheader()
        writer.writerow(fields)


def save_atomic(obj, path):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def signature(cfg):
    return {k: getattr(cfg, k) for k in (
        "tasks", "seed", "model_size", "obs_shapes", "action_dims", "episode_lengths",
        "horizon", "episodic", "replay_per_task", "batch_size", "updates_per_round",
        "random_rounds", "mpc", "iterations", "num_samples", "num_elites", "num_pi_trajs",
    )}


def evaluate(cfg, agent, path, step):
    # Construct one evaluation environment at a time to keep host RAM bounded.
    policy = ParallelPolicy(agent, len(cfg.tasks), 1)
    for i, name in enumerate(cfg.tasks):
        local = copy.deepcopy(cfg)
        local.task, local.multitask, local.seed = name, False, (cfg.seed + 1000003 + i) % (2**32)
        raw = make_env(local)
        env = PaddedTargetWrapper(raw, padded_obs_dim=cfg.obs_shape["state"][0], padded_action_dim=cfg.action_dim)
        for episode in range(cfg.eval_episodes):
            obs, done, length, total = env.reset(), False, 0, 0.
            while not done:
                action = policy.actions(obs[None], [i], [length == 0], evaluation=True)[0]
                obs, r, done, info = env.step(action)
                length += 1
                total += float(r)
            append_row(path, dict(round=step, task=name, episode=episode, episode_return=total,
                                  length=length, success=float(info["success"])))
        env.close()


def run(cfg):
    if list(cfg.tasks) != PRETRAIN_TASKS_64 or len(cfg.tasks) != 64:
        raise ValueError("Expected the ordered 64-task pretraining split.")
    if cfg.device not in ("cpu", "cuda") or (cfg.device == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and the installed CUDA PyTorch wheel.")
    if cfg.batch_size <= 0 or cfg.batch_size % 64 or not 0 < cfg.horizon <= cfg.replay_per_task:
        raise ValueError("Use a positive multiple of 64 for batch_size and replay_per_task >= horizon.")
    if min(cfg.workers, cfg.steps, cfg.planner_tasks_per_batch, cfg.updates_per_round, cfg.log_freq) < 1:
        raise ValueError("Worker count, steps, planner group size, log frequency and updates must be positive.")
    if not 0 < cfg.num_elites <= cfg.num_samples or not 0 <= cfg.num_pi_trajs <= cfg.num_samples:
        raise ValueError("Invalid planner sample/elite counts.")
    root = Path(cfg.work_dir)
    root.mkdir(exist_ok=True, parents=True)
    state_path = root / "training_state.pt"
    if not cfg.smoke and not cfg.resume and (state_path.exists() or (root / "config.json").exists()):
        raise FileExistsError(f"Run exists at {root}. Choose exp_name or set resume=true.")
    state = torch.load(state_path, map_location="cpu", weights_only=False) if cfg.resume else None
    step = int(state["round"]) if state else 0
    updates = int(state["updates"]) if state else 0
    metrics_dir = root
    if cfg.resume or cfg.smoke:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        metrics_dir = root / f"session_from_{step}_{stamp}"
        metrics_dir.mkdir()
    set_seed(cfg.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    seed = cfg.seed
    cfg.seed = (seed + step * 64) % (2**32)
    combined = make_env(cfg)
    cfg.seed = seed
    dims = cfg.action_dims
    envs = [PaddedTargetWrapper(raw, padded_obs_dim=cfg.obs_shape["state"][0],
                                padded_action_dim=cfg.action_dim) for raw in combined.envs]
    vector = ConcurrentMultiEnv(envs, num_workers=cfg.workers)
    try:
        agent = TDMPC2(cfg)
        policy = ParallelPolicy(agent, 64, cfg.planner_tasks_per_batch)
        replay = OnlineReplay(cfg)
        if state is not None:
            if signature(cfg) != state["signature"]:
                raise ValueError("Checkpoint task order, architecture or replay settings differ.")
            agent.model.load_state_dict(state["model"])
            agent.optim.load_state_dict(state["optim"])
            agent.pi_optim.load_state_dict(state["pi_optim"])
            agent.scale.load_state_dict(state["scale"])
            replay.restore(state["replay"])
            torch.set_rng_state(state["torch_rng"])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            if cfg.device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"])
            del state
        if not cfg.resume:
            (root / "config.json").write_text(json.dumps(vars(cfg), default=str, indent=2))
        ids = list(range(64))
        action_mask = torch.arange(cfg.action_dim)[None] < torch.tensor(dims)[:, None]
        obs = torch.stack(vector.reset())
        first = [True] * 64
        returns = np.zeros(64)
        lengths = np.zeros(64, dtype=int)
        print(f"64 environments, {min(cfg.workers,64)} worker threads, {cfg.device}, "
              f"{cfg.steps} rounds, {64*cfg.steps:,} interactions, output {root}", flush=True)
        loss = None
        while step < cfg.steps:
            if step < cfg.random_rounds or not replay.ready():
                actions = (torch.rand(64, cfg.action_dim) * 2 - 1) * action_mask
                planned = False
            else:
                actions = policy.actions(obs, ids, first)
                planned = cfg.mpc
            if not torch.isfinite(actions).all() or actions[~action_mask].any():
                raise FloatingPointError("Invalid or unmasked policy action.")
            results = vector.step(actions)
            following = torch.stack([r[0] for r in results])
            rewards = torch.stack([r[1] for r in results]).reshape(64, 1)
            done = [bool(r[2]) for r in results]
            terminated = torch.tensor([float(r[3]["terminated"]) for r in results]).reshape(64, 1)
            if not torch.isfinite(following).all() or not torch.isfinite(rewards).all():
                raise FloatingPointError("Nonfinite simulator state or reward.")
            replay.add(obs, actions, rewards, terminated, following, done)
            lengths += 1
            returns += rewards[:, 0].numpy()
            # Save the real last state to replay before resetting finished slots.
            obs = following.clone()
            for i, initial in vector.reset_done(done).items():
                append_row(metrics_dir / "episodes.csv", dict(round=step + 1, task=cfg.tasks[i], length=lengths[i],
                           episode_return=returns[i], success=float(results[i][3]["success"])))
                obs[i] = initial
                lengths[i], returns[i] = 0, 0.
            first = done
            step += 1
            if step >= cfg.random_rounds and replay.ready():
                for _ in range(cfg.updates_per_round):
                    metrics = agent.update(replay)
                    if not all(torch.isfinite(v).all() for v in metrics.values()):
                        raise FloatingPointError(f"Nonfinite learner metric at round {step}: {metrics}")
                    loss = float(metrics["total_loss"])
                    updates += 1
            if step % cfg.log_freq == 0 or step == cfg.steps:
                row = dict(round=step, interactions=64*step, updates=updates, total_loss=loss)
                append_row(metrics_dir / "train.csv", row)
                print(row, flush=True)
            if cfg.smoke and planned and updates:
                moments = agent.optim.state[agent.model._task_emb.weight]["exp_avg"]
                assert torch.all(moments.abs().sum(1) > 0), "Missing embedding gradient"
                print("PASS: 64 parallel environments, MPC, balanced replay and finite TD-MPC2 updates.")
                return
            if not cfg.smoke and (step == cfg.steps or (cfg.checkpoint_freq and step % cfg.checkpoint_freq == 0)):
                save_atomic(dict(model=agent.model.state_dict(), tasks=cfg.tasks), root / "model.pt")
                save_atomic(dict(round=step, updates=updates, signature=signature(cfg), model=agent.model.state_dict(),
                            optim=agent.optim.state_dict(), pi_optim=agent.pi_optim.state_dict(),
                            scale=agent.scale.state_dict(), replay=replay.state(), python_rng=random.getstate(),
                            numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if cfg.device == "cuda" else None), state_path)
            if cfg.eval_freq and step % cfg.eval_freq == 0:
                evaluate(cfg, agent, metrics_dir / "eval.csv", step)
        if cfg.smoke:
            raise RuntimeError("Smoke did not exercise both planning and a learner update.")
    finally:
        vector.close()


@hydra.main(version_base=None, config_path=str(Path(__file__).resolve().parent), config_name="online")
def main(raw_cfg):
    run(parse_cfg(raw_cfg))


if __name__ == "__main__":
    main()
