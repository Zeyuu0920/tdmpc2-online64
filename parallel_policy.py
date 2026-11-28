"""Single-device MPPI. Each environment has its own elites and warm start."""
import torch
from common import math


class ParallelPolicy:
    def __init__(self, agent, num_tasks, group_size):
        self.agent = agent
        self.cfg = cfg = agent.cfg
        self.group_size = group_size
        self.previous = torch.zeros(num_tasks, cfg.horizon, cfg.action_dim, device=agent.device)

    @torch.no_grad()
    def actions(self, obs, ids, reset, evaluation=False):
        obs = obs.to(self.agent.device)
        ids = torch.as_tensor(ids, device=obs.device)
        reset = torch.as_tensor(reset, dtype=torch.bool, device=obs.device)
        z = self.agent.model.encode(obs, ids)
        if not self.cfg.mpc:
            action, info = self.agent.model.pi(z, ids)
            return (info["mean"] if evaluation else action).cpu()
        result = []
        for latent, tasks, first in zip(z.split(self.group_size), ids.split(self.group_size), reset.split(self.group_size)):
            result.append(self.plan_group(latent, tasks, first, evaluation))
        return torch.cat(result).cpu()

    def plan_group(self, z, tasks, first, evaluation):
        cfg, model = self.cfg, self.agent.model
        groups, horizon, samples = len(tasks), cfg.horizon, cfg.num_samples
        action_dim, priors = cfg.action_dim, cfg.num_pi_trajs
        mask = model._action_masks[tasks]
        mean = z.new_zeros(groups, horizon, action_dim)
        mean[:, :-1] = self.previous[tasks, 1:] * (~first)[:, None, None]
        std = torch.full_like(mean, cfg.max_std)
        # [horizon, tasks, candidates, action]. Each candidate is evaluated in its own task.
        proposals = z.new_empty(horizon, groups, samples, action_dim)
        if priors:
            zp = z.repeat_interleave(priors, 0)
            pt = tasks.repeat_interleave(priors)
            for t in range(horizon):
                ap, _ = model.pi(zp, pt)
                proposals[t, :, :priors] = ap.reshape(groups, priors, action_dim)
                if t + 1 < horizon:
                    zp = model.next(zp, ap, pt)
        starts = z.repeat_interleave(samples, 0)
        task_ids = tasks.repeat_interleave(samples)
        for _ in range(cfg.iterations):
            noise = torch.randn(horizon, groups, samples - priors, action_dim, device=z.device)
            actions = mean.transpose(0, 1)[:, :, None] + std.transpose(0, 1)[:, :, None] * noise
            proposals[:, :, priors:] = actions.clamp(-1, 1) * mask[:, None, :]
            value = self.agent._estimate_value(starts, proposals.flatten(1, 2), task_ids).reshape(groups, samples)
            values, indices = value.nan_to_num(0).topk(cfg.num_elites, dim=1)
            elite = proposals.gather(2, indices[None, :, :, None].expand(horizon, -1, -1, action_dim))
            weights = ((values - values.max(1, keepdim=True).values) * cfg.temperature).softmax(dim=1)
            center = (elite * weights[None, :, :, None]).sum(2)
            variance = ((elite - center[:, :, None]).square() * weights[None, :, :, None]).sum(2)
            mean = center.transpose(0, 1)
            std = variance.sqrt().transpose(0, 1).clamp(cfg.min_std, cfg.max_std) * mask[:, None, :]
        self.previous[tasks] = mean
        choice = math.gumbel_softmax_sample(weights, dim=1)
        action = elite[0, torch.arange(groups, device=z.device), choice]
        if not evaluation:
            action = action + std[:, 0] * torch.randn_like(action)
        return action.clamp(-1, 1)
