"""The learning part: neural nets and the PPO update."""

import numpy as np
import torch
from torch import nn

from rl.obs import OBS_SIZE, make_action_table

POLICY_LAYERS = (1024, 1024, 512, 512)
CRITIC_LAYERS = (1024, 1024, 1024, 512)
GAMMA = 0.993  # how far ahead it plans: rewards ~10 seconds away still matter
LAMBDA = 0.95
CLIP = 0.2
# How much it's encouraged to keep trying new things, and how big its learning steps are. With 0.01 and
# 3e-4 the bot forgot what it had learned from the coach within minutes of the coaching getting weaker.
ENTROPY_COEF = 0.001
LEARNING_RATE = 1e-4
EPOCHS = 2
# The bot that plays for real is a running average over about the last 50 updates (7M steps). Single
# versions wobble: they scored anywhere from 40% to 55% against the same opponent.
AVERAGE_OVER = 50
MINIBATCH = 50_000
COPY_MINIBATCH = 12_500  # smaller while purely copying the coach, which can take bigger steps safely


def make_net(layers: tuple, n_out: int) -> nn.Sequential:
    parts, n_in = [], OBS_SIZE
    for size in layers:
        parts += [nn.Linear(n_in, size), nn.LayerNorm(size), nn.ReLU()]
        n_in = size
    return nn.Sequential(*parts, nn.Linear(n_in, n_out))


def make_policy() -> nn.Sequential:
    net = make_net(POLICY_LAYERS, len(make_action_table()))
    with torch.no_grad():
        net[-1].weight.mul_(0.01)  # start out choosing every action about equally
    return net


def sample(logits: torch.Tensor):
    """Picks random actions according to the policy. Returns the actions and their log-probabilities."""
    logp = torch.log_softmax(logits, -1)
    gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_(1e-9, 1 - 1e-7)))
    actions = (logits + gumbel).argmax(-1)
    return actions, logp.gather(-1, actions[:, None]).squeeze(-1)


class Learner:
    def __init__(self, device="cuda", lr=LEARNING_RATE):
        torch.set_float32_matmul_precision("high")
        self.device, self.lr = device, lr
        self.policy = make_policy().to(device)
        self.critic = make_net(CRITIC_LAYERS, 1).to(device)
        self.average = {k: v.clone() for k, v in self.policy.state_dict().items()}
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.critic.parameters()), lr=lr, fused=True)
        self.steps = 0
        self.return_std = 1.0
        self.coached = False

    @torch.no_grad()
    def advantages(self, rewards, values, next_values, cut):
        """
        Generalised advantage estimation over (time, agent) arrays.
        cut: the recording stops here for that agent (goal, timeout or end of the batch).
        """
        scale = 1 / max(self.return_std, 0.1)
        adv = torch.zeros_like(values)
        running = torch.zeros_like(values[0])
        for t in reversed(range(len(rewards))):
            delta = rewards[t] * scale + GAMMA * next_values[t] - values[t]
            running = delta + GAMMA * LAMBDA * (1 - cut[t]) * running
            adv[t] = running
        returns = adv + values
        # Slowly track how big returns are, so the critic always works with numbers around 1
        self.return_std += 0.02 * (float(returns.std()) / scale - self.return_std)
        return adv, returns

    def update(self, obs, actions, old_logp, adv, returns, mine, coach_logp=None, coach_weight=0.0,
               coached=None, critic_only=False) -> dict:
        """
        mine: which moments our own policy was driving. The others (played by the coach or an older
              version) are only used for copying the coach.
        coach_logp: log-probabilities the coach gives to every action, or None without a coach.
        coach_weight: 1 = only copy the coach, 0 = only learn from rewards.
        coached: which moments to copy the coach in (None = all of them)
        critic_only: leave the way it plays alone and only learn how good each moment is.
        """
        adv = (adv - adv[mine].mean()) / (adv[mine].std() + 1e-8)
        if coach_logp is None:
            coach_weight, use = 0.0, mine.nonzero().squeeze(-1)
        else:
            use = torch.arange(len(obs), device=self.device)
        size = COPY_MINIBATCH if coach_weight == 1 else MINIBATCH
        stats = []
        for _ in range(EPOCHS):
            order = use[torch.randperm(len(use), device=self.device)]
            for idx in order.chunk(max(1, round(len(use) / size))):
                own = mine[idx]
                logp_all = torch.log_softmax(self.policy(obs[idx]), -1)
                logp = logp_all.gather(-1, actions[idx, None]).squeeze(-1)[own]
                entropy = -(logp_all.exp() * logp_all).sum(-1)[own].mean()
                ratio = (logp - old_logp[idx][own]).exp()
                a = adv[idx][own]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                critic_loss = nn.functional.mse_loss(self.critic(obs[idx][own]).squeeze(-1), returns[idx][own])
                loss = (1 - coach_weight) * (policy_loss - ENTROPY_COEF * entropy) + critic_loss
                copy_loss = match = torch.zeros((), device=self.device)
                if coach_logp is not None:
                    target = coach_logp[idx]
                    copy_loss = (target.exp() * (target - logp_all)).sum(-1)
                    copy_loss = (copy_loss if coached is None else copy_loss * coached[idx]).mean()
                    match = (target.argmax(-1) == logp_all.argmax(-1)).float().mean()
                    loss = loss + coach_weight * copy_loss
                if critic_only:
                    loss = critic_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (ratio - 1 - ratio.log()).mean()
                    clipped = ((ratio - 1).abs() > CLIP).float().mean()
                stats.append(torch.stack([x.detach() for x in (entropy, critic_loss, kl, clipped, copy_loss, match)]))
        with torch.no_grad():
            for k, v in self.policy.state_dict().items():
                self.average[k].lerp_(v, 1 / AVERAGE_OVER)
        names = ("entropy", "critic_loss", "kl", "clip", "copy_loss", "coach_match")
        return dict(zip(names, torch.stack(stats).mean(0).tolist()))

    def set_lr(self, lr: float):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def state(self) -> dict:
        return dict(policy=self.policy.state_dict(), average=self.average, critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), steps=self.steps, return_std=self.return_std,
                    coached=self.coached)

    def load(self, state: dict):
        self.policy.load_state_dict(state["policy"])
        self.critic.load_state_dict(state["critic"])
        self.average = {k: v.clone() for k, v in state.get("average", state["policy"]).items()}
        self.optimizer.load_state_dict(state["optimizer"])
        self.set_lr(self.lr)  # the current setting, not the saved one
        self.steps, self.return_std = state["steps"], state["return_std"]
        self.coached = state.get("coached", False)


def playing_policy(state: dict) -> dict:
    """The version of a save that should play. (Older saves don't have an average.)"""
    return state.get("average", state["policy"])


def to_numpy_policy(policy_state: dict, steps: int) -> dict:
    """The same policy as plain arrays, in the format rl/policy.py reads."""
    get = lambda key: policy_state[key].float().cpu().numpy()
    data = {"n_hidden": len(POLICY_LAYERS), "timesteps": steps}
    for i in range(len(POLICY_LAYERS)):
        data[f"w{i}"], data[f"b{i}"] = get(f"{3 * i}.weight"), get(f"{3 * i}.bias")
        data[f"g{i}"], data[f"o{i}"] = get(f"{3 * i + 1}.weight"), get(f"{3 * i + 1}.bias")
    last = 3 * len(POLICY_LAYERS)
    data["w_out"], data["b_out"] = get(f"{last}.weight"), get(f"{last}.bias")
    return data
