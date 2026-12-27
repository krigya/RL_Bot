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
ENTROPY_COEF = 0.01  # how much it's encouraged to keep trying new things
LEARNING_RATE = 3e-4
EPOCHS = 2
MINIBATCH = 50_000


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
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.critic.parameters()), lr=lr, fused=True)
        self.steps = 0
        self.return_std = 1.0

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

    def update(self, obs, actions, old_logp, adv, returns) -> dict:
        n = len(obs)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = []
        for _ in range(EPOCHS):
            order = torch.randperm(n, device=self.device)
            for idx in order.chunk(max(1, round(n / MINIBATCH))):
                logp_all = torch.log_softmax(self.policy(obs[idx]), -1)
                logp = logp_all.gather(-1, actions[idx, None]).squeeze(-1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                ratio = (logp - old_logp[idx]).exp()
                a = adv[idx]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                critic_loss = nn.functional.mse_loss(self.critic(obs[idx]).squeeze(-1), returns[idx])
                loss = policy_loss - ENTROPY_COEF * entropy + critic_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (ratio - 1 - ratio.log()).mean()
                    clipped = ((ratio - 1).abs() > CLIP).float().mean()
                stats.append(torch.stack([entropy.detach(), critic_loss.detach(), kl, clipped]))
        entropy, critic_loss, kl, clipped = torch.stack(stats).mean(0).tolist()
        return dict(entropy=entropy, critic_loss=critic_loss, kl=kl, clip=clipped)

    def state(self) -> dict:
        return dict(policy=self.policy.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), steps=self.steps, return_std=self.return_std)

    def load(self, state: dict):
        self.policy.load_state_dict(state["policy"])
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr  # the current setting, not the saved one
        self.steps, self.return_std = state["steps"], state["return_std"]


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
