"""
Nexto, the bot that coaches ours. https://github.com/Rolv-Arild/Necto

Nexto was made by Rolv-Arild Braaten and the Necto team, and is licensed CC BY-NC-SA 4.0. If you
share a bot that was coached by it: credit them, keep it non-commercial and use the same licence.

It picks from the same 90 button combos as our bot, 15 times a second, so our bot can learn
directly from what Nexto would press in the same situation.
"""

import numpy as np
import torch
import torch.nn.functional as F

from rl.obs import PAD_LOCATIONS, make_action_table


class Coach:
    def __init__(self, path, device="cuda"):
        # Nexto's published file needs an old PyTorch, so its weights were copied out into this one
        with np.load(path) as f:
            self.w = {k: torch.as_tensor(f[k], device=device) for k in f.files}
        actions = torch.as_tensor(make_action_table(), device=device)
        for i in (0, 2, 4):
            actions = self.linear(f"output.net.{i}", actions if i == 0 else torch.relu(actions))
        self.action_keys = torch.relu(actions)
        pads = torch.zeros(34, 24, device=device)
        pads[:, 4] = 1  # "this is a boost pad"
        xy = torch.as_tensor(PAD_LOCATIONS, device=device)
        big = torch.zeros(34, dtype=torch.bool, device=device)
        big[[3, 4, 15, 18, 29, 30]] = True
        pads[:, 5:7] = xy / 2300
        pads[:, 7] = torch.where(big, 73.0, 70.0) / 2300
        pads[:, 20] = torch.where(big, 1.0, 0.12)
        self.pads = pads

    def inputs(self, obs: torch.Tensor):
        """Rewrites our observation (see rl/obs.py) the way Nexto expects it."""
        n = len(obs)
        things = torch.zeros(n, 37, 24, device=obs.device)  # me, opponent, ball, 34 boost pads
        things[:, 0, :2] = 1  # me, my team
        things[:, 1, 2] = 1  # opponent
        for row, start in ((0, 51), (1, 87)):
            car = obs[:, start:start + 29]
            things[:, row, 5:8], things[:, row, 8:11] = car[:, 0:3], car[:, 9:12]  # position, velocity
            things[:, row, 11:17], things[:, row, 17:20] = car[:, 3:9], car[:, 12:15]  # facing, spin
            things[:, row, 20], things[:, row, 21] = car[:, 21], (car[:, 28] > 0).float()  # boost, demoed
            things[:, row, 22:24] = car[:, 22:24]  # on ground, has flip
        things[:, 2, 3] = 1  # ball
        things[:, 2, 5:11], things[:, 2, 17:20] = obs[:, 0:6], obs[:, 6:9]
        things[:, 3:] = self.pads
        things[:, 3:, 21] = (obs[:, 9:43] >= 0.999).float()  # pad is ready

        me = torch.zeros(n, 1, 32, device=obs.device)
        me[:, 0, :24] = things[:, 0]
        me[:, 0, 24:] = obs[:, 43:51]  # last buttons pressed

        # Everything is seen from the car: moved to its position and turned so that it faces +y
        things[:, :, 5:8] -= me[:, :, 5:8]
        angle = torch.atan2(me[:, :, 11], me[:, :, 12])[:, :, None]
        cos, sin = torch.cos(angle), torch.sin(angle)
        x, y = things[:, :, 5:20:3].clone(), things[:, :, 6:20:3].clone()
        things[:, :, 5:20:3] = cos * x - sin * y
        things[:, :, 6:20:3] = sin * x + cos * y
        return me, things

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def norm(self, name, x):
        return F.layer_norm(x, (128,), self.w[name + ".weight"], self.w[name + ".bias"])

    def network(self, me, things):
        """Nexto's brain: the car looks at everything on the field twice, then scores each action."""
        for i in (0, 2):
            me = torch.relu(self.linear(f"earl.query_preprocess.{i}", me))
            things = torch.relu(self.linear(f"earl.key_value_preprocess.{i}", things))
        heads = lambda x: x.unflatten(-1, (4, 32)).transpose(1, 2)
        for block in ("earl.blocks.0.", "earl.blocks.1."):
            seen = self.norm(block + "norm2", things)
            weight = self.w[block + "attention.in_proj_weight"].chunk(3)
            bias = self.w[block + "attention.in_proj_bias"].chunk(3)
            q = F.linear(self.norm(block + "norm1", me), weight[0], bias[0])
            k, v = (F.linear(seen, weight[i], bias[i]) for i in (1, 2))
            looked = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
            me = me + self.linear(block + "attention.out_proj", looked.transpose(1, 2).flatten(2))
            hidden = torch.relu(self.linear(block + "linear1", self.norm(block + "norm3", me)))
            me = me + self.linear(block + "linear2", hidden)
        return self.linear("output.emb_convertor", torch.relu(me))[:, 0] @ self.action_keys.T

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        """How much Nexto likes each of the 90 button combos (as logits)."""
        return self.network(*self.inputs(obs))
