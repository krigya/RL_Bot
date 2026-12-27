"""Runs the trained neural net with plain numpy, so the in-game bot doesn't need PyTorch."""

from pathlib import Path

import numpy as np

from rl.obs import OBS_SIZE, make_action_table


class Policy:
    def __init__(self, path: str | Path):
        with np.load(path) as f:
            self.timesteps = int(f["timesteps"])
            n = int(f["n_hidden"])
            self.hidden = [(f[f"w{i}"], f[f"b{i}"], f[f"g{i}"], f[f"o{i}"]) for i in range(n)]
            self.out_w, self.out_b = f["w_out"], f["b_out"]
        self.actions = make_action_table()
        if self.hidden[0][0].shape[1] != OBS_SIZE:
            raise ValueError(
                f"{path} was trained with {self.hidden[0][0].shape[1]} inputs but the bot now "
                f"produces {OBS_SIZE}. Retrain, or undo the change to rl/obs.py."
            )

    def probabilities(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        for w, b, gain, offset in self.hidden:  # linear -> layer norm -> relu
            x = w @ x + b
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * gain + offset
            x = np.maximum(x, 0)
        x = self.out_w @ x + self.out_b
        x = np.exp(x - x.max())
        return x / x.sum()

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        p = self.probabilities(obs)
        i = int(p.argmax()) if deterministic else int(np.random.choice(len(p), p=p / p.sum()))
        return self.actions[i]
