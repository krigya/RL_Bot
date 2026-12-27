"""
Fast kickoffs. The bot follows a fixed list of buttons (a speedflip) until it's close to the ball,
then it plays by itself again. Used by BOTH the training and the real in-game bot.

The lists were found by trying tens of thousands of kickoffs in the simulator and keeping the fastest
ones that still work when the car starts slightly off. They get to the ball about half a second sooner
than the bot managed on its own.
"""

import numpy as np

from rl.obs import POS_COEF, make_action_table

STEER = -1  # boost and steer towards the ball
LONGEST = 45  # steps (3 seconds) before giving up
HANDOVER = 1000  # the bot takes over this far from the ball, so that it can choose how to hit it
# Spawn (seen from your own side, on the left) -> which button combo to press at each step.
# After the list ends it just keeps steering at the ball.
SCRIPTS = {
    (-2048, -2560): [18, 18, 18, 18, 18, 22, 22, 57, 83, 81, 33, 73, 73, 73, 73, 73, 73, 22, 22, 24, 53, 48, 45],
    (-256, -3840): [67, 53, -1, -1, 35, -1, 47, 83, 87, 33, 73, 73, 73, 73, 73, 73, 73, 14, 73, 73, 73, 19, 57, 57],
    (0, -4608): [18, 18, 18, 18, 18, 18, 14, 57, 71, 41, 81, 81, 81, 69, 69, 69, 71, 69, 69, -1, -1, -1, -1, 18],
}

_table = make_action_table()
_index = {tuple(row): i for i, row in enumerate(_table.tolist())}
_steer = np.array([_index[(1, s, 0, s, 0, 0, 1, 0)] for s in (-1, 0, 1)])
_mirror = np.array([_index[(t, -s, p, -y, -r, j, b, h)] for t, s, p, y, r, j, b, h in _table.tolist()] + [STEER])
_spawns = np.array(list(SCRIPTS), dtype=np.float32)
_scripts = np.full((len(SCRIPTS), LONGEST), STEER)
for _row, _script in zip(_scripts, SCRIPTS.values()):
    _row[:len(_script)] = _script


class Kickoffs:
    """Drives the kickoffs of n cars. It reads the same observations as the bot (see obs.py)."""

    def __init__(self, n: int, share: float = 1.0, seed: int | None = None):
        self.share = share  # how many of the kickoffs to drive. The bot does the others by itself.
        self.rng = np.random.default_rng(seed)
        self.step = np.full(n, LONGEST)  # LONGEST = not in a kickoff
        self.script = np.zeros(n, dtype=np.int64)
        self.mirrored = np.zeros(n, dtype=bool)

    def drive(self, obs: np.ndarray, actions: np.ndarray, cars=slice(None)) -> np.ndarray:
        """
        Replaces the actions of cars that are in a kickoff. Returns which ones it replaced.
        cars: which of the n cars these observations belong to.
        """
        step, script, mirrored = self.step[cars], self.script[cars], self.mirrored[cars]
        ball, car = obs[:, 0:3], obs[:, 51:54] / POS_COEF
        waiting = (np.abs(ball[:, :2]) < 10 * POS_COEF).all(1) & (np.abs(obs[:, 3:6]) < 1e-4).all(1)
        step[~waiting | (obs[:, 86] < HANDOVER * POS_COEF)] = LONGEST
        still = waiting & (np.abs(obs[:, 60:63]) < 0.01).all(1)
        if still.any():
            seen = np.abs(car[still, None, :2]) - np.abs(_spawns)
            distance = np.linalg.norm(seen, axis=-1)
            at_spawn = (distance.min(1) < 60) & (car[still, 1] < 0) & (step[still] >= LONGEST)
            new = np.flatnonzero(still)[at_spawn]
            script[new], mirrored[new] = distance.argmin(1)[at_spawn], car[new, 0] > 60
            step[new] = np.where(self.rng.random(len(new)) < self.share, 0, LONGEST + 1)
        driving = step < LONGEST
        if driving.any():
            choice = _scripts[script[driving], step[driving]]
            choice = np.where(mirrored[driving], _mirror[choice], choice)
            angle = np.arctan2(obs[driving, 81], obs[driving, 80])  # direction of the ball from the car
            steer = _steer[np.where(np.abs(angle) < 0.035, 0, np.sign(angle)).astype(int) + 1]
            actions[driving] = np.where(choice == STEER, steer, choice)
            step[driving] += 1
        self.step[cars], self.script[cars], self.mirrored[cars] = step, script, mirrored
        return driving
