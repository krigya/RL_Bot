"""
Fast kickoffs. The bot follows a fixed list of buttons (a speedflip) until it's close to the ball,
then it plays by itself again. Used by BOTH the training and the real in-game bot.

The lists were found by trying tens of thousands of kickoffs in the simulator and keeping the fastest
ones that still work when the car starts slightly off. They get to the ball about half a second sooner
than the bot managed on its own.
"""

import numpy as np

from rl.obs import POS_COEF, make_action_table

STEER, BOT = -1, -2  # boost and steer towards the ball / let the bot decide from here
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


_NOTHING, _BRAKE, _ROLL = (_index[(t, 0, 0, 0, 0, 0, 0, 0)] for t in (0, -1, 1))


class Kickoffs:
    """Drives the kickoffs of n cars. It reads the same observations as the bot (see obs.py)."""

    def __init__(self, n: int, share: float = 1.0, fakes: float = 0.0, seed: int | None = None):
        # How many kickoffs are speedflips, and how many are fakes. The bot does the others by itself.
        self.share, self.fakes = share, fakes
        self.rng = np.random.default_rng(seed)
        self.step = np.full(n, LONGEST)  # LONGEST = not driving this car
        self.plan = np.full((n, LONGEST), STEER)  # what to press at each step
        self.parked = np.zeros(n, dtype=bool)  # was standing still on its spawn the last time we looked

    def fake(self) -> np.ndarray:
        """Waits, rolls up slowly, or goes for it and then brakes. After that the bot plays on by itself."""
        kind, plan = self.rng.integers(3), np.full(LONGEST, BOT)
        if kind == 0:
            plan[:self.rng.integers(5, 36)] = _NOTHING
        elif kind == 1:
            plan[:self.rng.integers(8, 26)] = _ROLL
        else:
            go, stop = self.rng.integers(3, 13), self.rng.integers(4, 21)
            plan[:go], plan[go:go + stop] = STEER, _BRAKE
        return plan

    def drive(self, obs: np.ndarray, actions: np.ndarray, cars=slice(None)) -> np.ndarray:
        """
        Replaces the actions of cars that are in a kickoff. Returns which ones it replaced.
        cars: which of the n cars these observations belong to.
        """
        step, plan, parked = self.step[cars], self.plan[cars], self.parked[cars].copy()
        ball, car = obs[:, 0:3], obs[:, 51:54] / POS_COEF
        waiting = (np.abs(ball[:, :2]) < 10 * POS_COEF).all(1) & (np.abs(obs[:, 3:6]) < 1e-4).all(1)
        far = obs[:, 86] >= HANDOVER * POS_COEF
        step[~waiting | ~far] = LONGEST
        still = waiting & (np.abs(obs[:, 60:63]) < 0.01).all(1)
        now_parked = np.zeros(len(obs), dtype=bool)
        if still.any():
            distance = np.linalg.norm(np.abs(car[still, None, :2]) - np.abs(_spawns), axis=-1)
            at_spawn = (distance.min(1) < 60) & (car[still, 1] < 0)
            now_parked[np.flatnonzero(still)[at_spawn]] = True
            at_spawn &= ~parked[still]  # it only just got there, so this is a new kickoff
            new = np.flatnonzero(still)[at_spawn]
            if len(new):
                script = _scripts[distance.argmin(1)[at_spawn]]
                plan[new] = np.where(car[new, :1] > 60, _mirror[script], script)
                dice = self.rng.random(len(new))
                step[new] = np.where(dice < self.share + self.fakes, 0, LONGEST)
                for i in new[(dice >= self.share) & (dice < self.share + self.fakes)]:
                    plan[i] = self.fake()
        driving = step < LONGEST
        if driving.any():
            choice = plan[driving, step[driving]]
            done = np.flatnonzero(driving)[choice == BOT]
            step[done], driving[done] = LONGEST, False
        if driving.any():
            choice = plan[driving, step[driving]]
            angle = np.arctan2(obs[driving, 81], obs[driving, 80])  # direction of the ball from the car
            steer = _steer[np.where(np.abs(angle) < 0.035, 0, np.sign(angle)).astype(int) + 1]
            actions[driving] = np.where(choice == STEER, steer, choice)
            step[driving] += 1
        self.step[cars], self.plan[cars], self.parked[cars] = step, plan, now_parked
        return driving
