"""
Plays simulated 1v1 matches to see how good the bot is: against the starter ball-chasing bot,
and against an older version of itself.

    python evaluate.py                    newest save vs. the oldest one that's still around
    python evaluate.py --a 500 --b 250    the saves closest to 500M and 250M steps
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import multiprocessing as mp
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from env import build_env, observe
from rl.obs import TICK_SKIP, make_action_table
from rl.policy import Policy
from train import DATA_DIR, list_saves

TABLE = make_action_table()


def chaser(obs):
    """The bot this project started with: full throttle at the ball."""
    forward, right = obs[80], obs[81]  # where the ball is relative to the car
    steer = 0 if abs(np.arctan2(right, forward)) < 0.1 else np.sign(right)
    return int(np.flatnonzero((TABLE == [1, steer, 0, steer, 0, 0, 0, 0]).all(1))[0])


def load(path):
    if path is None:
        return chaser
    policy = Policy(path)
    return lambda obs: int(policy.probabilities(obs).argmax())


def play(job):
    """A chunk of matches from kickoff. The two bots swap sides after every one."""
    path_a, path_b, seed, minutes = job
    random.seed(seed)
    np.random.seed(seed)
    a, b = load(path_a), load(path_b)
    env = build_env(0, starts={"kickoff": 1})
    goals_a = goals_b = touches = air = steps = 0
    a_is_blue = seed % 2 == 0
    while steps < minutes * 60 * 120 / TICK_SKIP:
        env.reset()
        done = False
        blue, orange = (a, b) if a_is_blue else (b, a)
        while not done:
            obs = observe([env])
            _, _, term, trunc = env.step({"blue-0": blue(obs[0]), "orange-0": orange(obs[1])})
            steps += 1
            mine = env.state.cars["blue-0" if a_is_blue else "orange-0"]
            if mine.ball_touches:
                touches += 1
                air += int(not mine.on_ground and mine.physics.position[2] > 300)
            done = any(term.values()) or any(trunc.values())
        scorer = env.state.scoring_team
        if scorer is not None:
            if (scorer == 0) == a_is_blue:
                goals_a += 1
            else:
                goals_b += 1
        a_is_blue = not a_is_blue
    return goals_a, goals_b, touches, air, steps


def main():
    import torch
    from ppo import to_numpy_policy

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="main")
    parser.add_argument("--a", type=float, help="millions of steps")
    parser.add_argument("--b", type=float, help="millions of steps")
    parser.add_argument("--minutes", type=float, default=60, help="simulated match time per opponent")
    parser.add_argument("--procs", type=int, default=8)
    args = parser.parse_args()

    saves = list_saves(args.run)
    if not saves:
        sys.exit("No saves yet. Run train.bat first.")

    def pick(millions, default):
        return default if millions is None else min(saves, key=lambda s: abs(int(s.stem[:-1]) - millions))

    def export(save):
        out = DATA_DIR / f"eval-{save.stem}.npz"
        state = torch.load(save, map_location="cpu", weights_only=True)
        np.savez(out, **to_numpy_policy(state["policy"], state["steps"]))
        return out

    a, b = pick(args.a, saves[-1]), pick(args.b, saves[0])
    path_a = export(a)
    opponents = [("the starter bot", None)] + ([(f"itself at {b.stem}", export(b))] if b != a else [])
    try:
        with mp.get_context("spawn").Pool(args.procs) as pool:
            for name, path_b in opponents:
                jobs = [(path_a, path_b, seed, args.minutes / args.procs) for seed in range(args.procs)]
                won, lost, touches, air, steps = np.sum(pool.map(play, jobs), axis=0)
                minutes = steps * TICK_SKIP / 120 / 60
                print(f"{a.stem} bot vs {name}: {won}-{lost} over {minutes:.0f} simulated minutes, "
                      f"{touches / minutes:.1f} touches/min ({100 * air / max(1, touches):.0f}% in the air)", flush=True)
    finally:
        for p in {path_a, *(p for _, p in opponents if p)}:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
