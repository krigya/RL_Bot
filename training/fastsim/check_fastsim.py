"""
Checks that the fast simulator does the same as the Python one: same starts, same buttons, then
every input, reward, score and match ending is compared. Run it after changing either of them.
"""

import argparse
import os
import random
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parents[2] / "src")]

import numpy as np

from env import AGENTS, build_env, observe
from fastsim import FastSimulators, start_row
from rewards import METRICS
from rl.obs import make_action_table
from rl.policy import Policy
from states import SituationMutator, place_ball, place_car, vec

DATA = Path.home() / "rl_training"
SAME = 1e-3  # after a bounce or two, tiny rounding differences grow and the games go separate ways


class RareEvents(SituationMutator):
    """Setups that almost always lead to a demo or a flip reset, which normal games rarely have."""

    def demo(self, state, attacker, defender):
        x, y = random.uniform(-2000, 2000), random.uniform(-3000, 1000)
        place_ball(state, vec(-x, 3000, 93), (0, 0, 0))
        place_car(attacker, vec(x, y, 17), np.pi / 2, speed=2290, boost=100)
        attacker.supersonic_time = 0.0
        place_car(defender, vec(x + random.uniform(-20, 20), y + random.uniform(500, 1200), 17), 0, boost=30)

    def reset(self, state, attacker, defender):
        x, y, z = random.uniform(-2000, 2000), random.uniform(-2000, 2000), random.uniform(700, 1400)
        place_car(attacker, vec(x, y, z), np.pi / 2, roll=np.pi, vel=(0, 300, 200), boost=50, ground=False)
        attacker.has_jumped = attacker.has_flipped = True
        attacker.flip_time = 1.0
        # upside down above the ball, wheels pointing up: the ball drops onto them
        place_ball(state, vec(x + random.uniform(-15, 15), y + random.uniform(-15, 15), z + 170), (0, 300, -400), spin=0.5)
        place_car(defender, vec(-x, 4500, 17), -np.pi / 2)


def button(*controls) -> int:
    return int(np.flatnonzero((make_action_table() == controls).all(1))[0])


FORWARD, NOTHING = button(1, 0, 0, 0, 0, 0, 1, 0), button(0, 0, 0, 0, 0, 0, 0, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll", type=Path, default=DATA / "fastsim.dll")
    parser.add_argument("--games", type=int, default=12, help="games per starting situation and stage")
    args = parser.parse_args()
    policy = Policy(DATA / "policy.npz")
    random.seed(0), np.random.seed(0)
    steps = endings = 0
    worst = dict(input=0.0, reward=0.0, stats=0.0)
    first_gap, seen, wrong_end = [], np.zeros(len(METRICS)), 0
    for stage in (1, 2):
        fast = FastSimulators(args.dll, 1, 1, stage, pool=50)
        for start in ("kickoff", "random", "shot", "aerial", "wall", "dribble", "air_dribble", "demo", "reset"):
            env = build_env(stage, {start: 1})
            env.state_mutator.mutators = (env.state_mutator.mutators[0], RareEvents({start: 1}))
            for _ in range(args.games):
                env.reset()
                fast.reset(0, start_row(env.state))
                obs, gap = observe([env]), None
                worst["input"] = max(worst["input"], np.abs(obs - fast.obs).max())
                rare = start in ("demo", "reset", "air_dribble")
                for t in range(400):
                    choice = []
                    for o in obs:
                        p = policy.probabilities(o).astype(float)
                        choice.append(int(np.random.choice(90, p=p / p.sum())))
                    if rare and t < 15:  # hold still (reset) or boost straight ahead (the others)
                        choice = [NOTHING if start == "reset" else FORWARD] * 2
                    _, reward, term, trunc = env.step(dict(zip(AGENTS, choice)))
                    fast.step(np.array(choice))
                    obs = observe([env])
                    steps += 1
                    stats = np.array([env.shared_info[m] for m in METRICS])
                    status = 1 if term[AGENTS[0]] else 2 if trunc[AGENTS[0]] else 0
                    scorer = env.state.scoring_team
                    theirs = fast.final_obs if fast.done[0] else fast.obs
                    error = np.abs(obs - theirs).max()
                    if error > SAME:
                        gap = t
                        break
                    seen += stats
                    worst["input"] = max(worst["input"], error)
                    worst["reward"] = max(worst["reward"], *(abs(reward[a] - fast.rewards[i]) for i, a in enumerate(AGENTS)))
                    worst["stats"] = max(worst["stats"], np.abs(stats - fast.metrics[0]).max())
                    if status != fast.done[0] or (-1 if scorer is None else scorer) != fast.scorer[0]:
                        wrong_end += 1
                    if status:
                        endings += 1
                        break
                first_gap.append(gap)
        fast.close()
    drifted = [g for g in first_gap if g is not None]
    print(f"{steps} steps in {len(first_gap)} games, {endings} played to the end")
    print("largest differences:", {k: float(f"{v:.2g}") for k, v in worst.items()}, "| wrong endings:", wrong_end)
    print("events compared:", {m: round(float(v)) for m, v in zip(METRICS, seen) if m not in ("speed", "boost", "touch_height")})
    print(f"games that drifted apart: {len(drifted)}", f"(earliest after {min(drifted)} steps)" if drifted else "")


if __name__ == "__main__":
    main()
