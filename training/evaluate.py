"""
Plays simulated 1v1 matches from kickoff to see how good the bot is.

    python evaluate.py                      newest save vs. the starter bot, Nexto and its oldest save
    python evaluate.py main:100 main:25     two saves against each other (run name : millions of steps)
    python evaluate.py coached nexto        newest save of another run vs. Nexto

Players: "starter" (the ball chaser this project began with), "nexto" (a public bot, about GC1),
a run name, or run:steps.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train import DATA_DIR, list_saves

NEXTO = DATA_DIR / "nexto" / "nexto-weights.npz"


def starter():
    """Full throttle at the ball."""
    import torch
    from rl.obs import make_action_table
    rows = [tuple(r) for r in make_action_table().tolist()]
    drive = [rows.index((1, steer, 0, steer, 0, 0, 0, 0)) for steer in (-1, 0, 1)]
    drive = torch.tensor(drive, device="cuda")

    def play(obs):
        angle = torch.atan2(obs[:, 81], obs[:, 80])  # direction of the ball from the car
        return drive[torch.where(angle.abs() < 0.1, 0, angle.sign()).long() + 1]
    return play


def load_player(name: str):
    import torch
    from coach import Coach
    from ppo import make_policy
    if name == "starter":
        return name, starter()
    if name == "nexto":
        coach = Coach(NEXTO)
        return name, lambda obs: coach(obs).argmax(-1)
    run, _, millions = name.partition(":")
    saves = list_saves(run)
    if not saves:
        sys.exit(f"No saves for '{run}'. Train it first.")
    path = min(saves, key=lambda s: abs(int(s.stem[:-1]) - float(millions))) if millions else saves[-1]
    policy = make_policy().to("cuda")
    policy.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["policy"])
    return f"{run}:{path.stem}", lambda obs: policy(obs).argmax(-1)


def play(sims, a, b, minutes: float) -> tuple[int, int, float]:
    """Goals for a, goals for b, and simulated minutes. Player a is blue in half of the matches."""
    import torch
    from rl.obs import TICK_SKIP
    shared, n = sims.shared, sims.n_matches
    a_blue = torch.arange(n, device="cuda") % 2 == 0
    a_cars = torch.arange(n, device="cuda") * 2 + (~a_blue)
    b_cars = torch.arange(n, device="cuda") * 2 + a_blue
    a_team = (~a_blue).cpu().numpy()
    won = lost = 0
    steps = int(minutes * 60 * 120 / TICK_SKIP / n)
    actions = torch.zeros(2 * n, dtype=torch.int64, device="cuda")
    with torch.no_grad():
        for _ in range(steps):
            obs = torch.from_numpy(shared.obs).to("cuda")
            actions[a_cars], actions[b_cars] = a(obs[a_cars]), b(obs[b_cars])
            sims.step(actions.cpu().numpy())
            scored = shared.scorer >= 0
            won += int((scored & (shared.scorer == a_team)).sum())
            lost += int((scored & (shared.scorer != a_team)).sum())
    return won, lost, steps * n * TICK_SKIP / 120 / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="*", help="first player, then everyone it should play against")
    parser.add_argument("--minutes", type=float, default=1000, help="simulated match time per opponent")
    parser.add_argument("--procs", type=int, default=20)
    args = parser.parse_args()

    from worker import Simulators
    players = args.players or ["main"]
    if len(players) == 1:
        run = players[0].partition(":")[0]
        players += ["starter"] + (["nexto"] if NEXTO.exists() else [])
        saves = list_saves(run)
        if len(saves) > 1:
            players.append(f"{run}:{saves[0].stem[:-1]}")
    (name_a, a), *others = [load_player(p) for p in players]
    for name_b, b in others:
        sims = Simulators(args.procs, 24, 0, starts={"varied_kickoff": 1})
        try:
            won, lost, minutes = play(sims, a, b, args.minutes)
        finally:
            sims.close()
        print(f"{name_a} vs {name_b}: {won}-{lost} ({100 * won / max(1, won + lost):.0f}% of goals)"
              f" in {minutes:.0f} simulated minutes", flush=True)


if __name__ == "__main__":
    main()
