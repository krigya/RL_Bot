"""
Trains the bot by playing against itself. Double-click train.bat to run it.

Keys while it runs:  q = save and quit   s = save now   p = pause
It always carries on from the last save, so you can stop and start whenever you like.

Saves go to C:/Users/<you>/rl_training (outside OneDrive, because they change constantly).
The in-game bot always loads the newest one from there.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # must be set before numpy loads

import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

DATA_DIR = Path(os.environ.get("RL_DATA_DIR", Path.home() / "rl_training"))
SAVE_EVERY = 25_000_000
KEEP_RECENT = 5  # plus one permanent save every 250M steps
ROLLOUT = 160  # steps per match between updates (about 10 seconds of play)
OLD_OPPONENT_SHARE = 0.15  # share of matches played against an older version


def list_saves(run: str) -> list[Path]:
    """Oldest first. The file name is the number of steps in millions."""
    return sorted((DATA_DIR / "saves" / run).glob("*M.pt"), key=lambda p: int(p.stem[:-1]))


def save_atomic(path: Path, write):
    tmp = path.with_name("tmp-" + path.name)
    write(tmp)
    os.replace(tmp, path)


def save(learner, run: str):
    import torch
    from ppo import to_numpy_policy
    folder = DATA_DIR / "saves" / run
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{round(learner.steps / 1e6)}M.pt"
    save_atomic(path, lambda p: torch.save(learner.state(), p))
    live = DATA_DIR / ("policy.npz" if run == "main" else f"policy-{run}.npz")
    save_atomic(live, lambda p: np.savez(p, **to_numpy_policy(learner.policy.state_dict(), learner.steps)))
    for old in list_saves(run)[:-KEEP_RECENT]:
        if int(old.stem[:-1]) % 250 >= SAVE_EVERY // 1_000_000:
            old.unlink()
    print(f"Saved {path.name}. The in-game bot will use it next match.", flush=True)


def key_pressed() -> str:
    try:
        import msvcrt
        return msvcrt.getwch().lower() if msvcrt.kbhit() else ""
    except ImportError:
        return ""


def summarise(metrics: np.ndarray, n_steps: int) -> dict:
    from rewards import METRICS
    from rl.obs import TICK_SKIP
    total = dict(zip(METRICS, metrics.tolist()))
    hours = n_steps * TICK_SKIP / 120 / 3600  # simulated match time
    touches, goals = max(1.0, total["touches"]), max(1.0, total["goals"])
    return dict(
        touches_per_min=total["touches"] / hours / 60, air_touch_pct=100 * total["aerial_touches"] / touches,
        touch_height=total["touch_height"] / touches, goals_per_hour=total["goals"] / hours,
        air_goal_pct=100 * total["aerial_goals"] / goals, resets_per_hour=total["flip_resets"] / hours,
        demos_per_hour=total["demos"] / hours, speed=total["speed"] / n_steps / 2,
        in_air_pct=50 * total["in_air"] / n_steps, boost=total["boost"] / n_steps / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="main", help="name of the training run")
    parser.add_argument("--procs", type=int, default=20, help="simulator processes (lower = PC stays usable)")
    parser.add_argument("--matches", type=int, default=24, help="matches per process")
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--steps", type=float, help="stop after this many million more steps")
    args = parser.parse_args()

    import torch
    from ppo import Learner, make_policy, sample
    from stages import STAGES, stage_for
    from worker import RUNNING, TERMINATED, Simulators

    learner = Learner(lr=args.lr)
    saves = list_saves(args.run)
    if saves:
        learner.load(torch.load(saves[-1], map_location="cuda", weights_only=True))
    stop_at = learner.steps + args.steps * 1e6 if args.steps else float("inf")
    stage = stage_for(learner.steps)
    print(f"{learner.steps / 1e6:.0f}M steps so far, stage {STAGES[stage]['name']}. Starting simulators...", flush=True)

    # Older versions of itself to play against
    old_policies = [torch.load(p, map_location="cuda", weights_only=True)["policy"] for p in saves[:-1]]
    opponent = make_policy().to("cuda")

    sims = Simulators(args.procs, args.matches, stage)
    shared, n_matches = sims.shared, sims.n_matches
    n_agents = n_matches * 2
    # In these matches one car (blue and orange alternating) is driven by an older version.
    n_old = int(n_matches * OLD_OPPONENT_SHARE)
    old_match = np.linspace(0, n_matches - 1, n_old).astype(int)
    old_agents = old_match * 2 + np.arange(n_old) % 2
    old_agents_gpu = torch.as_tensor(old_agents, device="cuda")

    log_path = DATA_DIR / "saves" / f"{args.run}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gpu = lambda x: torch.from_numpy(x).to("cuda")
    shape = (ROLLOUT, n_agents)
    buf_obs = torch.zeros((*shape, shared.obs.shape[1]), device="cuda")
    buf_act = torch.zeros(shape, dtype=torch.int64, device="cuda")
    buf_logp, buf_val, buf_next, buf_rew, buf_end, buf_cut = (torch.zeros(shape, device="cuda") for _ in range(6))
    last_save, wins, losses = learner.steps, 0, 0

    try:
        while learner.steps < stop_at:
            start = time.perf_counter()
            use_old = bool(old_policies)
            if use_old:
                opponent.load_state_dict(random.choice(old_policies))
            metrics = np.zeros(shared.metrics.shape[1])
            final_obs, final_at = [], []

            # 1. Play
            with torch.no_grad():
                obs = gpu(shared.obs)
                for t in range(ROLLOUT):
                    logits = learner.policy(obs)
                    if use_old:
                        logits[old_agents_gpu] = opponent(obs[old_agents_gpu])
                    actions, logp = sample(logits)
                    buf_obs[t], buf_act[t], buf_logp[t] = obs, actions, logp
                    sims.step(actions.cpu().numpy())

                    buf_rew[t] = gpu(shared.rewards)
                    done = shared.done.copy()
                    buf_end[t] = gpu((done == TERMINATED).astype(np.float32))
                    buf_cut[t] = gpu((done != RUNNING).astype(np.float32))
                    finished = np.flatnonzero(done)
                    if len(finished):  # these have already been reset, so keep how they ended
                        final_obs.append(shared.final_obs[finished])
                        final_at.append(t * n_agents + finished)
                    metrics += shared.metrics.sum(0)
                    if use_old:
                        scorer = shared.scorer[old_match]
                        wins += int(((scorer >= 0) & (scorer != old_agents % 2)).sum())
                        losses += int(((scorer >= 0) & (scorer == old_agents % 2)).sum())
                    obs = gpu(shared.obs)
                # How good each moment was, and how good the moment after it was
                for t in range(0, ROLLOUT, 40):
                    buf_val[t:t + 40] = learner.critic(buf_obs[t:t + 40]).squeeze(-1)
                buf_next[:-1] = buf_val[1:]
                buf_next[-1] = learner.critic(obs).squeeze(-1)
                if final_obs:
                    buf_next.view(-1)[gpu(np.concatenate(final_at))] = (
                        learner.critic(gpu(np.concatenate(final_obs))).squeeze(-1))
                # After a goal the real game carries on with a kickoff, so a goal is followed by an
                # average moment. If nothing followed it, scoring would cost the bot everything it
                # expected to earn by playing on, and it would learn to avoid goals.
                buf_next = torch.where(buf_end > 0, buf_val.mean(), buf_next)
                buf_cut[-1] = 1
                adv, returns = learner.advantages(buf_rew, buf_val, buf_next, buf_cut)
            played = time.perf_counter()

            # 2. Learn, leaving out the cars driven by an older version
            keep = torch.ones(n_agents, dtype=torch.bool, device="cuda")
            if use_old:
                keep[old_agents_gpu] = False
            pick = lambda x: x[:, keep].flatten(0, 1)
            result = learner.update(pick(buf_obs), pick(buf_act), pick(buf_logp), pick(adv), pick(returns))
            learner.steps += ROLLOUT * int(keep.sum())
            end = time.perf_counter()

            # 3. Report
            s = summarise(metrics, ROLLOUT * n_matches)
            row = dict(steps=learner.steps, steps_per_sec=ROLLOUT * int(keep.sum()) / (end - start),
                       play_time=played - start, learn_time=end - played,
                       reward=float(buf_rew.mean()), **result, **s, wins_vs_old=wins, losses_vs_old=losses)
            is_new = not log_path.exists()
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(["time", "stage", *row])
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), STAGES[stage]["name"],
                                 *(round(float(v), 5) for v in row.values())])
            versus = f" | vs old {wins}-{losses}" if wins + losses else ""
            print(f"[{STAGES[stage]['name']}] {learner.steps / 1e6:7.1f}M | {row['steps_per_sec'] / 1000:3.0f}k/s"
                  f" | touches/min {s['touches_per_min']:4.1f} ({s['air_touch_pct']:2.0f}% air)"
                  f" | goals/hr {s['goals_per_hour']:4.0f} ({s['air_goal_pct']:2.0f}% air)"
                  f" | resets/hr {s['resets_per_hour']:4.1f} | speed {s['speed']:4.0f}"
                  f" | entropy {result['entropy']:.2f}{versus}", flush=True)
            if not np.isfinite(result["critic_loss"]):
                raise RuntimeError("Training blew up (NaN). Nothing was saved; restart to go back to the last save.")

            # 4. Save, change stage, keys
            if stage_for(learner.steps) != stage:
                stage = stage_for(learner.steps)
                shared.stage[0] = stage
                print(f"=== New stage: {STAGES[stage]['name']} ===", flush=True)
            key = key_pressed()
            if key == "p":
                print("Paused. Press p to carry on.", flush=True)
                while key_pressed() != "p":
                    time.sleep(0.2)
            if key in ("s", "q") or learner.steps - last_save >= SAVE_EVERY or learner.steps >= stop_at:
                save(learner, args.run)
                old_policies.append({k: v.clone() for k, v in learner.policy.state_dict().items()})
                old_policies = old_policies[-20:]
                last_save, wins, losses = learner.steps, 0, 0
            if key == "q":
                break
    except KeyboardInterrupt:
        print("Stopping...")
        save(learner, args.run)
    finally:
        sims.close()


if __name__ == "__main__":
    main()
