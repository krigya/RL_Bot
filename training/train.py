"""
Trains the bot by playing against itself. Double-click train.bat to run it.

Keys while it runs:  q = save and quit   s = save now   p = pause
It always carries on from the last save, so you can stop and start whenever you like.

Saves go to C:/Users/<you>/rl_training (outside OneDrive, because they change constantly).
Every 100M steps it tests itself against Nexto and against its best version so far. The in-game bot
gets the best version, which isn't always the newest.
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
ROLLOUT = 80  # steps per match between updates (about 5 seconds of play)
TEST_EVERY = 100_000_000
TEST_MINUTES = 1000  # simulated, per opponent
WARM_UP = 3_000_000  # with --new-rewards: steps spent only learning what the new rewards are worth
OLD_OPPONENT_SHARE = 0.15  # share of matches played against an older version
FAST_KICKOFFS = 0.7  # share of kickoffs where a car uses the speedflip from rl/kickoff.py
FAKE_KICKOFFS = 0.1  # share where it waits, rolls up slowly or brakes instead

# Coached runs (started with --coach): copy Nexto until COPY_UNTIL, then learn from rewards more and
# more while the coaching fades to COACH_FLOOR. It never goes to zero: without a coach the bot loses its
# finer skills faster than it learns new ones (it fell from 43% of the goals against Nexto to 11%).
COPY_UNTIL = 75_000_000
COACH_FADED = 300_000_000
COACH_FLOOR = 0.1
# Below 1 makes the coach more decisive. Nexto spreads its choices a lot, and copying that made our bot
# press its favourite buttons only 18% of the time, so it was learning from very sloppy matches.
COACH_TEMPERATURE = 0.5
# From COACH_FADED on, its own best version takes over as the coach. Copying a bit of something stops it
# forgetting things, but copying Nexto forever kept it at Nexto's level: from 288M to 453M steps it
# always agreed with Nexto on 43% of its choices and didn't get any better.
SELF_COACHING = 0.2
SELF_LEARNING_RATE = 3e-5  # smaller steps from then on (1e-4 stopped improving)
SELF_TEMPERATURE = 0.7
COACH_MATCHES = 0.2  # share of matches against the coach once the bot has stopped only copying


def list_saves(run: str) -> list[Path]:
    """Oldest first. The file name is the number of steps in millions."""
    return sorted((DATA_DIR / "saves" / run).glob("*M.pt"), key=lambda p: int(p.stem[:-1]))


def save_atomic(path: Path, write):
    tmp = path.with_name("tmp-" + path.name)
    write(tmp)
    os.replace(tmp, path)


def save(learner, run: str) -> Path:
    import torch
    folder = DATA_DIR / "saves" / run
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{round(learner.steps / 1e6)}M.pt"
    save_atomic(path, lambda p: torch.save(learner.state(), p))
    for old in list_saves(run)[:-KEEP_RECENT]:
        if int(old.stem[:-1]) % 250 >= SAVE_EVERY // 1_000_000:
            old.unlink()
    print(f"Saved {path.name}.", flush=True)
    return path


def test(path: Path, run: str, threads: int) -> bool:
    """
    Plays a save against Nexto and the best version so far. Returns whether it's better. If it's better, it becomes the best version
    and the in-game bot will use it. Without this, a run that goes wrong would replace a good bot.
    """
    import json
    import torch
    from evaluate import NEXTO, load_player, load_save, play
    from ppo import playing_policy, to_numpy_policy
    from worker import make_simulators
    best_path, info_path = path.with_name("best.pt"), path.with_name("best.json")
    best = json.loads(info_path.read_text()) if best_path.exists() and info_path.exists() else None

    def share(opponent) -> float:
        sims = make_simulators(480, threads, 0, starts={"varied_kickoff": 1})
        try:
            won, lost, _ = play(sims, load_save(path), opponent, TEST_MINUTES)
        finally:
            sims.close()
        return won / max(1, won + lost)

    result = dict(save=path.stem, vs_nexto=share(load_player("nexto")[1]) if NEXTO.exists() else 0.5)
    text = f"Test: {path.stem} scores {100 * result['vs_nexto']:.0f}% of the goals against Nexto"
    better = True
    if best:
        vs_best = share(load_save(best_path))
        text += f" and {100 * vs_best:.0f}% against {best['save']}, the best so far"
        # Both count, so that beating only its older self or only Nexto isn't enough
        better = vs_best + result["vs_nexto"] - best["vs_nexto"] > 0.5
    if better:
        state = torch.load(path, map_location="cpu", weights_only=True)
        save_atomic(best_path, lambda p: torch.save(state, p))
        info_path.write_text(json.dumps(result))
        live = DATA_DIR / ("policy.npz" if run == "main" else f"policy-{run}.npz")
        save_atomic(live, lambda p: np.savez(p, **to_numpy_policy(playing_policy(state), state["steps"])))
        text += ". New best! The in-game bot will use it next match."
    else:
        text += f". The in-game bot stays on {best['save']}."
    print(text, flush=True)
    with open(DATA_DIR / "saves" / f"{run}-tests.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {text}\n")
    return better


def best_version(run: str):
    """The best version so far as a coach, or None if there isn't one yet."""
    import torch
    from ppo import make_policy, playing_policy
    path = DATA_DIR / "saves" / run / "best.pt"
    if not path.exists():
        return None
    policy = make_policy().to("cuda").requires_grad_(False)
    policy.load_state_dict(playing_policy(torch.load(path, map_location="cuda", weights_only=True)))
    return lambda obs: policy(obs) / SELF_TEMPERATURE


def coaching(steps: int) -> tuple[float, float]:
    """How much to copy the coach (1 = only copy), and the share of matches played against it."""
    if steps < COPY_UNTIL:
        return 1.0, 0.5
    fade = max(0.0, (COACH_FADED - steps) / (COACH_FADED - COPY_UNTIL))
    return COACH_FLOOR + (0.5 - COACH_FLOOR) * fade, COACH_MATCHES


def in_the_air(obs):
    """
    Moments where the car is flying with a high ball. No coaching there: neither Nexto nor its older self
    can control the ball in the air, so copying them would hold it back.
    """
    on_ground, height, ball_height = obs[:, 73] > 0, obs[:, 53] * 2300, obs[:, 2] * 2300
    return ~on_ground & (height > 250) & (ball_height > 350)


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
        air_dribbles_per_hour=total["air_dribbles"] / hours, demos_per_hour=total["demos"] / hours, speed=total["speed"] / n_steps / 2,
        in_air_pct=50 * total["in_air"] / n_steps, boost=total["boost"] / n_steps / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="main", help="name of the training run")
    parser.add_argument("--threads", type=int, default=16, help="CPU threads (lower = PC stays usable)")
    parser.add_argument("--matches", type=int, default=960, help="matches played at the same time")
    parser.add_argument("--coach", action="store_true", help="start a new run that is coached by Nexto")
    parser.add_argument("--lr", type=float, help="learning rate (leave it out to let it pick)")
    parser.add_argument("--steps", type=float, help="stop after this many million more steps")
    parser.add_argument("--new-rewards", action="store_true",
                        help="use this once after changing rewards: it learns what they're worth before it changes "
                             "how it plays")
    args = parser.parse_args()

    import torch
    from coach import Coach
    from ppo import LEARNING_RATE, Learner, make_policy, playing_policy, sample
    from stages import STAGES, stage_for
    from rl.kickoff import Kickoffs
    from worker import RUNNING, TERMINATED, keep_awake, make_simulators

    learner = Learner(lr=args.lr or LEARNING_RATE)
    saves = list_saves(args.run)
    if saves:
        learner.load(torch.load(saves[-1], map_location="cuda", weights_only=True))
    elif args.coach:
        learner.coached = True
    nexto = Coach(DATA_DIR / "nexto" / "nexto-weights.npz") if learner.coached else None
    coach = (lambda obs: nexto(obs) / COACH_TEMPERATURE) if nexto else None
    best = best_version(args.run) if coach else None
    # A coached bot skips the basics: it learns those from the coach
    pick_stage = lambda: max(stage_for(learner.steps), 1 if coach else 0)
    stop_at = learner.steps + args.steps * 1e6 if args.steps else float("inf")
    stage = pick_stage()
    print(f"{learner.steps / 1e6:.0f}M steps so far, stage {STAGES[stage]['name']}. Starting simulators...", flush=True)

    # Older versions of itself to play against
    old_policies = [playing_policy(torch.load(p, map_location="cuda", weights_only=True)) for p in saves[:-1]]
    opponent = make_policy().to("cuda")

    keep_awake()
    sims = make_simulators(args.matches, args.threads, stage, groups=2)
    n_matches = sims.n_matches
    n_agents = n_matches * 2
    guest_order = np.random.default_rng(0).permutation(n_matches)

    def guest_cars(first: float, share: float):
        """One car in some of the matches, half of them blue. They're driven by the coach or an old version."""
        matches = guest_order[int(first * n_matches):int((first + share) * n_matches)]
        cars = matches * 2 + np.arange(len(matches)) % 2
        return matches, cars, torch.as_tensor(cars, device="cuda")

    log_path = DATA_DIR / "saves" / f"{args.run}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gpu = lambda x: torch.from_numpy(x).to("cuda")
    shape = (ROLLOUT, n_agents)
    buf_obs = torch.zeros((*shape, sims.obs.shape[1]), device="cuda")
    buf_act = torch.zeros(shape, dtype=torch.int64, device="cuda")
    buf_logp, buf_val, buf_next, buf_rew, buf_end, buf_cut = (torch.zeros(shape, device="cuda") for _ in range(6))
    results = dict(rewards=np.zeros(shape, dtype=np.float32), done=np.zeros(shape, dtype=np.int8),
                   scorer=np.zeros((ROLLOUT, n_matches), dtype=np.int8))
    kickoffs, on_script = Kickoffs(n_agents, FAST_KICKOFFS, FAKE_KICKOFFS), np.zeros(shape, dtype=bool)
    drivers = {}
    last_save, score = learner.steps, dict(old=[0, 0], coach=[0, 0])
    last_test = learner.steps
    warm_until = learner.steps + (WARM_UP if args.new_rewards else 0)

    try:
        while learner.steps < stop_at:
            start = time.perf_counter()
            guests = []  # (name, policy, matches, cars, cars on the GPU)
            coach_weight, coach_share = coaching(learner.steps) if coach else (0.0, 0.0)
            self_coached = best is not None and learner.steps >= COACH_FADED
            if self_coached:
                coach_weight = SELF_COACHING
                if not args.lr:
                    learner.set_lr(SELF_LEARNING_RATE)
            if coach:
                guests.append(("coach", coach, *guest_cars(0, coach_share)))
            if old_policies and coach_weight < 1:
                opponent.load_state_dict(random.choice(old_policies))
                guests.append(("old", opponent, *guest_cars(coach_share, OLD_OPPONENT_SHARE)))
            metrics = np.zeros(sims.metrics.shape[1])
            final_obs, final_at = [], []

            # 1. Play. The matches are split into groups: while the CPU simulates one, the GPU picks
            #    actions for the other.
            for g in range(sims.groups):
                cars = sims.cars(g)
                inside = [(m >= cars.start // 2) & (m < cars.stop // 2) for _, _, m, _, _ in guests]
                drivers[g] = [(driver, on_gpu[torch.as_tensor(k, device="cuda")] - cars.start)
                              for (_, driver, _, _, on_gpu), k in zip(guests, inside)]

            def choose(t, g):
                cars = sims.cars(g)
                obs = gpu(sims.obs[cars])
                logits = learner.policy(obs)
                for driver, theirs in drivers[g]:
                    logits[theirs] = driver(obs[theirs])
                actions, logp = sample(logits)
                buf_obs[t, cars], buf_act[t, cars], buf_logp[t, cars] = obs, actions, logp
                pressed = actions.cpu().numpy()
                on_script[t, cars] = kickoffs.drive(sims.obs[cars], pressed, cars)
                sims.actions[cars] = pressed

            def record(t, g):
                nonlocal metrics
                cars = sims.cars(g)
                matches = slice(cars.start // 2, cars.stop // 2)
                results["rewards"][t, cars], results["done"][t, cars] = sims.rewards[cars], sims.done[cars]
                results["scorer"][t, matches] = sims.scorer[matches]
                metrics += sims.metrics[matches].sum(0)
                finished = cars.start + np.flatnonzero(sims.done[cars])
                if len(finished):  # these have already been reset, so keep how they ended
                    final_obs.append(sims.final_obs[finished])
                    final_at.append(t * n_agents + finished)

            with torch.no_grad():
                for t in range(ROLLOUT):
                    for g in range(sims.groups):
                        if t:
                            sims.wait(g)
                            record(t - 1, g)
                        choose(t, g)
                        sims.begin(g)
                for g in range(sims.groups):
                    sims.wait(g)
                    record(ROLLOUT - 1, g)
                obs = gpu(sims.obs)
                sims.refresh_starts()
                buf_rew[:] = gpu(results["rewards"])
                buf_end[:] = gpu(results["done"] == TERMINATED).float()
                buf_cut[:] = gpu(results["done"] != RUNNING).float()
                for name, _, matches, cars, _ in guests:
                    scorer = results["scorer"][:, matches]
                    score[name][0] += int(((scorer >= 0) & (scorer != cars % 2)).sum())
                    score[name][1] += int(((scorer >= 0) & (scorer == cars % 2)).sum())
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

            # 2. Learn. Rewards only teach it about the cars it was driving itself.
            mine = ~gpu(on_script)
            for *_, cars in guests:
                mine[:, cars] = False
            flat = lambda x: x.flatten(0, 1)
            coach_logp = None
            if coach_weight > 0:
                teacher = best if self_coached else coach
                coach_logp = torch.cat([torch.log_softmax(teacher(o), -1) for o in flat(buf_obs).split(20_000)])
            result = learner.update(flat(buf_obs), flat(buf_act), flat(buf_logp), flat(adv), flat(returns),
                                    flat(mine), coach_logp, coach_weight,
                                    coached=~in_the_air(flat(buf_obs)) if coach_weight else None,
                                    critic_only=learner.steps < warm_until)
            new_steps = int(mine.sum())
            learner.steps += new_steps
            end = time.perf_counter()

            # 3. Report
            s = summarise(metrics, ROLLOUT * n_matches)
            row = dict(steps=learner.steps, steps_per_sec=new_steps / (end - start),
                       play_time=played - start, learn_time=end - played,
                       reward=float(buf_rew.mean()), **result, **s, coach_weight=coach_weight,
                       **{f"{r}_vs_{who}": score[who][i] for who in score for i, r in enumerate(("wins", "losses"))})
            columns = ["time", "stage", *row]
            if log_path.exists():
                with open(log_path) as f:
                    same_columns = f.readline().strip() == ",".join(columns)
                if not same_columns:  # written by an older version of this script
                    log_path.replace(log_path.with_name(f"{args.run}-before-{int(learner.steps / 1e6)}M.csv"))
            is_new = not log_path.exists()
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(columns)
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), STAGES[stage]["name"],
                                 *(round(float(v), 5) for v in row.values())])
            versus = f" | same choice as coach {100 * result['coach_match']:.0f}%" if coach_weight else ""
            versus += "".join(f" | vs {who} {w}-{l}" for who, (w, l) in score.items() if w + l)
            print(f"[{STAGES[stage]['name']}] {learner.steps / 1e6:7.1f}M | {row['steps_per_sec'] / 1000:3.0f}k/s"
                  f" | touches/min {s['touches_per_min']:4.1f} ({s['air_touch_pct']:2.0f}% air)"
                  f" | goals/hr {s['goals_per_hour']:4.0f} ({s['air_goal_pct']:2.0f}% air)"
                  f" | air dribble touches/hr {s['air_dribbles_per_hour']:4.0f} | resets/hr {s['resets_per_hour']:4.1f} | speed {s['speed']:4.0f}"
                  f" | entropy {result['entropy']:.2f}{versus}", flush=True)
            if not np.isfinite(result["critic_loss"]):
                raise RuntimeError("Training blew up (NaN). Nothing was saved; restart to go back to the last save.")

            # 4. Save, change stage, keys
            if pick_stage() != stage:
                stage = pick_stage()
                sims.set_stage(stage)
                print(f"=== New stage: {STAGES[stage]['name']} ===", flush=True)
            key = key_pressed()
            if key == "p":
                print("Paused. Press p to carry on.", flush=True)
                while key_pressed() != "p":
                    time.sleep(0.2)
            if key in ("s", "q") or learner.steps - last_save >= SAVE_EVERY or learner.steps >= stop_at:
                path = save(learner, args.run)
                if learner.steps - last_test >= TEST_EVERY or (learner.steps >= stop_at and key != "q"):
                    if test(path, args.run, args.threads) and coach:
                        best = best_version(args.run)
                    last_test = learner.steps
                old_policies.append({k: v.clone() for k, v in learner.average.items()})
                old_policies = old_policies[-20:]
                last_save, score = learner.steps, dict(old=[0, 0], coach=[0, 0])
            if key == "q":
                break
    except KeyboardInterrupt:
        print("Stopping...")
        save(learner, args.run)
    finally:
        sims.close()


if __name__ == "__main__":
    main()
