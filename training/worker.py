"""Simulator processes. Each one runs many matches at once and talks to the trainer through shared memory."""

import ctypes
import multiprocessing as mp
import random
import signal
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

from env import AGENTS, build_env, observe
from rewards import METRICS
from rl.obs import OBS_SIZE

# Car i in the shared arrays is in match i // 2, on team i % 2 (0 = blue)
RUNNING, TERMINATED, TRUNCATED = 0, 1, 2
FAST_LIBRARY = Path.home() / "rl_training" / "fastsim.dll"


class SharedArrays:
    """Numpy arrays that live in memory visible to every process."""

    def __init__(self, n_matches: int, name: str | None = None):
        n = n_matches * 2
        spec = dict(
            obs=((n, OBS_SIZE), np.float32), final_obs=((n, OBS_SIZE), np.float32),
            actions=((n,), np.int64), rewards=((n,), np.float32), done=((n,), np.int8),
            scorer=((n_matches,), np.int8),  # team that just scored, or -1
            metrics=((n_matches, len(METRICS)), np.float32), stage=((1,), np.int64),
        )
        size = sum(int(np.prod(s)) * np.dtype(t).itemsize + 64 for s, t in spec.values())
        self.shm = SharedMemory(name=name, create=name is None, size=size)
        self.name = self.shm.name
        offset = 0
        for key, (shape, dtype) in spec.items():
            setattr(self, key, np.ndarray(shape, dtype, buffer=self.shm.buf, offset=offset))
            offset += (int(np.prod(shape)) * np.dtype(dtype).itemsize + 63) // 64 * 64


def run_at_full_speed():
    """
    Asks Windows not to slow this process down. After a while Windows treats a long-running
    background program as unimportant, which halves the training speed.
    """
    if sys.platform != "win32":
        return
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    # PROCESS_POWER_THROTTLING_STATE: version 1, take control of speed and timer throttling, both off
    settings = (ctypes.c_ulong * 3)(1, 1 | 4, 0)
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, settings, ctypes.sizeof(settings))


def keep_awake():
    """Stops the PC from going to sleep until this program ends. The screen can still turn off."""
    if sys.platform == "win32":
        ctypes.WinDLL("kernel32").SetThreadExecutionState(ctypes.c_uint(0x80000000 | 0x00000001))


def worker(shm_name, n_matches, first, count, go, done, seed, starts):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    run_at_full_speed()
    random.seed(seed)
    np.random.seed(seed)
    shared = SharedArrays(n_matches, shm_name)
    stage = int(shared.stage[0])
    envs = [build_env(stage, starts) for _ in range(count)]

    my_cars = slice(2 * first, 2 * (first + count))

    for env in envs:
        env.reset()
    shared.obs[my_cars] = observe(envs)
    done.release()

    while True:
        if not go.acquire(timeout=10):
            if not mp.parent_process().is_alive():
                return
            continue
        if shared.stage[0] < 0:
            return
        if shared.stage[0] != stage:
            stage = int(shared.stage[0])
            envs = [build_env(stage, starts) for _ in range(count)]
            for env in envs:
                env.reset()
        finished = []
        for k, env in enumerate(envs):
            i = first + k
            _, rewards, terminated, truncated = env.step(
                {agent: shared.actions[2 * i + t] for t, agent in enumerate(AGENTS)})
            shared.metrics[i] = [env.shared_info[m] for m in METRICS]
            scorer = env.state.scoring_team
            shared.scorer[i] = -1 if scorer is None else scorer
            status = TERMINATED if terminated[AGENTS[0]] else TRUNCATED if truncated[AGENTS[0]] else RUNNING
            for t, agent in enumerate(AGENTS):
                shared.rewards[2 * i + t] = rewards[agent]
                shared.done[2 * i + t] = status
            if status != RUNNING:
                finished.append(k)
        obs = observe(envs)
        if finished:
            shared.final_obs[my_cars] = obs
            for k in finished:
                envs[k].reset()
                obs[2 * k:2 * k + 2] = observe([envs[k]])
        shared.obs[my_cars] = obs
        done.release()


class Simulators:
    """Steps every match in parallel. starts: use these starting situations instead of the stage's."""

    def __init__(self, n_procs: int, matches_per_proc: int, stage: int, starts: dict | None = None):
        run_at_full_speed()
        self.n_matches = n_procs * matches_per_proc
        self.shared = SharedArrays(self.n_matches)
        self.shared.stage[0] = stage
        ctx = mp.get_context("spawn")
        self.stepped = ctx.Semaphore(0)
        self.go = [ctx.Semaphore(0) for _ in range(n_procs)]
        seed = int(time.time()) % 2**31
        self.procs = [
            ctx.Process(target=worker, daemon=True, args=(
                self.shared.name, self.n_matches, p * matches_per_proc, matches_per_proc,
                self.go[p], self.stepped, (seed + 7919 * p) % 2**32, starts))
            for p in range(n_procs)]
        for p in self.procs:
            p.start()
        self.wait()
        for name in ("obs", "final_obs", "rewards", "done", "scorer", "metrics", "actions"):
            setattr(self, name, getattr(self.shared, name))
        self.groups = 1

    # The same interface as FastSimulators in fastsim/, but everything is one group of matches
    def cars(self, group: int) -> slice:
        return slice(0, 2 * self.n_matches)

    def set_stage(self, stage: int):
        self.shared.stage[0] = stage

    def refresh_starts(self):
        pass

    def begin(self, group: int = 0):
        for g in self.go:
            g.release()

    def wait(self, group: int = 0):
        for _ in self.procs:
            while not self.stepped.acquire(timeout=20):
                dead = [p.pid for p in self.procs if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"Simulator process crashed (see the error above): {dead}")

    def step(self, actions: np.ndarray):
        self.actions[:] = actions
        self.begin()
        self.wait()

    def close(self):
        for name in ("obs", "final_obs", "rewards", "done", "scorer", "metrics", "actions"):
            delattr(self, name)
        self.shared.stage[0] = -1
        for g in self.go:
            g.release()
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.shared.shm.close()
        self.shared.shm.unlink()


def make_simulators(n_matches: int, threads: int, stage: int, starts: dict | None = None, groups: int = 1):
    """The fast simulator if it has been built (see fastsim/build.py), otherwise the Python one."""
    if FAST_LIBRARY.exists():
        from fastsim import FastSimulators
        run_at_full_speed()
        return FastSimulators(FAST_LIBRARY, n_matches, threads, stage, starts, groups)
    print("fastsim.dll not found, using the slower simulator. See training/fastsim/build.py.", flush=True)
    return Simulators(threads, max(1, n_matches // threads), stage, starts)
