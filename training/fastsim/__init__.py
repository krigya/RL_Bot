"""Python side of the fast simulator. See fastsim.cpp."""

import ctypes as C
import importlib.util
import time
from pathlib import Path

import numpy as np

from env import AGENTS
from rewards import METRICS
from rl.obs import OBS_SIZE, PAD_LOCATIONS, make_action_table
from stages import STAGES

# Same order as the structs in fastsim.cpp
WEIGHTS = ("touch", "strong_touch", "speed_to_ball", "face_ball", "in_air", "ball_to_goal", "goal", "concede",
           "aerial_goal", "boost_pickup", "boost_keep", "demo", "aerial_touch", "air_dribble", "flip_reset",
           "reset_shot")
START_SIZE = 55
POOL = 20_000  # starting situations to pick from
REFRESH = 100  # how many of them are replaced after every round


class _Buffers(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ("obs", "final_obs", "rewards", "done", "scorer", "metrics", "actions")]


def load_library(path: Path):
    lib = C.CDLL(str(path))
    lib.fs_create.restype = C.c_void_p
    lib.fs_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_uint64, _Buffers]
    lib.fs_set_weights.argtypes = [C.c_void_p, C.c_void_p]
    lib.fs_set_starts.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
    lib.fs_reset.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    lib.fs_begin.argtypes = lib.fs_wait.argtypes = [C.c_void_p, C.c_int]
    lib.fs_destroy.argtypes = [C.c_void_p]
    lib.fs_sizes.argtypes = [C.c_void_p]
    sizes = np.zeros(4, dtype=np.int32)
    lib.fs_sizes(sizes.ctypes.data)
    expected = [OBS_SIZE, START_SIZE, len(METRICS), len(WEIGHTS)]
    if sizes.tolist() != expected:
        raise RuntimeError(f"fastsim.dll doesn't match the Python code ({sizes.tolist()} vs {expected}). Run build.py.")
    return lib


def start_row(state) -> np.ndarray:
    """A starting situation from states.py as plain numbers."""
    ball = state.ball
    row = [ball.position, ball.linear_velocity, ball.angular_velocity]
    for agent in AGENTS:
        car = state.cars[agent]
        p = car.physics
        row += [p.position, p.linear_velocity, p.angular_velocity, p.rotation_mtx.reshape(9),
                [car.boost_amount, car.on_ground, car.has_jumped, car.has_flipped, car.flip_time]]
    return np.concatenate(row).astype(np.float32)


def make_starts(count: int, starts: dict) -> np.ndarray:
    from rlgym.rocket_league.api import GameState, PhysicsObject
    from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator
    from states import SituationMutator
    teams, situation = FixedTeamSizeMutator(1, 1), SituationMutator(starts)
    rows = np.empty((count, START_SIZE), dtype=np.float32)
    for i in range(count):
        state = GameState()
        state.ball, state.cars = PhysicsObject(), {}
        teams.apply(state, {})
        situation.apply(state, {})
        rows[i] = start_row(state)
    return rows


class FastSimulators:
    """
    Steps many matches in parallel. The matches are split into groups, so that one group can be
    simulated while the GPU picks actions for another: begin(group), then wait(group).
    """

    def __init__(self, library: Path, n_matches: int, threads: int, stage: int, starts: dict | None = None,
                 groups: int = 1, pool: int = POOL):
        self.lib = load_library(library)
        self.n_matches, self.groups = n_matches, groups
        n = 2 * n_matches  # car i is in match i // 2, on team i % 2
        self.obs = np.zeros((n, OBS_SIZE), dtype=np.float32)
        self.final_obs = np.zeros((n, OBS_SIZE), dtype=np.float32)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.done = np.zeros(n, dtype=np.int8)
        self.scorer = np.full(n_matches, -1, dtype=np.int8)
        self.metrics = np.zeros((n_matches, len(METRICS)), dtype=np.float32)
        self.actions = np.zeros(n, dtype=np.int64)
        self.table = make_action_table()
        pads = PAD_LOCATIONS.astype(np.float32).copy()
        buffers = _Buffers(*(getattr(self, name).ctypes.data for name, _ in _Buffers._fields_))
        meshes = Path(importlib.util.find_spec("rlgym.rocket_league.sim").origin).parent / "collision_meshes"
        self.handle = self.lib.fs_create(str(meshes).encode(), n_matches, groups, threads, self.table.ctypes.data,
                                         pads.ctypes.data, time.time_ns() % 2**63, buffers)
        if not self.handle:
            raise RuntimeError("The fast simulator couldn't find all the boost pads")
        self.custom_starts, self.pool, self.next_start = starts, pool, 0
        self.set_stage(stage)
        for i in range(n_matches):
            self.reset(i)

    def set_stage(self, stage: int):
        """Only call this while no group is being simulated."""
        self.start_weights = self.custom_starts or STAGES[stage]["starts"]
        rewards = STAGES[stage]["rewards"]
        unknown = set(rewards) - set(WEIGHTS)
        if unknown:
            raise ValueError(f"The fast simulator doesn't know these rewards: {unknown}")
        weights = np.array([rewards.get(name, 0) for name in WEIGHTS], dtype=np.float32)
        self.lib.fs_set_weights(self.handle, weights.ctypes.data)
        rows = make_starts(self.pool, self.start_weights)
        self.lib.fs_set_starts(self.handle, rows.ctypes.data, 0, self.pool, self.pool)

    def refresh_starts(self):
        """Swaps some starting situations for new ones, so it never sees the same ones for long."""
        count = min(REFRESH, self.pool - self.next_start)
        rows = make_starts(count, self.start_weights)
        self.lib.fs_set_starts(self.handle, rows.ctypes.data, self.next_start, count, self.pool)
        self.next_start = (self.next_start + count) % self.pool

    def reset(self, match: int, start: np.ndarray | None = None):
        self.lib.fs_reset(self.handle, match, None if start is None else start.ctypes.data)

    def begin(self, group: int = 0):
        self.lib.fs_begin(self.handle, group)

    def wait(self, group: int = 0):
        self.lib.fs_wait(self.handle, group)

    def cars(self, group: int) -> slice:
        first, last = (self.n_matches * g // self.groups for g in (group, group + 1))
        return slice(2 * first, 2 * last)

    def step(self, actions: np.ndarray):
        self.actions[:] = actions
        for g in range(self.groups):
            self.begin(g)
        for g in range(self.groups):
            self.wait(g)

    def close(self):
        if self.handle:
            self.lib.fs_destroy(self.handle)
            self.handle = None
