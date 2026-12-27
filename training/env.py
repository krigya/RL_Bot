"""The simulated 1v1 match the bot trains in."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import RocketSim as rsim
from rlgym.api import ActionParser, ObsBuilder, RLGym
from rlgym.rocket_league.done_conditions import (
    AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition)
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence

from rl.obs import MAX_FLIP_TIME, OBS_SIZE, TICK_SKIP, build_obs, car_state, make_action_table
from rewards import BotReward
from stages import STAGES
from states import SituationMutator

AGENTS = ("blue-0", "orange-0")


def sim_car_state(car) -> np.ndarray:
    p = car.physics
    return car_state(
        p.position, p.linear_velocity, p.angular_velocity, p.rotation_mtx,
        boost=car.boost_amount, on_ground=car.on_ground, has_flip=car.has_flip,
        flip_time_left=max(0.0, MAX_FLIP_TIME - car.air_time_since_jump) if car.has_flip else 0.0,
        jumping=car.is_jumping, flipping=car.is_flipping, supersonic=car.is_supersonic,
        demo_timer=car.demo_respawn_timer)


class FastEngine(RocketSimEngine):
    """
    Same as RLGym's simulator, but takes one set of controls per car and holds it for TICK_SKIP
    ticks. Like in the real game, new controls only take effect one tick after they're chosen.
    """

    def step(self, actions, shared_info):
        self._arena.step(1)
        for agent, (throttle, steer, pitch, yaw, roll, jump, boost, handbrake) in actions.items():
            c = rsim.CarControls()
            c.throttle, c.steer, c.pitch, c.yaw, c.roll = throttle, steer, pitch, yaw, roll
            c.jump, c.boost, c.handbrake = bool(jump), bool(boost), bool(handbrake)
            self._cars[agent].set_controls(c)
        self._arena.step(TICK_SKIP - 1)
        self._tick_count += TICK_SKIP
        return self._get_state()


class BotActions(ActionParser):
    """Turns the policy's choice (0-89) into controls, and remembers them for the next observation."""

    def __init__(self):
        self.table = make_action_table()
        self.rows = [tuple(row) for row in self.table.tolist()]
        self.last = np.zeros((2, 8), dtype=np.float32)

    def get_action_space(self, agent):
        return "discrete", len(self.table)

    def reset(self, agents, initial_state, shared_info):
        self.last[:] = 0

    def parse_actions(self, actions, state, shared_info):
        out = {}
        for i, agent in enumerate(AGENTS):
            choice = int(actions[agent])
            self.last[i] = self.table[choice]
            out[agent] = self.rows[choice]
        return out


class NoObs(ObsBuilder):
    """Observations are built for many matches at once by observe(), which is much faster."""

    def get_obs_space(self, agent):
        return "real", OBS_SIZE

    def reset(self, agents, initial_state, shared_info):
        pass

    def build_obs(self, agents, state, shared_info):
        return {}


def observe(envs) -> np.ndarray:
    """What every car in these matches sees. Rows: match 0 blue, match 0 orange, match 1 blue, ..."""
    n = len(envs)
    ball, pads = np.empty((n, 9), dtype=np.float32), np.empty((n, 34), dtype=np.float32)
    cars = np.empty((n, 2, 26), dtype=np.float32)
    prev = np.empty((n, 2, 8), dtype=np.float32)
    for i, env in enumerate(envs):
        state = env.state
        b = state.ball
        ball[i, 0:3], ball[i, 3:6], ball[i, 6:9] = b.position, b.linear_velocity, b.angular_velocity
        pads[i] = state.boost_pad_timers
        cars[i, 0], cars[i, 1] = sim_car_state(state.cars["blue-0"]), sim_car_state(state.cars["orange-0"])
        prev[i] = env.action_parser.last
    return build_obs(ball.repeat(2, 0), pads.repeat(2, 0), cars.reshape(-1, 26),
                     cars[:, ::-1].reshape(-1, 26), prev.reshape(-1, 8), np.arange(2 * n) % 2 == 1)


def build_env(stage: int = 0, starts: dict | None = None) -> RLGym:
    config = STAGES[stage]
    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            SituationMutator(starts or config["starts"]),
        ),
        obs_builder=NoObs(),
        action_parser=BotActions(),
        reward_fn=BotReward(config["rewards"]),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=12), TimeoutCondition(timeout_seconds=90)),
        transition_engine=FastEngine(),
    )
