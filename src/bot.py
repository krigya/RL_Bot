import os
from pathlib import Path
from typing import override

import numpy as np
from rlbot.flat import AirState, ControllerState, GamePacket, MatchPhase, PlayerInfo
from rlbot.managers import Bot

from rl.kickoff import Kickoffs
from rl.obs import CAR_STATE_SIZE, MAX_FLIP_TIME, PAD_LOCATIONS, TICK_SKIP, build_obs, car_state
from rl.policy import Policy

# The best trained brain so far. training/train.py updates this file when a newer one beats it.
POLICY_PATH = Path(os.environ.get("RL_POLICY", Path.home() / "rl_training" / "policy.npz"))

NO_INPUT = np.zeros(8, dtype=np.float32)


def vec(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=np.float32)


def rotation_matrix(r) -> np.ndarray:
    """Columns are the car's forward, right and up directions."""
    cp, sp = np.cos(r.pitch), np.sin(r.pitch)
    cy, sy = np.cos(r.yaw), np.sin(r.yaw)
    cr, sr = np.cos(r.roll), np.sin(r.roll)
    return np.array([
        [cp * cy, cy * sp * sr - cr * sy, -cr * cy * sp - sr * sy],
        [cp * sy, sy * sp * sr + cr * cy, -cr * sy * sp + sr * cy],
        [sp, -cp * sr, cp * cr],
    ], dtype=np.float32)


def real_car_state(car: PlayerInfo) -> np.ndarray:
    """Describes a real car in exactly the same way the simulator does (see training/env.py)."""
    on_ground = car.air_state == AirState.OnGround
    jumping = car.air_state == AirState.Jumping
    jumped = car.has_jumped and not on_ground and not jumping  # the flip timer starts after the jump
    has_flip = not (car.has_dodged or car.has_double_jumped or (jumped and car.dodge_timeout <= 0))
    flip_time_left = 0.0
    if has_flip:
        flip_time_left = min(car.dodge_timeout, MAX_FLIP_TIME) if jumped else MAX_FLIP_TIME
    p = car.physics
    return car_state(
        vec(p.location), vec(p.velocity), vec(p.angular_velocity), rotation_matrix(p.rotation),
        boost=car.boost, on_ground=on_ground, has_flip=has_flip, flip_time_left=flip_time_left,
        jumping=jumping, flipping=car.has_dodged and car.dodge_elapsed < 0.65,
        supersonic=car.is_supersonic, demo_timer=car.demolished_timeout)


class MyBot(Bot):
    @override
    def initialize(self):
        if not POLICY_PATH.exists():
            raise FileNotFoundError(f"No trained bot at {POLICY_PATH}. Run training/train.bat first.")
        self.policy = Policy(POLICY_PATH)
        self.logger.info("Loaded a bot trained for %.0fM steps", self.policy.timesteps / 1e6)
        self.kickoffs = Kickoffs(1)
        self.controls = NO_INPUT
        self.last_action_frame = -TICK_SKIP

        # The game may list boost pads in a different order to the simulator
        self.pad_order, self.pad_cooldown = [], []
        for pad in self.field_info.boost_pads:
            distance = np.hypot(*(PAD_LOCATIONS - [pad.location.x, pad.location.y]).T)
            self.pad_order.append(int(distance.argmin()))
            self.pad_cooldown.append(10.0 if pad.is_full_boost else 4.0)

    def observe(self, packet: GamePacket) -> np.ndarray:
        me = packet.players[self.index]
        opponents = [p for p in packet.players if p.team != me.team]
        ball = packet.balls[0].physics
        # Trained for 1v1, so in bigger matches it only watches the opponent closest to the ball
        opponents.sort(key=lambda p: np.linalg.norm(vec(p.physics.location) - vec(ball.location)))

        cooldowns = np.zeros(len(PAD_LOCATIONS), dtype=np.float32)
        for slot, total, pad in zip(self.pad_order, self.pad_cooldown, packet.boost_pads):
            cooldowns[slot] = 0.0 if pad.is_active else max(0.0, total - pad.timer)

        nobody = np.zeros(CAR_STATE_SIZE, dtype=np.float32)
        nobody[-1] = 1  # no opponent looks the same as one that's waiting to respawn
        return build_obs(
            np.concatenate([vec(ball.location), vec(ball.velocity), vec(ball.angular_velocity)])[None],
            cooldowns[None], real_car_state(me)[None],
            (real_car_state(opponents[0]) if opponents else nobody)[None],
            self.controls[None], orange=[me.team == 1],
        )[0]

    def decide(self, obs: np.ndarray) -> np.ndarray:
        choice = np.array([self.policy.choose(obs)])
        self.kickoffs.drive(obs[None], choice)  # speedflips at kickoff
        return self.policy.actions[choice[0]]

    @override
    def get_output(self, packet: GamePacket) -> ControllerState:
        playing = packet.match_info.match_phase in (MatchPhase.Active, MatchPhase.Kickoff)
        if not playing or not packet.balls:
            self.controls = NO_INPUT
            self.last_action_frame = -TICK_SKIP
            return ControllerState()

        frame = packet.match_info.frame_num
        if not 0 <= frame - self.last_action_frame < TICK_SKIP:
            self.controls = self.decide(self.observe(packet))
            self.last_action_frame = frame

        throttle, steer, pitch, yaw, roll, jump, boost, handbrake = self.controls.tolist()
        return ControllerState(throttle, steer, pitch, yaw, roll, bool(jump), bool(boost), bool(handbrake))


if __name__ == "__main__":
    # Having the agent id here allows for easier development,
    # as otherwise the RLBOT_AGENT_ID environment variable must be set.
    MyBot("rl_gym/mechy_bot").run()
