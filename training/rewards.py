"""Scores each car after every action. The weights are in stages.py."""

import math

import numpy as np
from rlgym.api import RewardFunction

GOAL_Y = 5120
TOUCH_COOLDOWN = 15  # steps (1 second) without a touch before the next one pays "touch" again
AIR_TOUCH_GAP, MOST_AIR_TOUCHES = 4, 8  # "air_dribble" pays at most every 4 steps, 8 times per flight
METRICS = ("touches", "aerial_touches", "touch_height", "flip_resets", "goals",
           "aerial_goals", "demos", "speed", "in_air", "boost", "air_dribbles")


class _Memory:
    """What we remember about a car between steps."""

    __slots__ = ("boost", "demoed", "had_flip", "air_touches", "has_reset",
                 "since_touch", "air_wait", "air_paid")

    def __init__(self, car):
        self.boost = car.boost_amount
        self.demoed = car.is_demoed
        self.had_flip = car.has_flip
        self.air_touches = 0  # touches since the car last left a surface
        self.has_reset = False  # got a flip reset and hasn't landed since
        self.since_touch = TOUCH_COOLDOWN
        self.air_wait = self.air_paid = 0  # steps until air_dribble can pay again, times it paid this flight


class BotReward(RewardFunction):
    def __init__(self, weights: dict):
        self.w = {name: 0.0 for name in (
            "touch", "strong_touch", "speed_to_ball", "face_ball", "in_air", "ball_to_goal",
            "goal", "concede", "aerial_goal", "boost_pickup", "boost_keep", "demo",
            "aerial_touch", "air_dribble", "flip_reset", "reset_shot")}
        unknown = set(weights) - set(self.w)
        if unknown:
            raise ValueError(f"Unknown rewards in stages.py: {unknown}")
        self.w.update(weights)

    def reset(self, agents, initial_state, shared_info):
        self.mem = {a: _Memory(initial_state.cars[a]) for a in agents}
        self.ball_vel = initial_state.ball.linear_velocity
        self.last_touch = None  # (agent, touched it in the air)
        for m in METRICS:
            shared_info[m] = 0.0

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        w = self.w
        stats = dict.fromkeys(METRICS, 0.0)
        ball_pos, ball_vel = state.ball.position, state.ball.linear_velocity
        bx, by, bz = ball_pos.tolist()
        vx, vy, vz = ball_vel.tolist()
        hit = float(np.linalg.norm(ball_vel - self.ball_vel))

        # Progress of the ball towards the orange goal minus towards the blue goal
        progress = 0.0
        for sign in (1, -1):
            dx, dy, dz = -bx, sign * GOAL_Y - by, 320 - bz
            progress += sign * (vx * dx + vy * dy + vz * dz) / math.sqrt(dx * dx + dy * dy + dz * dz + 1)
        progress /= 6000

        scorer = state.scoring_team
        rewards = {}
        for agent in agents:
            car, mem = state.cars[agent], self.mem[agent]
            side = 1 if car.team_num == 0 else -1
            r = w["ball_to_goal"] * progress * side

            if car.is_demoed:
                if not mem.demoed:
                    r -= w["demo"]
                    stats["demos"] += 1
                    for other in agents:
                        if state.cars[other].team_num != car.team_num:
                            rewards[other] = rewards.get(other, 0.0) + w["demo"]
                mem.air_touches, mem.has_reset, mem.air_wait, mem.air_paid = 0, False, 0, 0
            else:
                phys = car.physics
                px, py, pz = phys.position.tolist()
                cx, cy, cz = phys.linear_velocity.tolist()
                dx, dy, dz = bx - px, by - py, bz - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                r += w["speed_to_ball"] * max(0.0, (cx * dx + cy * dy + cz * dz) / dist / 2300)
                fx, fy, fz = phys.rotation_mtx[:, 0].tolist()
                r += w["face_ball"] * (fx * dx + fy * dy + fz * dz) / dist
                r += w["boost_keep"] * math.sqrt(car.boost_amount / 100)

                # On a wall or the ceiling counts as "on ground": all wheels are touching.
                airborne = not car.on_ground
                if airborne:
                    r += w["in_air"]
                    stats["in_air"] += 1
                stats["speed"] += math.sqrt(cx * cx + cy * cy + cz * cz)
                stats["boost"] += car.boost_amount

                if not mem.demoed and car.boost_amount > mem.boost:
                    r += w["boost_pickup"] * (math.sqrt(car.boost_amount / 100) - math.sqrt(mem.boost / 100))

                touched = car.ball_touches > 0
                mem.since_touch += 1
                mem.air_wait = max(0, mem.air_wait - 1)
                in_open_air = pz > 300 and abs(px) < 3900 and abs(py) < 4950 and pz < 1900

                # Flip reset: the flip comes back while up in the air because the wheels hit the ball.
                # With the wheels on the ball the simulator reports the car as "on ground".
                got_reset = (car.has_flip and not mem.had_flip and in_open_air and dist < 220)
                if got_reset:
                    r += w["flip_reset"]
                    stats["flip_resets"] += 1
                    mem.has_reset = True

                if touched:
                    stats["touches"] += 1
                    stats["touch_height"] += bz
                    if mem.since_touch >= TOUCH_COOLDOWN:
                        r += w["touch"]
                    mem.since_touch = 0
                    strength = min(1.0, max(0.0, (hit - 500) / 2300))
                    r += w["strong_touch"] * strength
                    in_air_touch = in_open_air and (airborne or got_reset) and bz > 350
                    if in_air_touch:
                        height = min(1.0, (bz - 250) / 1200)
                        # Only touches that move the ball the right way count, so bouncing
                        # pointlessly under the ball isn't worth farming.
                        useful = max(0.0, side * (vy - float(self.ball_vel[1])) / 1500)
                        useful = 0.15 + 0.85 * min(1.0, useful)
                        r += w["aerial_touch"] * height * useful
                        stats["aerial_touches"] += 1
                        # Keeping the ball up there. Soft touches count just as much as hard ones, but
                        # it has to be going the right way.
                        if mem.air_wait == 0 and mem.air_paid < MOST_AIR_TOUCHES:
                            if mem.air_touches:
                                r += w["air_dribble"] * (0.3 + 0.7 * min(1.0, max(0.0, side * vy / 1000)))
                                stats["air_dribbles"] += 1
                                mem.air_paid += 1
                            mem.air_wait = AIR_TOUCH_GAP
                        mem.air_touches += 1
                        if mem.has_reset and car.is_flipping:
                            r += w["reset_shot"] * strength
                            mem.has_reset = False
                    self.last_touch = (agent, in_air_touch)

                if not airborne and not (in_open_air and dist < 220):
                    mem.air_touches, mem.has_reset, mem.air_wait, mem.air_paid = 0, False, 0, 0
                mem.had_flip = car.has_flip

            mem.boost, mem.demoed = car.boost_amount, car.is_demoed

            if scorer is not None:
                if scorer == car.team_num:
                    r += w["goal"] * (0.7 + 0.3 * min(1.0, abs(vy) / 4000))
                    if self.last_touch == (agent, True):
                        r += w["aerial_goal"]
                        stats["aerial_goals"] += 1
                else:
                    r -= w["concede"]
            rewards[agent] = rewards.get(agent, 0.0) + r

        if scorer is not None:
            stats["goals"] += 1
        shared_info.update(stats)
        self.ball_vel = ball_vel
        # Keep rewards in a small range so the critic is easy to train
        return {a: r / 100 for a, r in rewards.items()}
