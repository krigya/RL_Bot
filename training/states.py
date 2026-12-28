"""Starting situations. Practising specific setups is how the bot sees aerials often enough to learn them."""

import math
import random

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league.state_mutators import KickoffMutator


def vec(x, y, z):
    return np.array([x, y, z], dtype=np.float32)


def place_car(car, pos, yaw, speed=0.0, pitch=0.0, roll=0.0, boost=None, vel=None, ground=True):
    phys = car.physics
    phys.position = pos
    phys.euler_angles = vec(pitch, yaw, roll)
    if vel is None:
        vel = vec(math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)) * speed
    phys.linear_velocity = np.asarray(vel, dtype=np.float32)
    phys.angular_velocity = np.zeros(3, dtype=np.float32)
    car.on_ground = ground
    car.boost_amount = random.uniform(0, 100) if boost is None else boost


def place_ball(state, pos, vel, spin=3.0):
    state.ball.position = pos
    state.ball.linear_velocity = np.asarray(vel, dtype=np.float32)
    state.ball.angular_velocity = np.random.uniform(-spin, spin, 3).astype(np.float32)


def yaw_to(src, dst):
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


class SituationMutator(StateMutator):
    def __init__(self, weights: dict):
        self.names = list(weights)
        self.weights = list(weights.values())
        self.kickoff_mutator = KickoffMutator()

    def apply(self, state, shared_info):
        name = random.choices(self.names, self.weights)[0]
        if name in ("kickoff", "varied_kickoff"):
            self.kickoff_mutator.apply(state, shared_info)
            if name == "varied_kickoff":
                # For testing. Without tiny differences, two bots that always press their top choice
                # would play out the same five kickoffs identically, over and over.
                state.ball.position[:2] += np.random.uniform(-3, 3, 2)
                for car in state.cars.values():
                    phys = car.physics
                    phys.position[:2] += np.random.uniform(-15, 15, 2)
                    phys.euler_angles = phys.euler_angles + vec(0, random.uniform(-0.03, 0.03), 0)
            return
        cars = list(state.cars.values())
        attacker = random.choice(cars)
        defender = next((c for c in cars if c is not attacker), None)
        # Every setup below is written for an attacker shooting at +y, then rotated if it's orange.
        getattr(self, name)(state, attacker, defender)
        if attacker.team_num == 1:
            rotate = vec(-1, -1, 1)
            for phys in [state.ball] + [c.physics for c in cars]:
                phys.position = phys.position * rotate
                phys.linear_velocity = phys.linear_velocity * rotate
                phys.angular_velocity = phys.angular_velocity * rotate
            for c in cars:
                pitch, yaw, roll = c.physics.euler_angles
                c.physics.euler_angles = vec(pitch, yaw + math.pi, roll)

    def random(self, state, attacker, defender):
        place_ball(state, vec(random.uniform(-3000, 3000), random.uniform(-4000, 4000),
                              random.choice([93, random.uniform(100, 1700)])),
                   np.random.uniform(-1, 1, 3) * random.uniform(0, 2000))
        for car in (attacker, defender):
            if car is None:
                continue
            if random.random() < 0.7:
                pos = vec(random.uniform(-3400, 3400), random.uniform(-4300, 4300), 17)
                yaw = random.uniform(-math.pi, math.pi)
                if random.random() < 0.5:
                    yaw = yaw_to(pos, state.ball.position) + random.gauss(0, 0.4)
                place_car(car, pos, yaw, speed=random.uniform(0, 2200))
            else:
                pos = vec(random.uniform(-3400, 3400), random.uniform(-4300, 4300), random.uniform(200, 1700))
                place_car(car, pos, random.uniform(-math.pi, math.pi), pitch=random.uniform(-1.4, 1.4),
                          roll=random.uniform(-math.pi, math.pi), ground=False,
                          vel=np.random.uniform(-1, 1, 3) * random.uniform(0, 1800))

    def _put_defender(self, defender, ball_pos):
        if defender is None:
            return
        if random.random() < 0.6:  # back in goal
            pos = vec(random.uniform(-900, 900), random.uniform(4300, 5000), 17)
        else:  # chasing back or challenging
            pos = vec(random.uniform(-3000, 3000), random.uniform(-2500, 4000), 17)
        place_car(defender, pos, yaw_to(pos, ball_pos) + random.gauss(0, 0.5), speed=random.uniform(0, 1500))

    def shot(self, state, attacker, defender):
        """Ball flying at the goal with a defender who has to save it."""
        ball = vec(random.uniform(-2500, 2500), random.uniform(0, 3000), random.uniform(93, 900))
        target = vec(random.uniform(-800, 800), 5120, random.uniform(100, 600))
        direction = (target - ball) / np.linalg.norm(target - ball)
        place_ball(state, ball, direction * random.uniform(1200, 3500) + vec(0, 0, random.uniform(0, 500)))
        self._put_defender(defender, ball)
        pos = vec(ball[0] + random.uniform(-600, 600), ball[1] - random.uniform(500, 1800), 17)
        place_car(attacker, pos, yaw_to(pos, ball), speed=random.uniform(500, 2000))

    def aerial(self, state, attacker, defender):
        """Ball up high, attacker below it with boost. Half the time already flying at it."""
        ball = vec(random.uniform(-2500, 2500), random.uniform(-1500, 3500), random.uniform(600, 1700))
        ball_vel = vec(random.uniform(-500, 500), random.uniform(-300, 1200), random.uniform(-200, 700))
        place_ball(state, ball, ball_vel)
        boost = random.uniform(40, 100)
        if random.random() < 0.5:
            pos = vec(ball[0] + random.uniform(-500, 500), ball[1] - random.uniform(700, 2200), 17)
            place_car(attacker, pos, yaw_to(pos, ball) + random.gauss(0, 0.15),
                      speed=random.uniform(600, 1900), boost=boost)
        else:
            gap = random.uniform(250, 900)
            pos = vec(ball[0] + random.uniform(-150, 150), ball[1] - gap,
                      max(150, ball[2] - random.uniform(100, 450)))
            d = ball - pos
            pitch = math.atan2(d[2], math.hypot(d[0], d[1])) + random.gauss(0, 0.2)
            place_car(attacker, pos, yaw_to(pos, ball), pitch=pitch,
                      roll=random.choice([0, math.pi, random.uniform(-math.pi, math.pi)]),
                      vel=ball_vel + d / np.linalg.norm(d) * random.uniform(300, 900),
                      boost=boost, ground=False)
            # Flip already used about half the time, so a reset off the ball is worth something
            if random.random() < 0.5:
                attacker.has_jumped = attacker.has_flipped = True
                attacker.flip_time = 1.0
        self._put_defender(defender, ball)

    def air_dribble(self, state, attacker, defender):
        """Already flying right behind the ball at about the same speed, so a second touch is within reach."""
        ball = vec(random.uniform(-2200, 2200), random.uniform(-2500, 2000), random.uniform(500, 1300))
        ball_vel = vec(random.uniform(-200, 200), random.uniform(400, 1300), random.uniform(0, 550))
        place_ball(state, ball, ball_vel, spin=1)
        pos = ball + vec(random.uniform(-40, 40), -random.uniform(165, 240), -random.uniform(30, 110))
        d = ball - pos
        place_car(attacker, pos, yaw_to(pos, ball) + random.gauss(0, 0.1), pitch=random.uniform(0.3, 1.0),
                  roll=random.choice([0, random.uniform(-math.pi, math.pi)]),
                  vel=ball_vel + d / np.linalg.norm(d) * random.uniform(0, 250),
                  boost=random.uniform(40, 100), ground=False)
        if random.random() < 0.5:
            attacker.has_jumped = attacker.has_flipped = True
            attacker.flip_time = 1.0
        self._put_defender(defender, ball)

    def wall(self, state, attacker, defender):
        """Ball rolling up the side wall with the attacker behind it: air dribble setup."""
        side = random.choice([-1, 1])
        ball = vec(side * random.uniform(2600, 3500), random.uniform(-2500, 1500), 95)
        place_ball(state, ball, vec(side * random.uniform(900, 1700), random.uniform(200, 1100), 0), spin=1)
        pos = vec(ball[0] - side * random.uniform(400, 900), ball[1] - random.uniform(100, 500), 17)
        place_car(attacker, pos, yaw_to(pos, ball), speed=random.uniform(1000, 1700),
                  boost=random.uniform(50, 100))
        self._put_defender(defender, ball)

    def dribble(self, state, attacker, defender):
        """Ball sitting on the attacker's roof."""
        pos = vec(random.uniform(-2000, 2000), random.uniform(-3000, 1500), 17)
        yaw = math.pi / 2 + random.gauss(0, 0.3)
        speed = random.uniform(500, 1400)
        place_car(attacker, pos, yaw, speed=speed, boost=random.uniform(20, 100))
        place_ball(state, pos + vec(random.uniform(-20, 20), random.uniform(-10, 40), 135),
                   attacker.physics.linear_velocity, spin=0.5)
        self._put_defender(defender, state.ball.position)
