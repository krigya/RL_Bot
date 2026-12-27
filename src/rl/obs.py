"""
What the bot sees and which buttons it can press.

Used by BOTH the training environment and the real in-game bot. A trained policy only
works with the exact observation layout it was trained on, so changing anything in
build_obs or make_action_table means training again from scratch.
"""

import numpy as np

POS_COEF = 1 / 2300
VEL_COEF = 1 / 2300
ANG_COEF = 1 / 5.5
MAX_FLIP_TIME = 1.25  # seconds after a jump during which a flip is still available
TICK_SKIP = 8  # the policy picks a new action every 8 physics ticks (15 times a second)

CAR_SIZE = 29
OBS_SIZE = 9 + 34 + 8 + CAR_SIZE + 7 + CAR_SIZE + 6

# A car's state as one row of numbers. The rotation is a 3x3 matrix whose columns are the
# car's forward, right and up directions.
CAR_STATE_SIZE = 26
POS, VEL, ANG, ROT = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 18)
FLAGS = slice(18, 25)  # boost, on ground, has flip, flip time left, jumping, flipping, supersonic
DEMO_TIMER = 25

# Boost pads in the order the simulator uses. Reversing it gives the orange point of view.
PAD_LOCATIONS = np.array([
    (0, -4240), (-1792, -4184), (1792, -4184), (-3072, -4096), (3072, -4096),
    (-940, -3308), (940, -3308), (0, -2816), (-3584, -2484), (3584, -2484),
    (-1788, -2300), (1788, -2300), (-2048, -1036), (0, -1024), (2048, -1036),
    (-3584, 0), (-1024, 0), (1024, 0), (3584, 0), (-2048, 1036), (0, 1024),
    (2048, 1036), (-1788, 2300), (1788, 2300), (-3584, 2484), (3584, 2484),
    (0, 2816), (-940, 3308), (940, 3308), (-3072, 4096), (3072, 4096),
    (-1792, 4184), (1792, 4184), (0, 4240),
], dtype=np.float32)


def car_state(pos, vel, ang, rot, boost, on_ground, has_flip, flip_time_left,
              jumping, flipping, supersonic, demo_timer) -> np.ndarray:
    row = np.empty(CAR_STATE_SIZE, dtype=np.float32)
    row[POS], row[VEL], row[ANG], row[ROT] = pos, vel, ang, rot.reshape(9)
    # For a moment after jumping, the wheels still touch the ground. That counts as jumping.
    row[FLAGS] = (boost / 100, on_ground and not jumping, has_flip, flip_time_left / MAX_FLIP_TIME,
                  jumping, flipping, supersonic)
    row[DEMO_TIMER] = max(0.0, demo_timer) / 3
    return row


def make_action_table() -> np.ndarray:
    """90 useful button combos: [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]."""
    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float32)


def _local(vectors: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """World directions -> forward / right / up relative to the car."""
    return (vectors[:, None, :] @ rot)[:, 0]


def _write_car(out: np.ndarray, car: np.ndarray, rot: np.ndarray) -> None:
    alive = car[:, DEMO_TIMER:] <= 0  # an exploded car shows up as nothing but its respawn timer
    out[:, 0:3] = car[:, POS] * POS_COEF
    out[:, 3:6] = rot[:, :, 0]
    out[:, 6:9] = rot[:, :, 2]
    out[:, 9:12] = car[:, VEL] * VEL_COEF
    out[:, 12:15] = car[:, ANG] * ANG_COEF
    out[:, 15:18] = _local(car[:, VEL], rot) * VEL_COEF
    out[:, 18:21] = _local(car[:, ANG], rot) * ANG_COEF
    out[:, 21:28] = car[:, FLAGS]
    out[:, :28] *= alive
    out[:, 28] = car[:, DEMO_TIMER]


def build_obs(ball, pads, me, opp, prev_action, orange) -> np.ndarray:
    """
    Builds the network's input for several cars at once (one per row).

    ball: position, velocity, angular velocity       pads: seconds until each pad is back (0 = ready)
    me, opp: rows from car_state()                   prev_action: the last buttons pressed
    orange: which rows are on the orange team. For those the field is rotated, so the bot
            always thinks it is attacking the +y goal.
    """
    turn = np.where(np.asarray(orange)[:, None], -1, 1).astype(np.float32)
    ball, me, opp = ball.copy(), me.copy(), opp.copy()
    for start in (0, 3, 6):  # flip x and y of every vector
        ball[:, start:start + 2] *= turn
        me[:, start:start + 2] *= turn
        opp[:, start:start + 2] *= turn
    me[:, 9:15] *= turn  # first two rows of the rotation matrix
    opp[:, 9:15] *= turn
    my_rot, opp_rot = me[:, ROT].reshape(-1, 3, 3), opp[:, ROT].reshape(-1, 3, 3)

    out = np.zeros((len(ball), OBS_SIZE), dtype=np.float32)
    out[:, 0:3] = ball[:, 0:3] * POS_COEF
    out[:, 3:6] = ball[:, 3:6] * VEL_COEF
    out[:, 6:9] = ball[:, 6:9] * ANG_COEF
    out[:, 9:43] = 1 / (1 + np.where(turn < 0, pads[:, ::-1], pads))
    out[:, 43:51] = prev_action
    _write_car(out[:, 51:80], me, my_rot)
    to_ball = ball[:, POS] - me[:, POS]
    out[:, 80:83] = _local(to_ball, my_rot) * POS_COEF
    out[:, 83:86] = _local(ball[:, VEL] - me[:, VEL], my_rot) * VEL_COEF
    out[:, 86] = np.sqrt((to_ball * to_ball).sum(1)) * POS_COEF
    _write_car(out[:, 87:116], opp, opp_rot)
    opp_alive = opp[:, DEMO_TIMER:] <= 0
    out[:, 116:119] = _local(opp[:, POS] - me[:, POS], my_rot) * POS_COEF * opp_alive
    out[:, 119:122] = _local(opp[:, VEL] - me[:, VEL], my_rot) * VEL_COEF * opp_alive
    return out
