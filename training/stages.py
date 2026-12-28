"""
The curriculum. Training moves to the next stage automatically when `until` total steps is reached.

rewards: how much each behaviour is worth (see rewards.py for what each one measures)
starts:  how often each starting situation is used (see states.py)

You can tweak these numbers at any time: stop training, edit, start again. It carries on from
the last checkpoint with the new values.

Careful: the bot will exploit any reward that's easier to get than scoring. (An early version was
paid for every touch, so it learned to tap the ball around and avoid goals. A later one earned 7 goals'
worth a minute just for flying at the ball, and got much worse once the coach was gone.) After a change,
use evaluate.py to check that it still wins more, not just that the numbers it's paid for go up.
"""

STAGES = [
    dict(
        # Learn to drive and hit the ball.
        name="1-basics",
        until=50_000_000,
        rewards=dict(
            touch=30, strong_touch=40, speed_to_ball=4, face_ball=0.5, in_air=0.2,
            ball_to_goal=3, goal=200, concede=200, boost_pickup=10, boost_keep=0.1,
        ),
        starts=dict(kickoff=0.2, random=0.7, shot=0.1),
    ),
    dict(
        # Learn to actually play: score, defend, manage boost, and control the ball in the air.
        name="2-game",
        # Goals have to be worth more than everything else put together, so the rest is only a nudge.
        until=10_000_000_000,
        rewards=dict(
            strong_touch=10, speed_to_ball=0.2,
            ball_to_goal=2, goal=200, concede=200, boost_pickup=10, boost_keep=0.1,
            demo=40, aerial_touch=40, air_dribble=25, flip_reset=40, reset_shot=80, aerial_goal=100,
        ),
        starts=dict(kickoff=0.3, random=0.13, shot=0.07, aerial=0.15, air_dribble=0.15, wall=0.15, dribble=0.05),
    ),
    dict(
        # Mechanics: aerials, air dribbles and flip resets become worth even more. (Not tested yet.)
        name="3-mechy",
        until=100_000_000_000,
        rewards=dict(
            strong_touch=10, speed_to_ball=0.2,
            ball_to_goal=2, goal=300, concede=300, aerial_goal=150, boost_pickup=10,
            boost_keep=0.1, demo=40,
            aerial_touch=60, air_dribble=40, flip_reset=80, reset_shot=120,
        ),
        starts=dict(kickoff=0.3, random=0.1, shot=0.07, aerial=0.18, air_dribble=0.15, wall=0.15, dribble=0.05),
    ),
]


def stage_for(timesteps: int) -> int:
    for i, stage in enumerate(STAGES):
        if timesteps < stage["until"]:
            return i
    return len(STAGES) - 1
