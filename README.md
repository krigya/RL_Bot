# Mechy Bot

A Rocket League 1v1 bot that learned to play in a simulator. It started by copying [Nexto](https://github.com/Rolv-Arild/Necto), a strong public bot, and then got better by playing against itself, Nexto and its own older versions, thousands of matches at a time.

It plays offline matches through [RLBot v5](https://rlbot.org). RLBot starts the game without Easy Anti-Cheat, so the bot can't be used online.

## How good is it?

At 577M training steps it scores **60% of the goals against Nexto** in simulated matches.

Take that with a pinch of salt: it's measured in the same simulator the bot trains in, and both bots use this project's speedflip kickoffs there instead of Nexto's own.

- **Can do:** speedflip kickoffs, fast ground play, challenges, shots and simple aerials.
- **Still learning:** air dribbles. It can sometimes keep the ball going once it's up there, but it can't set one up by itself yet.

## Play against it

> The trained bot isn't in this repo, only the code. You need a `policy.npz`, which training makes for you (see below).

You need Windows, Rocket League and Python 3.12.

1. Download `RLBotServer.exe` from the [RLBot releases](https://github.com/RLBot/core/releases) and put it in this folder. (Made with v5.0.1.)
2. Install the bot's packages:
   ```powershell
   python -m venv venv
   venv\Scripts\python -m pip install -r requirements.txt
   ```
3. Put the trained bot at `C:\Users\<you>\rl_training\policy.npz`.
4. If you use Steam, change `launcher = "Epic"` to `"Steam"` in `rlbot.toml`.
5. Start a match:
   ```powershell
   venv\Scripts\python run.py
   ```

## Train your own

You need an NVIDIA graphics card. An RTX 5070 Ti with a 20-core processor manages about 130,000 steps a second. Everything training makes goes in `C:\Users\<you>\rl_training`, outside the project, because the files are big and change all the time.

**1. Install the training packages** (they need their own environment):

```powershell
python -m venv $HOME\rl_training\venv
& $HOME\rl_training\venv\Scripts\python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu134
& $HOME\rl_training\venv\Scripts\python -m pip install numpy==1.26.4 rlgym==2.0.1 rlgym-rocket-league==2.0.1 rocketsim==2.2.1
```

**2. Get the coach.** Download [`nexto-model.pt`](https://github.com/Rolv-Arild/Necto/tree/master/rlbot-support/Nexto) from the Necto repo. It only opens in older versions of PyTorch, so copy its weights out using a separate environment with `torch==2.8.0` and `numpy`:

```python
import numpy as np, torch
model = torch.jit.load("nexto-model.pt", map_location="cpu")
np.savez("nexto-weights.npz", **{name: w.numpy() for name, w in model.state_dict().items()})
```

Put the result at `C:\Users\<you>\rl_training\nexto\nexto-weights.npz`.

**3. Build the fast simulator** (optional, but about twice as fast). [`training/fastsim/build.py`](training/fastsim/build.py) says what it needs. Without it, training uses a slower Python version.

**4. Start training:**

```powershell
training\train.bat --coach
```

Use `--coach` the first time. After that, plain `training\train.bat` carries on from the last save. While it runs, press **p** to pause, **s** to save and **q** to save and quit.

Every 100M steps the bot plays test matches against Nexto and its own best version. `policy.npz` is only replaced when the new version does better.

To compare versions yourself:

```powershell
& $HOME\rl_training\venv\Scripts\python training\evaluate.py main nexto
```

## How it learned

1. **Copying.** For the first 75M steps it only learns to press what Nexto would press.
2. **Copying and playing.** It earns rewards for goals and useful touches, while the copying fades to a small amount.
3. **Being its own coach.** From 300M steps it copies its own best version a little, so it doesn't forget things but isn't held at Nexto's level.

The settings changed along the way, so a new run won't turn out exactly the same.

### Things that went wrong

- **Paying it to drive at the ball.** That added up to about 7 goals' worth of reward a minute, so it flew at the ball and stopped playing properly.
- **Turning the coaching off.** It went from 43% of the goals against Nexto to 11% within 20M steps.
- **Leaving Nexto as the coach.** It stopped improving for over 150M steps.
- **Adding speedflips without practice.** It got to the ball first, didn't know what to do next, and lost to its old self.

## What's where

| Path | What it does |
|---|---|
| `src/bot.py` | The bot that plays in the real game |
| `src/rl/` | What the bot sees, which buttons it can press, and its kickoffs. Shared by the game and the training |
| `training/train.py` | The trainer |
| `training/stages.py` | Rewards and practice situations: the easiest place to change how it plays |
| `training/rewards.py`, `states.py` | How each reward and practice situation works |
| `training/coach.py` | Nexto, rebuilt to run on a current PyTorch |
| `training/fastsim/` | The fast C++ simulator, and a check that it matches the Python one |
| `src/bot_original.py`, `src/util/` | The RLBot starter bot this project began with |

## Credits and licence

- **[Nexto](https://github.com/Rolv-Arild/Necto)** by Rolv-Arild Braaten and the Necto team, the bot's first coach. Licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **[RocketSim](https://github.com/ZealanL/RocketSim)** by ZealanL, the physics simulator, with [mtheall's Python version](https://github.com/mtheall/RocketSim).
- **[RLGym](https://rlgym.org)**, for the training environment and arena meshes.
- **[RLBot](https://rlbot.org)** and its [Python example](https://github.com/RLBot/python-example).

The code is under the MIT licence (see [LICENSE](LICENSE)). A bot trained with Nexto as its coach learned from Nexto, so if you share one: credit the Necto team, keep it non-commercial and use the same CC BY-NC-SA 4.0 licence.
