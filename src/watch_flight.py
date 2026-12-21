"""Fly the trained agent for one episode.

uv run src/watch_flight.py              # real time in FlightGear
uv run src/watch_flight.py --no-render  # fast, just prints the results
"""
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from envs import FlightEnv

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
render = "--no-render" not in sys.argv

env = make_vec_env(FlightEnv, n_envs=1, env_kwargs={"_render": render})
env = VecNormalize.load(str(RUNS_DIR / "vecnormalize.pkl"), env)
env.training = False     # keep the scaling from training fixed
env.norm_reward = False  # report real scores

model = PPO.load(RUNS_DIR / "ppo_flight", device="cpu")

obs = env.reset()
altitudes, rolls = [], []
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = env.step(action)
    done = dones[0]
    if not done:  # on the last step the env has already reset itself
        raw = env.get_original_obs()[0]
        rolls.append(np.degrees(raw[0]))
        altitudes.append(raw[6])

episode = infos[0]["episode"]
timed_out = infos[0]["TimeLimit.truncated"]
print(f"Score:              {episode['r']:.1f} (max about 721)")
print(f"Steps flown:        {episode['l']}")
print(f"Result:             {'flew the full time' if timed_out else 'crashed'}")
print(f"Avg altitude error: {np.mean(np.abs(np.array(altitudes) - 3000)):.0f} ft")
print(f"Avg bank angle:     {np.mean(np.abs(rolls)):.1f} deg")
