"""Fly the trained agent to random targets.

uv run src/watch_target.py              # 3 flights, real time in FlightGear
uv run src/watch_target.py --no-render  # 50 flights, fast, just prints the results
"""
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from envs import TargetEnv

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
render = "--no-render" not in sys.argv
flights = 3 if render else 50

env = make_vec_env(TargetEnv, n_envs=1, seed=1000, env_kwargs={"_render": render})
env = VecNormalize.load(str(RUNS_DIR / "vecnormalize_target.pkl"), env)
env.training = False     # keep the scaling from training fixed
env.norm_reward = False  # report real scores

model = PPO.load(RUNS_DIR / "ppo_target", device="cpu")

arrived = crashed = 0
obs = env.reset()
for flight in range(flights):
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        done = dones[0]

    info = infos[0]
    arrived += info["is_success"]
    crashed += info["crashed"]
    result = "arrived" if info["is_success"] else "crashed" if info["crashed"] else "ran out of time"
    print(f"Flight {flight + 1}: {result}, score {info['episode']['r']:.1f}, {info['episode']['l'] / 12:.0f} s")

print(f"\nArrived {arrived}/{flights}, crashed {crashed}/{flights}")
