from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from envs import TargetEnv

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
RUNS_DIR.mkdir(exist_ok=True)

# 8 planes at once, no graphics. VecNormalize scales observations and rewards.
env = VecNormalize(make_vec_env(TargetEnv, n_envs=8))

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
model.learn(total_timesteps=1_000_000)

# Both files are needed to use the trained agent later
model.save(RUNS_DIR / "ppo_target")
env.save(str(RUNS_DIR / "vecnormalize_target.pkl"))
