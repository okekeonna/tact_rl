from stable_baselines3.common.env_checker import check_env
from tact_env import FingerEnv

check_env(FingerEnv(), warn=True)

print("check_env passed")