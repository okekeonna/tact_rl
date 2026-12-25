from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from tact_env import FingerEnv
from stable_baselines3.common.logger import configure

#shared PPO actor critic model

if __name__ == "__main__":
    my_env = make_vec_env(
                FingerEnv,
                n_envs=8,
                seed=0,
                env_kwargs={"easy": True},
    )

    myfingermodel = PPO("MlpPolicy", my_env, seed=0, device="cpu", verbose=1)

    myfingermodel.set_logger(
        configure("runs/run1", ["stdout", "csv"])
    )

    myfingermodel.learn(total_timesteps=200_000)
    myfingermodel.save("runs/run1/model")