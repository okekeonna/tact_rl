import mujoco
import mujoco.viewer
import time
from tact_env import FingerEnv
from stable_baselines3 import PPO

finger = FingerEnv()
finger.reset()

with mujoco.viewer.launch_passive(finger.model, finger.data) as viewer:
    while viewer.is_running():
        
        action = finger.action_space.sample()
        obs, reward, terminated, truncated, info = finger.step(action)

        time.sleep(0.02)
        viewer.sync()

        if terminated or truncated:
            finger.reset()

