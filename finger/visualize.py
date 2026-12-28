import mujoco
import mujoco.viewer
import time
from tact_env import FingerEnv
from stable_baselines3 import PPO

finger = FingerEnv()
obs, info = finger.reset()
policy = PPO.load("runs/run1/model")

with mujoco.viewer.launch_passive(finger.model, finger.data) as viewer:
    while viewer.is_running():
        
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = finger.step(action)

        if info["is_success"]:
            with viewer.lock():
                finger.model.site("target").rgba[:] = [0,1,0,0.5] #sets back to green

        time.sleep(0.06)
        viewer.sync()

        if terminated or truncated:
            obs, info = finger.reset()
            with viewer.lock():
                finger.model.site("target").rgba[:] = [1,1,0,0.5] #sets back to yellow
            print("Episode done")

