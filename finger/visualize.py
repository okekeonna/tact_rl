import mujoco
import mujoco.viewer
import time
import os
from tact_env import FingerEnv
from stable_baselines3 import PPO

finger = FingerEnv()
obs, info = finger.reset()
TARGET_PAUSE = 1.0  # seconds to show the new target before the finger moves

def show_target(viewer, seconds=TARGET_PAUSE):
    """Hold the scene still so the new target is visible before the policy acts."""
    end = time.time() + seconds
    while viewer.is_running() and time.time() < end:
        viewer.sync()
        time.sleep(0.02)

policy = PPO.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "run1", "model"))

with mujoco.viewer.launch_passive(finger.model, finger.data) as viewer:
    show_target(viewer)  # pause on the first target too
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
            show_target(viewer)

