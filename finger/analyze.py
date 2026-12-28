
import mujoco
import mujoco.viewer
import time
from tact_env import FingerEnv
from stable_baselines3 import PPO
import matplotlib.pyplot as plt


finger = FingerEnv()
obs, info = finger.reset()
policy = PPO.load("runs/run1/model")

mytime = []
mydist = []

for i in range(100):
    action, _ = policy.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = finger.step(action)

    mytime.append(finger.data.time)
    mydist.append(info["distance"]*1000)
    

    if terminated or truncated:
        obs, info = finger.reset()

plt.plot(mytime, mydist, label="Success threshold")
plt.axhline(y=10, color="green", linestyle="")
plt.legend(); plt.savefig("finger/analyze_finger.png")
