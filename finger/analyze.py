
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
        break

plt.plot(mytime, mydist, label="Distance from target")
plt.xlabel("Time (s)")
plt.ylabel("Distance to target (mm)")
plt.title("PPO Reaching Performance")
plt.axhline(y=10, color="green", linestyle="--", label="Success Threshold")
plt.legend(); plt.savefig("finger/analyze_finger.png")

#calculate metrics

for i in range(len(mydist)):
    if mydist[i] <= 10:
        print(f"First reach time: {mydist[i]}")
        break

print(f"Minimum error: {min(mydist)}")
print(f"Final error: {mydist[-1]}")

count = 0
for i in range(len(mydist)):
    if mydist[i] <= 10:
        count += 1

print(f"Target occupency: {(count/len(mydist))*100}%")

inbounds = 11

for i in range(len(mydist)):
    if mydist[i] > 10:
        inbounds = 11
        c = i
        while inbounds > 10:
            c += 1
            inbounds = mydist[c]
        

print(f"Settling time: {inbounds}")