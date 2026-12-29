import time
from tact_env import FingerEnv
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import numpy as np

finger = FingerEnv()
obs, info = finger.reset(seed=200)
policy = PPO.load("runs/run1/model")

mytime = []
mydist = []
jvelocity = []
jvelocity2 = []
motortorque = []
motortorque2 = []

previous_action = np.zeros(2)
alpha = 0.2

for i in range(100):
    action, _ = policy.predict(obs, deterministic=True)
    smoothed_action = alpha * action + (1 - alpha) * previous_action

    obs, reward, terminated, truncated, info = finger.step(smoothed_action)

    mytime.append(finger.data.time)
    jvelocity.append(finger.data.qvel[0])
    motortorque.append(finger.data.ctrl[0])
    jvelocity2.append(finger.data.qvel[1])
    motortorque2.append(finger.data.ctrl[1])
    mydist.append(info["distance"]*1000)

    previous_action = smoothed_action

    if terminated or truncated:
        break

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 10))
ax[0].plot(mytime, mydist, label="Fingertip Error")
ax[0].set_ylabel("Distance to target (mm)")
ax[0].set_title("Fingertip error")
ax[0].axhline(y=10, color="green", linestyle="--", label="Success Threshold")


ax[1].plot(mytime, jvelocity, label="Joint velocity 1")
ax[1].plot(mytime, jvelocity2, label="Joint velocity 2")
ax[1].set_ylabel("rad/s")
ax[1].legend()
ax[1].set_title("Joint velocities")

ax[2].plot(mytime, motortorque, label="Motor torque")
ax[2].plot(mytime, motortorque2, label="Motor torque 2")
ax[2].set_xlabel("Time (s)")
ax[2].set_ylabel("N·m")
ax[2].legend()
ax[2].set_title("Motor Torque")
fig.tight_layout()
plt.legend(); plt.savefig(f"finger/analyze_finger_{alpha}.png")

#calculate metrics
frt = 0
for i in range(len(mydist)):
    if mydist[i] <= 10:
        frt = mytime[i]
        print(f"First reach time: {frt}")
        break

if frt == 0:
    print("Never reached goal")

print(f"Minimum error: {min(mydist)}")
print(f"Final error: {mydist[-1]}")

count = 0
for i in range(len(mydist)):
    if mydist[i] <= 10:
        count += 1

print(f"Target occupency: {(count/len(mydist))*100}%")

inbounds = mytime[0]


if mydist[-1] > 10:
    print(f"Never settled")
else:
    for i in range(len(mydist) - 1, -1, -1):
        if mydist[i] > 10:
            inbounds = mytime[i+1]
            break

    print(f"Settling time: {inbounds}")