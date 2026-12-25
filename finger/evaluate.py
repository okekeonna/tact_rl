from stable_baselines3.common.env_checker import check_env
from tact_env import FingerEnv
import numpy as np

from stable_baselines3 import PPO

model = PPO.load("runs/run1/model")

def evaluate(easy=True, episodes=100, seed=1000, model=None):
    finger = FingerEnv(easy=easy)
    finger.action_space.seed(seed)
    success = 0
    distances = []
    rewards = []

    for i in range(episodes):
        obs, info = finger.reset(seed=seed+i)
        culm_reward = 0

        terminated = False
        truncated = False

        while not terminated and not truncated:
            if model is None:
                action = finger.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = finger.step(action)
            culm_reward += reward
        
        distances.append(info["distance"])
        if info["is_success"] == True:
            success += 1
        rewards.append(culm_reward)

    #Final metrics
    success = (success/episodes)*100
    distances = np.mean(distances)*1000 #in mm
    rewards = np.mean(rewards)

    return success, distances, rewards

if __name__ == "__main__":

    #Random - Easy
    s, d, r = evaluate()

    print(f"Success rate: {s} %")
    print(f"Mean final distance: {d}")
    print(f"Mean episode reward: {r}")

    print("------------------------")

    #Trained - Easy
    a, b, c = evaluate(model=model)
    
    print(f"Success rate: {a} %")
    print(f"Mean final distance: {b}")
    print(f"Mean episode reward: {c}")

    print("------------------------")

    #Random - full
    a, b, c = evaluate(easy=False)

    print(f"Success rate: {a} %")
    print(f"Mean final distance: {b}")
    print(f"Mean episode reward: {c}")

    print("------------------------")

    #Trained - full
    a, b, c = evaluate(model=model, easy=False)
    
    print(f"Success rate: {a} %")
    print(f"Mean final distance: {b}")
    print(f"Mean episode reward: {c}")

    print("------------------------")

