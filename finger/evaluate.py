from stable_baselines3.common.env_checker import check_env
from tact_env import FingerEnv

def evaluate(easy=True, episodes=100, seed=1000):
    finger = FingerEnv()
    success = 0
    distances = []
    rewards = []

    for i in range(episodes):
        finger.reset(seed)
        culm_reward = 0

        while not terminated or not truncated:
            action = finger.action_space.sample()
            obs, reward, terminated, truncated, info = finger.step(action)
            culm_reward += reward
        
        distances.append(info["distance"])
        if info["is_success"] == True:
            success += 1
        rewards.append(reward)

    return success, distances, rewards

if __name__ == "__main__":

    s, d, r = evaluate()

    print(f"Success rate: {(s/100)*100}")
    print(f"Mean final distance: {d.sum()/len(d)}")
    print(f"Mean episode reward: {r.sum()/len(r)}")