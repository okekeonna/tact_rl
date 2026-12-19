import gymnasium as gym

env = gym.make("Pendulum-v1", render_mode="human")
obs, info = env.reset(seed=0)
for t in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"t={t} obs={obs.round(2)} action={action.round(2)} reward={reward:.2f}")
env.close()