import gymnasium as gym
import mujoco
import numpy as np

class FingerEnv(gym.Env):
    def __init__(self, easy=True, max_steps=100):
        super().__init__()
        self.easy = easy
        self.max_steps = max_steps

    