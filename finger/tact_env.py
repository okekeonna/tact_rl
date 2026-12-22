import gymnasium as gym
import mujoco
import numpy as np

class FingerEnv(gym.Env):
    def __init__(self, easy=True, max_steps=100):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path("finger/finger.xml")
        self.model.dof_damping[:] = 0.002
        self.data = mujoco.MjData(self.model)
        self.easy = easy
        self.max_steps = max_steps

myfinger = FingerEnv()
print(myfinger.model.nq)
print(myfinger.model.nv)
print(myfinger.model.nu)