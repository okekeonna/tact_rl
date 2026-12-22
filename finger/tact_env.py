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
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=np.inf, high=np.inf, shape=(2,), dtype=np.float32)

    def _tip(self):
        allpos = self.data.site("tip").xpos
        arr = np.zeros(2)
        arr = np.append(arr, allpos[0], allpos[2])
        print(arr[1])
        return arr

if __name__ == "__main__":
    myfinger = FingerEnv()
    print(myfinger.model.nq) #joint positions
    print(myfinger.model.nv) #
    print(myfinger.model.nu)

    print("--------------")
    print(myfinger.action_space.sample())
    print(myfinger._tip())