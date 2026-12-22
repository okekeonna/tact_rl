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
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self.target = np.array([0.05, 0.15])

        self.target = np.array([0.05, 0.15])

    def _tip(self):
        allpos = self.data.site("tip").xpos
        arr = np.array([allpos[0], allpos[2]])
        return arr

    def _obs(self):
        joints = self.data.qpos
        velocities = self.data.qvel / 10
        displacement = self.target - self._tip()
        target = self._tip()

        features = np.concatenate([joints, velocities, displacement, target]).astype(np.float32)

        return features




if __name__ == "__main__":
    myfinger = FingerEnv()
    print(myfinger.model.nq) #joint positions
    print(myfinger.model.nv) #
    print(myfinger.model.nu)

    print("--------------")
    print(myfinger.action_space.sample())

    mujoco.mj_forward(myfinger.model, myfinger.data)
    print(myfinger._tip())

    obs = myfinger._obs()

    print(obs)
    print(obs.shape)
    print(obs.dtype)
    print(myfinger.observation_space.contains(obs))