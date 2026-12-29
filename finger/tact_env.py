import gymnasium as gym
import mujoco
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))

class FingerEnv(gym.Env):
    def __init__(self, easy=True, max_steps=100):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "finger.xml"))
        self.model.dof_damping[:] = 0.002 # for some reason. adds friction maybe?
        self.data = mujoco.MjData(self.model) #loads the data
        self.easy = easy
        self.max_steps = max_steps
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self.target = np.array([0.05, 0.15]) #the target x and z positions
        self.steps = 0

        self.L1 = self.model.body("link2").pos[0]
        self.L2 = self.model.site("tip").pos[0]
        self.H = self.model.body("link1").pos[2]

    def _tip(self): # returns the tip position
        allpos = self.data.site("tip").xpos
        arr = np.array([allpos[0], allpos[2]])
        return arr

    def _obs(self): #returns the normalized observations, joint, velcoity, displacement, target
        joints = self.data.qpos
        velocities = self.data.qvel / 10
        displacement = (self.target - self._tip()) / (self.L1 + self.L2)
        target = (self.target - np.array([0, self.H])) / (self.L1 + self.L2)

        features = np.concatenate([joints, velocities, displacement, target]).astype(np.float32)

        return features

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        starting = self.np_random.uniform(0.3, 1.2, size=2) #makes a random joint position within paramters
        self.data.qpos[:] = starting

        #finds the new random targets
        if self.easy:
            newtarget = self.np_random.uniform(0.5, 1.0, size=2)
        else:
            newtarget = self.np_random.uniform(0.1, 1.45, size=2)

        self.target = self.forward_kinematics(newtarget[0], newtarget[1])
        self.model.site("target").pos[:] = [self.target[0], 0, self.target[1]]
        
        mujoco.mj_forward(self.model, self.data) #steps forward?
        self.steps = 0

        return self._obs(), {} #returns the observations

    def forward_kinematics(self, theta1, theta2):
        x = self.L1*np.cos(theta1) + self.L2*np.cos(theta1 + theta2)
        z = self.H - (self.L1*np.sin(theta1) + self.L2*np.sin(theta1 + theta2))

        points = np.array([x, z])
        return points

    def step(self, action):
        newaction = np.clip(action, -1, 1)
        scaled_action = newaction*0.05

        self.data.ctrl[:] = scaled_action

        #advance simulation
        mujoco.mj_step(self.model, self.data, nstep=10)
        mujoco.mj_forward(self.model, self.data)

        self.steps += 1

        # calculate euclidean distance
        observations = self._obs()
        distance = np.linalg.norm(self.target-self._tip())

        r = -(distance/(self.L1+self.L2)) - (0.01*(np.square(newaction).sum()))

        if distance <= 0.01: 
            r += 1

        terminated = False
        truncated = False

        if self.steps >= self.max_steps:
            truncated = True

        distance = float(distance)

        info = {
            "distance": distance,
            "is_success": bool(distance <= 0.01),
        }

        return observations, float(r), terminated, truncated, info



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

    print("-----------------------------------")

    for i in range(3):
        obs, info = myfinger.reset()
        print("Starting angles: ", myfinger.data.qpos)
        print("Tip: ", myfinger._tip())
        print("Target: ", myfinger.target)
        print("Steps: ", myfinger.steps)
        print("-------------------------")

    myfinger.reset()

    for i in range(100):
        action = myfinger.action_space.sample()
        obs, reward, terminated, truncated, info = myfinger.step(action)

        print("Step:", i + 1)
        print("Reward:", reward)
        print("Info:", info)

    print(f"Time: {myfinger.data.time}")
    print(f"Truncated: {truncated}")
    print(f"Terminated:  {terminated}")