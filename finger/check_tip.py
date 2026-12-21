import numpy as np
import mujoco

model = mujoco.MjModel.from_xml_path("finger.xml")
data = mujoco.MjData(model)

L1 = 0.05
L2 = 0.043
H = 0.2

def forward_kinematics(theta1, theta2):
    theta1 = np.deg2rad(theta1)
    theta2 = np.deg2rad(theta2)

    x = L1*np.cos(theta1) + L2*np.cos(theta1 + theta2)
    z = H - (L1*np.sin(theta1) + L2*np.sin(theta1 + theta2))

    points = np.array([x, 0, z])
    return points


def simulated_tip(theta1, theta2):
    theta1 = np.deg2rad(theta1)
    theta2 = np.deg2rad(theta2)
    data.qpos[:] = [theta1, theta2] #directly sets the joint positions
    mujoco.mj_forward(model, data) #updates the sim
    return data.site("tip").xpos #returns the tip position now

print("------------ Error Validation: -------")
for a1, a2 in [(0, 0), (30, 45), (45, 0), (0, 60), (60, 75)]:
    calculated = forward_kinematics(a1,a2)
    simulated = simulated_tip(a1, a2)
    print(f"Error with {a1}, {a2}")
    error = np.linalg.norm(simulated - calculated)
    if error < 1e-6:
        print("Not substantial error: ", error)
    else: print("Big error, should check this out: ", error)
    print("---------------------------------------")



