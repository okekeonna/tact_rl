import torch, torch.nn as nn
import matplotlib.pyplot as plt

x = torch.linspace(-3, 3, 200).unsqueeze(1)
y = torch.sin(x)

model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for step in range(2000):
    loss = loss_fn(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(step, round(loss.item(), 5))

plt.plot(x, y, label="sin(x)")
plt.plot(x, model(x).detach(), label="network")
plt.legend(); plt.savefig("minirnns/tiny_net.png")