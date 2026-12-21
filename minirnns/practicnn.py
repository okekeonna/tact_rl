import torch
import torch.nn as nn
import torch.nn.functional as F

class mynn(nn.Module):
    def __init__(self):
        super().__init__()
        self.h_layer = nn.Linear(4, 8)
        self.o_layer = nn.Linear(8, 2)

    def forward(self, x):
        output = self.h_layer(x)
        r_o = F.relu(output)
        output2 = self.o_layer(r_o)
        return output2

model = mynn()
obs = torch.rand(1000, 4)

y1 = 2*obs[:, 0] + obs[:, 1]
y2 = obs[:, 2] * obs[:, 3]

targets = torch.stack([y1, y2], dim=1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

epochs = 900

for i in range(epochs):
    pred = model(obs)
    loss = criterion(pred, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % 50 == 0:
        print(f"Loss: {loss}")
