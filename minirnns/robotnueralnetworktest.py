import torch
import torch.nn as nn
import torch.nn.functional as F

class RobotNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.h_layer = nn.Linear(4, 8)
        self.o_layer = nn.Linear(8, 2)

    def forward(self, x):
        output = self.h_layer(x)
        output2 = F.relu(output)
        output2 = self.o_layer(output2)
        return output2

model = RobotNN()
observations = torch.rand(1000, 4)

y1 = 2*observations[:, 0] + observations[:, 1]
y2 = observations[:, 2] * observations[:, 3]

targets = torch.stack([y1, y2], dim=1)
print(targets.shape)

epochs = 1000

criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

for i in range(epochs):
    pred = model(observations)
    loss = criterion(pred, targets)
    optimizer.zero_grad()

    loss.backward()
    optimizer.step()

    if i % 50 == 0:
        print(f"Loss: {loss}")

model.eval()
test = torch.tensor([[0.2, 0.4, 0.5, 0.8]])

with torch.no_grad():
    prediction = model(test)

print(prediction)