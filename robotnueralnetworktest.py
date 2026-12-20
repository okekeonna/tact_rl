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
observations = torch.rand(10, 4)
print(model(observations))

print(sum(p.numel() for p in model.parameters()))