import torch
import torch.nn as nn
import torch.nn.functional as F
# use the songNO USE SUAVE in latent


"""x = torch.tensor(2.0) #tensor holding the inputs
target = torch.tensor(6.0) # the target output
w = torch.tensor(1.0, requires_grad=True) #tensor that holds the weights

learning_rate = 0.125

epochs = 200
for i in range(epochs):
    pred = x * w
    loss = (pred - target)**2 # squared error
    loss.backward()

    if i % 10 == 0:
        print(f"Loss: {loss}, Weight: {w}, Gradient: {w.grad}")

    with torch.no_grad():
        w -= learning_rate * w.grad #updates the new w before the next pass

    w.grad.zero_()
"""


observations = torch.rand(10, 4)
layer = nn.Linear(4, 3)
output = layer(observations)
print(f"Weights: {layer.weight}")
print(f"Biases: {layer.bias}")
print(f"Output shape: {output.shape}")



"""
observations = torch.rand(10, 4)
print(observations.shape)
print(observations.dtype)

first = observations[0]
print(first)


first_feature = observations[:, 0]
print(first_feature)

weight = torch.rand(4, 2)
bias = torch.rand(2)

output = observations @ weight
print("Output with bias")
print(output + bias)
print(output.shape)
"""