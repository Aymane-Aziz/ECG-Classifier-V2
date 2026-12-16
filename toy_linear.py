import torch
from torch import nn

torch.manual_seed(42)

x = torch.linspace(-1, 1, 100).reshape(-1, 1)
y = 3 * x + 1 + 0.1 * torch.randn_like(x)

model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print("Starting loss:", loss_fn(model(x), y).item())

for epoch in range(100):
    y_pred = model(x)
    loss = loss_fn(y_pred, y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Final loss:", loss_fn(model(x), y).item())
print("Weight:", model.weight.item())
print("Bias:", model.bias.item())