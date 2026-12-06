import torch

torch.manual_seed(0)

# One row per delivery: (distance in metres, number of pizzas)
deliveries = torch.tensor([
    [500.0, 1.0],
    [800.0, 2.0],
    [1000.0, 1.0],
    [1300.0, 3.0],
    [1500.0, 1.0],
    [1900.0, 2.0],
    [2200.0, 4.0],
    [2500.0, 1.0],
    [2800.0, 3.0],
    [3000.0, 2.0],
    [3300.0, 5.0],
    [3600.0, 2.0],
])
minutes = torch.tensor([11.7, 12.7, 13.5, 16.0, 16.4, 19.3, 22.9, 21.9, 23.9, 24.7, 31.3, 26.2]).reshape(-1, 1)  # a COLUMN, shape (12, 1), to match the model's output

model = torch.nn.Linear(2, 1)  # 2 numbers in, 1 number out: two weights and a bias
loss_fn = torch.nn.MSELoss()  # mean squared error, ready-made
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # hand it every knob the model has

for step in range(5):
    loss = loss_fn(model(deliveries), minutes)  # raw metres, lesson 1's learning rate
    print(f"step {step}   loss {loss.item():.3g}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
