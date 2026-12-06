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

mean = deliveries.mean(dim=0)
spread = deliveries.std(dim=0)
scaled = (deliveries - mean) / spread

model = torch.nn.Linear(2, 1)  # 2 numbers in, 1 number out: two weights and a bias
loss_fn = torch.nn.MSELoss()  # mean squared error, ready-made
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # hand it every knob the model has

for step in range(200):
    loss = loss_fn(model(scaled), minutes)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Read the knobs in real units: divide by the spread, and fold the means into the bias.
weights = model.weight.detach().flatten() / spread
base = model.bias.item() - (model.weight.detach().flatten() * mean / spread).sum().item()
print(f"Learned: {base:.2f} min + {weights[0].item() * 1000:.2f} min per km + {weights[1].item():.2f} min per pizza")

# A new order: 2000 metres, 3 pizzas. Scale it with the TRAINING mean and spread.
new_delivery = torch.tensor([[2000.0, 3.0]])  # shape (1, 2): a batch of one
with torch.no_grad():  # just predicting: no graph needed
    predicted = model((new_delivery - mean) / spread)
print("prediction has shape", tuple(predicted.shape), "->", round(predicted.item(), 1), "minutes")
