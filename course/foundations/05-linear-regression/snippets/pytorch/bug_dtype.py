import torch

model = torch.nn.Linear(2, 1)
new_delivery = torch.tensor([[2000, 3]])  # no decimal points, so this is int64

try:
    model(new_delivery)
except RuntimeError as e:
    print("RuntimeError:", e)

print("fix: write 2000.0, or call .float() ->", tuple(model(new_delivery.float()).shape))
