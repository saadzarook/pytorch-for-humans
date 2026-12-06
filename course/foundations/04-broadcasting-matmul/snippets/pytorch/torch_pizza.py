import torch

distance = torch.tensor([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])
minutes = torch.tensor([11.7, 11.2, 13.5, 13.0, 16.4, 17.8, 18.4, 21.9, 20.9, 23.2, 25.3, 24.7])

# One row per delivery: (distance, 1). The column of ones is there for the bias.
table = torch.stack([distance, torch.ones(12)], dim=1)  # (12, 2)
knobs = torch.tensor([4.84, 8.33])  # (w, b): shape (2,)

predicted = table @ knobs  # every row: distance * w + 1 * b
print("table", tuple(table.shape), "@ knobs", tuple(knobs.shape), "-> predicted", tuple(predicted.shape))
print("same as w * distance + b?", torch.allclose(predicted, 4.84 * distance + 8.33))
print("loss:", round(((predicted - minutes) ** 2).mean().item(), 3))
