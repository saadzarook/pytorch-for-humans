import torch

# Lesson 1's deliveries as one table: columns = (distance in km, minutes).
deliveries = torch.tensor([
    [0.5, 11.7],
    [0.8, 11.2],
    [1.0, 13.5],
    [1.3, 13.0],
    [1.5, 16.4],
    [1.9, 17.8],
    [2.2, 18.4],
    [2.5, 21.9],
    [2.8, 20.9],
    [3.0, 23.2],
    [3.3, 25.3],
    [3.6, 24.7],
])

mean = deliveries.mean(dim=0)  # one mean per COLUMN: shape (2,)
std = deliveries.std(dim=0)  # one spread per column: shape (2,)
scaled = (deliveries - mean) / std  # (12, 2) with (2,): each column uses its own mean and spread

print("deliveries", tuple(deliveries.shape), " mean", tuple(mean.shape), " scaled", tuple(scaled.shape))
print("column means before:", [round(v, 2) for v in mean.tolist()])
print("column means after: ", [abs(round(v, 2)) for v in scaled.mean(dim=0).tolist()])
print("column spreads after:", [round(v, 2) for v in scaled.std(dim=0).tolist()])
