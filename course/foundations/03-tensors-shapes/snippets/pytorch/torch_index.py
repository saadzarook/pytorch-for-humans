import torch

t = torch.arange(12).reshape(3, 4)
print(t)
print()
print("t[1, 3]      ->", t[1, 3], " (still a tensor; .item() gives", t[1, 3].item(), ")")
print("t[1]         ->", t[1])
print("t[:, 0]      ->", t[:, 0])
print("t[0:2, 1:3]  ->", t[0:2, 1:3].tolist())

# Lesson 1's pizza data as ONE table: a row per delivery, columns = (distance, minutes).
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
distance = deliveries[:, 0]  # every row, column 0
minutes = deliveries[:, 1]  # every row, column 1
loss = ((4.84 * distance + 8.33 - minutes) ** 2).mean()  # lesson 1's best line
print()
print("deliveries", tuple(deliveries.shape), " distance", tuple(distance.shape), " loss", tuple(loss.shape), "=", round(loss.item(), 3))
