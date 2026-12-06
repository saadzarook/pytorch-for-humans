import torch

a = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])  # (2, 3)
b = torch.tensor([[7.0, 8.0],
                  [9.0, 10.0],
                  [11.0, 12.0]])  # (3, 2)

print("a @ b              ", (a @ b).tolist(), " shape", tuple((a @ b).shape))
print("torch.matmul(a, b) ", torch.matmul(a, b).tolist())
print("b @ a has shape    ", tuple((b @ a).shape), " <- order matters")

# @ and * are different operations, even when both are allowed:
s = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0]])
print("s * s (cell by cell)", (s * s).tolist())
print("s @ s (rows x cols) ", (s @ s).tolist())

# Extra dimensions at the front are treated as a batch: 10 separate (3, 4) @ (4, 5).
batch = torch.zeros(10, 3, 4)
print("batch", tuple(batch.shape), "@", (4, 5), "->", tuple((batch @ torch.zeros(4, 5)).shape))
