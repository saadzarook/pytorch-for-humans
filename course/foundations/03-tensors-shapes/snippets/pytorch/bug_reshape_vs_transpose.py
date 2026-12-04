import torch

t = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])  # 2 rows of 3

print("t.reshape(3, 2):", t.reshape(3, 2).tolist(), " <- same order in memory, cut differently")
print("t.T            :", t.T.tolist(), " <- rows became columns")
