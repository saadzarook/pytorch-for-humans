import torch

weights = torch.tensor([[1.0, 2.0],
                        [3.0, 4.0]])
inputs = torch.tensor([[5.0, 6.0],
                       [7.0, 8.0]])

print("inputs * weights:", (inputs * weights).tolist(), " <- cell by cell. Runs fine. Not a layer.")
print("inputs @ weights:", (inputs @ weights).tolist(), " <- rows meet columns")
