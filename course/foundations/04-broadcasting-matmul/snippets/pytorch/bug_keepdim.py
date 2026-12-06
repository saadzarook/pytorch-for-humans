import torch

table = torch.tensor([[1.0, 1.0, 2.0],
                      [1.0, 3.0, 4.0],
                      [0.0, 6.0, 4.0]])  # square: 3 rows, 3 columns

wrong = table / table.sum(dim=1)  # sum has shape (3,): it lines up with the COLUMNS
right = table / table.sum(dim=1, keepdim=True)  # shape (3, 1): one number per row

print("row totals:", table.sum(dim=1).tolist())
print("without keepdim, rows add up to:", [round(v, 2) for v in wrong.sum(dim=1).tolist()])
print("with keepdim,    rows add up to:", [round(v, 2) for v in right.sum(dim=1).tolist()])
