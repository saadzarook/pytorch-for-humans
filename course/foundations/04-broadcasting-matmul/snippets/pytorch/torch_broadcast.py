import torch

table = torch.tensor([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]])  # shape (2, 3)
row = torch.tensor([10.0, 20.0, 30.0])  # shape (3,)
per_row = torch.tensor([100.0, 200.0])  # shape (2,): one number per row of the table

print("table + 10           ", (table + 10).tolist())
print("table + row          ", (table + row).tolist())
# (2, 3) + (2,) would line 3 up against 2. Make it a column, shape (2, 1):
print("table + per_row[:, None]", (table + per_row[:, None]).tolist())
print("shapes:", tuple(per_row.shape), "->", tuple(per_row[:, None].shape), "(per_row.unsqueeze(1) does the same)")

# keepdim=True keeps a size-1 dimension where the sum happened, so the result still broadcasts.
row_sums = table.sum(dim=1, keepdim=True)
fractions = [[round(v, 2) for v in r] for r in (table / row_sums).tolist()]
print("row sums", tuple(row_sums.shape), "-> each row as fractions:", fractions)
