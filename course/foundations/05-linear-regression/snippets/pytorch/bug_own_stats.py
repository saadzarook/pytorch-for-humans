import warnings

import torch

new_delivery = torch.tensor([[2000.0, 3.0]])  # one row

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # PyTorch also warns that the spread of one row makes no sense
    own_mean = new_delivery.mean(dim=0)
    own_spread = new_delivery.std(dim=0)

print("its own mean:  ", own_mean.tolist(), " <- just the row itself")
print("its own spread:", own_spread.tolist(), " <- one row has no spread")
print("scaled by its own numbers:", ((new_delivery - own_mean) / own_spread).tolist())
