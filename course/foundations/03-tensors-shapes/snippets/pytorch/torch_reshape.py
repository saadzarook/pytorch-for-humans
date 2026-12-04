import torch

a = torch.arange(12)

print("a.reshape(3, 4)       ", tuple(a.reshape(3, 4).shape))
print("a.reshape(2, -1)      ", tuple(a.reshape(2, -1).shape))
print("a.view(3, 4)          ", tuple(a.view(3, 4).shape), "  <- same thing, stricter (see the bugs section)")
print("a.reshape(2, 2, 3)    ", tuple(a.reshape(2, 2, 3).shape))
print("...flatten()          ", tuple(a.reshape(2, 2, 3).flatten().shape))

# A model usually wants a BATCH of things, even when you have just one.
photo = torch.zeros(3, 4)  # one photo, 3 x 4
batch = photo.unsqueeze(0)  # add a dimension of size 1 at the front
print("photo                 ", tuple(photo.shape))
print("photo.unsqueeze(0)    ", tuple(batch.shape), "  <- a batch holding 1 photo")
print("batch.squeeze(0)      ", tuple(batch.squeeze(0).shape), "  <- and back")
