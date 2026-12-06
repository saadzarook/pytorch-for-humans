import torch

predicted = torch.tensor([2.0, 4.0, 6.0])  # shape (3,)
target = torch.tensor([[1.0], [4.0], [7.0]])  # shape (3, 1): a column, as tables often give you

diff = predicted - target  # no error...
print("diff has shape", tuple(diff.shape), "and", diff.numel(), "numbers. We wanted 3.")
print("wrong loss:", round((diff**2).mean().item(), 3))

fixed = predicted - target.squeeze(1)  # make the shapes match first
print("right loss:", round((fixed**2).mean().item(), 3), " from shape", tuple(fixed.shape))
