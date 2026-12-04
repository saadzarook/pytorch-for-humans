import torch

w = torch.tensor(3.0, requires_grad=True)

tracked = w * 2  # recorded in the graph
with torch.no_grad():
    untracked = w * 2  # same number, but nothing is recorded

print("tracked:    requires_grad =", tracked.requires_grad, "| made by", type(tracked.grad_fn).__name__)
print("untracked:  requires_grad =", untracked.requires_grad, "| made by", untracked.grad_fn)

# .detach() gives you the same number, cut loose from the graph.
print("detached:   requires_grad =", tracked.detach().requires_grad)
# .item() gives you a plain Python number (for printing and logging).
print("item:      ", tracked.item(), type(tracked.item()).__name__)
