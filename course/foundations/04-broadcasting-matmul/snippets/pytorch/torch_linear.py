import torch

torch.manual_seed(0)

layer = torch.nn.Linear(3, 2)  # 3 numbers in, 2 numbers out
print("weight", tuple(layer.weight.shape), " bias", tuple(layer.bias.shape))

x = torch.rand(4, 3)  # a batch of 4 inputs, 3 numbers each
by_layer = layer(x)
by_hand = x @ layer.weight.T + layer.bias  # a matmul, then a broadcast

print("x", tuple(x.shape), "-> output", tuple(by_layer.shape))
print("layer(x) is the same as x @ W.T + b?", torch.allclose(by_layer, by_hand))
