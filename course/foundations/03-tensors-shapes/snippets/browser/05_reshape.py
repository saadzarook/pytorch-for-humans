import numpy as np

a = np.arange(12)
print("a          ", a.shape)
print("(3, 4)     ", a.reshape(3, 4).shape)
print("(2, -1)    ", a.reshape(2, -1).shape, " <- the -1 means: work this one out for me")
print("(-1,)      ", a.reshape(3, 4).reshape(-1).shape, "  <- flatten it again")

# Add or remove a dimension of size 1 (same 4 numbers every time):
row = np.array([5, 6, 7, 8])
print("row        ", row.shape)
print("as a batch ", row[np.newaxis, :].shape, " <- 1 row of 4")
print("as a column", row[:, np.newaxis].shape, " <- 4 rows of 1")

# A reshape shares memory with the original:
b = a.reshape(3, 4)
b[0, 0] = 99
print("after b[0, 0] = 99, a[0] is", a[0])
