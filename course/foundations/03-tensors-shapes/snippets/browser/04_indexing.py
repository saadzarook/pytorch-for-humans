import numpy as np

t = np.arange(12).reshape(3, 4)  # 0..11, read as 3 rows of 4
print(t)
print()
print("t[1, 3]      one number        ->", t[1, 3])
print("t[1]         a whole row       ->", t[1], " shape", t[1].shape)
print("t[:, 0]      a whole column    ->", t[:, 0], " shape", t[:, 0].shape)
print("t[-1]        the last row      ->", t[-1])
print("t[0:2, 1:3]  rows 0-1, cols 1-2 ->", t[0:2, 1:3].tolist(), " shape", t[0:2, 1:3].shape)
