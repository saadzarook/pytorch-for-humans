import numpy as np

a = [[1, 2, 3],
     [4, 5, 6]]  # 2 rows, 3 columns
b = [[7, 8],
     [9, 10],
     [11, 12]]  # 3 rows, 2 columns


def matmul(a, b):
    rows, inner, cols = len(a), len(b), len(b[0])
    assert len(a[0]) == inner, "a's columns must match b's rows"
    result = [[0] * cols for _ in range(rows)]
    for i in range(rows):  # every row of a...
        for j in range(cols):  # ...meets every column of b
            for k in range(inner):  # pair them up, multiply, add
                result[i][j] += a[i][k] * b[k][j]
    return result


print("three loops:", matmul(a, b))
print("NumPy's @:  ", (np.array(a) @ np.array(b)).tolist())
