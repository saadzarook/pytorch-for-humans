memory = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # twelve numbers in a row. That's all there is.


def get(row, col, cols):
    """Find [row, col] in the flat list, for a grid that is `cols` wide."""
    return memory[row * cols + col]


# Read the list as 3 rows of 4:
print("as (3, 4):  [1, 3] is", get(1, 3, cols=4), "  because 1 * 4 + 3 = 7")
for row in range(3):
    print("   ", [get(row, col, cols=4) for col in range(4)])

# Read the SAME list as 2 rows of 6. Nothing was copied or moved:
print("as (2, 6):  [1, 1] is", get(1, 1, cols=6), "  because 1 * 6 + 1 = 7")
for row in range(2):
    print("   ", [get(row, col, cols=6) for col in range(6)])
