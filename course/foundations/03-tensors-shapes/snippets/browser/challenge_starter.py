import numpy as np

# Two tiny greyscale photos, each 3 pixels tall and 4 wide, arrived squashed flat:
# one row of 12 numbers per photo. Each pixel's value spells out where it belongs:
# 123 means photo 1, row 2, column 3.
flat = np.array([
    [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23],
    [100, 101, 102, 103, 110, 111, 112, 113, 120, 121, 122, 123],
])

# TODO 1: give the photos their shape back: (2 photos, 3 rows, 4 columns)
photos = flat

# TODO 2: pick out the bottom-right pixel of the second photo (it should be 123)
corner = None

# TODO 3: the left-hand column of BOTH photos at once (the answer has shape (2, 3))
left_edges = None

print("photos:", photos.shape, "  corner:", corner, "  left_edges:", None if left_edges is None else left_edges.tolist())
