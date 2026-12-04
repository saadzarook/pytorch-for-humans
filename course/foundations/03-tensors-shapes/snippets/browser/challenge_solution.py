import numpy as np

flat = np.array([
    [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23],
    [100, 101, 102, 103, 110, 111, 112, 113, 120, 121, 122, 123],
])

photos = flat.reshape(2, 3, 4)
corner = photos[1, 2, 3]
left_edges = photos[:, :, 0]

print("photos:", photos.shape, "  corner:", corner, "  left_edges:", None if left_edges is None else left_edges.tolist())
