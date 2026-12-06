import numpy as np

distance = np.array([0.5, 0.8, 1.0, 1.3, 1.5, 1.9, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6])
w, b = 4.84, 8.33  # the line lesson 1 learned

# The loop way: one delivery at a time.
looped = []
for d in distance:
    looped.append(w * d + b)

# The tensor way: all twelve at once. But w is ONE number and distance is TWELVE...
one_line = w * distance + b

print("w has shape", np.shape(w), " distance has shape", distance.shape, " result has shape", one_line.shape)
print("same answers as the loop?", np.allclose(looped, one_line))
print("first three predictions:", one_line[:3].round(2))
