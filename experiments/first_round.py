import numpy as np

M = np.load("results/data/M_train.npy")

print("Matrix shape:", M.shape)
print("Values in M:", np.unique(M))

scores = M.mean(axis=0)
first_stump = int(np.argmax(scores))

print("First stump index:", first_stump)
print("First stump score:", scores[first_stump])

eta = 0.5
n_images = M.shape[0]
q = np.full(n_images, 1.0/n_images)
first_scores = M[:, first_stump]
q *= np.exp(-eta * first_scores)
q /= q.sum()
second_scores = q@M
second_stump = int(np.argmax(second_scores))
print("Sum of image weights:", q.sum())
print("Weight per image missed by the first stump:", q[first_scores == -1][0])
print("Weight per image correctly classified by it:", q[first_scores == 1][0])
print("Second stump index:", second_stump)