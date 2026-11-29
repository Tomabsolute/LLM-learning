import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    neg_abs_expz = np.exp(-np.abs(z))
    result = np.where(z >= 0, 1, neg_abs_expz) / (1 + neg_abs_expz)
    return result

if __name__ == "__main__":
    z1 = 0

    z2 = np.array([-3, -1, 0, 1, 3])

    z3 = np.array([-1000, -100, 0, 100, 1000])

    z4 = np.array([
        [-1000, -2, 0],
        [1, 3, 1000]
    ])

    with np.errstate(over="raise", invalid="raise"):
        print(sigmoid(z1))
        print(sigmoid(z2))
        print(sigmoid(z3))
        print(sigmoid(z4))
