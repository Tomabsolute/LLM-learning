import numpy as np

def binary_cross_entropy(y, p):
    n = len(y)
    if y.shape != (n,) or p.shape != (n,):
        raise ValueError
    eps = 1e-6
    p = np.clip(p, eps, 1 - eps)
    bce = -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
    return bce

def binary_cross_entropy_with_logits(y, z):
    n = len(y)
    if y.shape != (n,) or z.shape != (n,):
        raise ValueError
    bce = -np.mean(y*z-np.logaddexp(0,z))
    return bce

if __name__ == "__main__":
    # Case 1：普通预测
    y1 = np.array([0, 1, 1, 0])
    z1 = np.array([-2., 2., 1., -1.])

    # Case 2：极度自信且预测正确
    y2 = np.array([0, 1])
    z2 = np.array([-1000., 1000.])

    # Case 3：极度自信但预测错误
    y3 = np.array([1, 0])
    z3 = np.array([-1000., 1000.])

    # Case 4：完全不确定
    y4 = np.array([0, 1, 0, 1])
    z4 = np.zeros(4)

    # Case 5：混合情况
    y5 = np.array([0, 1, 0, 1])
    z5 = np.array([-1000., 1000., 1000., -1000.])
    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise"
    ):
        print(binary_cross_entropy_with_logits(y1, z1))
        print(binary_cross_entropy_with_logits(y2, z2))
        print(binary_cross_entropy_with_logits(y3, z3))
        print(binary_cross_entropy_with_logits(y4, z4))
        print(binary_cross_entropy_with_logits(y5, z5))