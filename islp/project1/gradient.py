import numpy as np
from sigmoid import sigmoid
from binary_cross_entropy import binary_cross_entropy_with_logits

def forward(X, beta, beta0):
    n = len(X)
    z = beta0+X@beta
    p = sigmoid(z)
    if z.shape != (n,) or p.shape != (n,):
        raise ValueError
    return z,p

def compute_gradients(X, y, beta, beta0):
    z,p = forward(X,beta,beta0)
    grad_beta = np.mean((p-y)[:,None]*X,axis = 0)
    grad_beta0 = np.mean(p-y)
    return grad_beta,grad_beta0
    
def numerical_gradients(X, y, beta, beta0, h=1e-5):
    alpha = np.insert(np.asarray(beta, dtype=float),0,beta0)
    g = np.zeros_like(alpha)
    for i in range (X.shape[1]+1):
        alpha1 = alpha.copy()
        alpha2 = alpha.copy()
        alpha1[i]+=h
        alpha2[i]-=h
        z1 = alpha1[0]+X@alpha1[1:]
        z2 = alpha2[0]+X@alpha2[1:]
        g[i] = (binary_cross_entropy_with_logits(y,z1)-binary_cross_entropy_with_logits(y,z2))/(2*h)
    return g[1:],g[0]

if __name__ == "__main__":
    X = np.array([
        [1., 2.],
        [2., 1.],
        [-1., -2.],
        [-2., -1.]
    ])

    y = np.array([1, 1, 0, 0])

    beta = np.array([0.3, -0.2])
    beta0 = 0.1

    rng = np.random.default_rng(42)

    X = rng.normal(size=(100, 5))
    y = rng.integers(0, 2, size=100)

    beta = rng.normal(size=5)
    beta0 = 0.3

    grad_beta, grad_beta0 = compute_gradients(
        X, y, beta, beta0
    )

    num_beta, num_beta0 = numerical_gradients(
        X, y, beta, beta0
    )

    print("Analytical gradient:", grad_beta)
    print("Numerical gradient:", num_beta)

    print("Analytical intercept gradient:", grad_beta0)
    print("Numerical intercept gradient:", num_beta0)

    assert np.allclose(
        grad_beta, num_beta, atol=1e-6, rtol=0
    )

    assert np.allclose(
        grad_beta0, num_beta0, atol=1e-6, rtol=0
    )