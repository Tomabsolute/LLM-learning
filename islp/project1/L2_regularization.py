import numpy as np
import pandas as pd
from binary_cross_entropy import binary_cross_entropy_with_logits
from gradient import forward, compute_gradients
from logistic_regression import LogisticRegression as BaseLogisticRegression


def regularized_loss(y, z, beta, l2):
    return binary_cross_entropy_with_logits(y,z)+l2/2*(np.linalg.norm(beta)**2)

def regularized_gradients(X, y, beta, beta0, l2):
    grad_beta,grad_beta0 = compute_gradients(X,y,beta,beta0)
    grad_beta+=beta*l2
    return grad_beta,grad_beta0

def numerical_gradients(
    X, y, beta, beta0, l2=0.0, h=1e-5
):
    alpha = np.insert(np.asarray(beta, dtype=float),0,beta0)
    g = np.zeros_like(alpha)
    for i in range (X.shape[1]+1):
        alpha1 = alpha.copy()
        alpha2 = alpha.copy()
        alpha1[i]+=h
        alpha2[i]-=h
        z1 = alpha1[0]+X@alpha1[1:]
        z2 = alpha2[0]+X@alpha2[1:]
        g[i] = (
            regularized_loss(y, z1, alpha1[1:], l2)
            - regularized_loss(y, z2, alpha2[1:], l2)
        ) / (2 * h)
    return g[1:],g[0]   

class L2LogisticRegression(BaseLogisticRegression):

    def __init__(
        self,
        lr=0.1,
        max_iter=10000,
        tol=1e-8,
        patience=10,
        l2=0.0
    ):
        super().__init__(lr=lr, max_iter=max_iter, tol=tol, patience=patience)
        self.l2 = l2

    def fit(self, X, y):        
        self.beta = np.zeros(X.shape[1])
        self.beta0 = 0
        self.loss_history = []
        self.bce_history = []
        self.n_iter_ = 0
        z,p = forward(X,self.beta,self.beta0)
        self.loss_history.append(regularized_loss(y,z,self.beta,self.l2))
        self.bce_history.append(binary_cross_entropy_with_logits(y,z))
        count = 0
        for iteration in range(1,self.max_iter+1):
            gradient_beta,gradient_beta0 = regularized_gradients(X,y,self.beta,self.beta0,self.l2)
            self.beta-=self.lr*gradient_beta
            self.beta0-=self.lr*gradient_beta0
            z,p = forward(X,self.beta,self.beta0)
            self.loss_history.append(regularized_loss(y,z,self.beta,self.l2))
            self.bce_history.append(binary_cross_entropy_with_logits(y,z))
            self.n_iter_ = iteration
            if np.abs(self.loss_history[iteration]-self.loss_history[iteration-1])<self.tol:
                count+=1
            else:
                count = 0
            if count == self.patience:
                break
        return self

if __name__ == "__main__":
    l2_values = [0, 0.01, 0.1, 1, 10]
    rng = np.random.default_rng(42)

    X = rng.normal(size=(100, 5))
    y = rng.integers(0, 2, size=100)

    beta = rng.normal(size=5)
    beta0 = 0.3

    for l2 in l2_values:

        grad_beta, grad_beta0 = regularized_gradients(
            X, y, beta, beta0, l2
        )

        num_beta, num_beta0 = numerical_gradients(
            X, y, beta, beta0, l2
        )

        assert np.allclose(
            grad_beta, num_beta, atol=1e-6, rtol=0
        )

        assert np.allclose(
            grad_beta0, num_beta0, atol=1e-6, rtol=0
        )

        print(f"l2={l2}: Gradient check passed")
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = []
    for l2 in l2_values:
        model = L2LogisticRegression(
            lr=0.01,
            max_iter=10000,
            tol=1e-8,
            patience=10,
            l2 = l2
        )

        model.fit(X_train, y_train)

        results.append({
            "Lambda": model.l2,
            "Train Accuracy": model.score(X_train, y_train),
            "Test Accuracy": model.score(X_test, y_test),
            "Training BCE": model.bce_history[-1],
            "Regularized Loss": model.loss_history[-1],
            "Weight Norm": np.linalg.norm(model.beta),
            "Iterations": model.n_iter_,
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    
