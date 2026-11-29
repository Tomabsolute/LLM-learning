import numpy as np
from sigmoid import sigmoid
from binary_cross_entropy import binary_cross_entropy_with_logits
from gradient import forward, compute_gradients


class LogisticRegression:

    def __init__(
        self,
        lr=0.1,
        max_iter=10000,
        tol=1e-8,
        patience=10
    ):
        self.patience = patience
        self.max_iter = max_iter
        self.tol = tol
        self.lr = lr
        

    def fit(self, X, y):
        self.beta = np.zeros(X.shape[1])
        self.beta0 = 0
        self.loss_history = []
        self.n_iter_ = 0
        z,p = forward(X,self.beta,self.beta0)
        self.loss_history.append(binary_cross_entropy_with_logits(y,z))
        count = 0
        for iteration in range(1,self.max_iter+1):
            gradient_beta,gradient_beta0 = compute_gradients(X,y,self.beta,self.beta0)
            self.beta-=self.lr*gradient_beta
            self.beta0-=self.lr*gradient_beta0
            z,p = forward(X,self.beta,self.beta0)
            self.loss_history.append(binary_cross_entropy_with_logits(y,z))

            if np.abs(self.loss_history[iteration]-self.loss_history[iteration-1])<self.tol:
                count+=1
            else:
                count = 0
            if count == self.patience:
                break
        self.n_iter_ = iteration
        return self


    def predict_proba(self, X):
        z,p = forward(X,self.beta,self.beta0)
        return p

    def predict(self, X, threshold=0.5):
        p = self.predict_proba(X)
        y_pred = np.where(p>=threshold,1,0)
        return y_pred

    def score(self, X, y):
        y_pred = self.predict(X)
        accuracy = np.mean(y==y_pred)
        return accuracy
if __name__ == "__main__":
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

    learning_rates = [0.001, 0.01, 0.1, 1, 10]
    for lr in learning_rates:
        print(f"======lr = {lr}======")
        model = LogisticRegression(
            lr=lr,
            max_iter=10000,
            tol=1e-8,
            patience=10
        )

        model.fit(X_train, y_train)

        print("Train Accuracy:", model.score(X_train, y_train))
        print("Test Accuracy:", model.score(X_test, y_test))
        print("Initial Loss:",model.loss_history[0])
        print("Final Loss:", model.loss_history[-1])
        print("Iterations:", model.n_iter_)
        print("Beta shape:", model.beta.shape)
        print("Beta0:", model.beta0)

    