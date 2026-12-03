import numpy as np
from scipy.optimize import minimize
from soft_margin import soft_margin_fit,soft_margin_predict
import pandas as pd

rng = np.random.default_rng(42)

n = 150
X = rng.normal(size=(n, 2))

score = X[:, 0] + X[:, 1] + rng.normal(0, 1.2, n)
y = np.where(score > 0, 1, -1)

def svm_dual_fit(X, y, C=1.0):

    if X.ndim != 2:
        raise ValueError
    if y.shape != (X.shape[0],):
        raise ValueError
    if not np.array_equal(np.unique(y),[-1,1]):
        raise ValueError

    def objective(params):
        X_new = np.sum((params*y)[:,None]*X,axis = 0)
        return -np.sum(params)+X_new@X_new.T/2

    def objective_gradient(params):
        X_new = np.sum((params*y)[:,None]*X,axis = 0)
        return y*(X@X_new)-1

    def constraint(params):
        return np.dot(params,y)

    result = minimize(
        fun = objective,
        x0 = np.zeros(len(X)),
        jac = objective_gradient,
        method = "SLSQP",
        constraints = [
            {
                "type":"ineq",
                "fun":lambda params:params,
                "jac":lambda params:np.identity(len(X))
            },
            {
                "type":"ineq",
                "fun":lambda params:C-params,
                "jac":lambda params:-np.identity(len(X))
            },
            {
                "type":"eq",
                "fun":constraint,
                "jac":lambda params:y
            },
        ],
        options = {
            "maxiter":1000,
            "ftol":1e-9
        }
    )

    if not result.success:
        raise RuntimeError("优化失败！")

    alpha = result.x
    beta = np.sum((alpha*y)[:,None]*X,axis = 0)
    eps = 1e-6
    index = (alpha > eps) & (alpha < C - eps)
    support_vectors_index = alpha > eps
    x_1 = X[index][0]
    y_1 = y[index][0]
    beta_0 = 1/y_1 - np.dot(x_1,beta)

    return alpha,beta_0,beta,support_vectors_index

def svm_dual_predict(X_new, model):
    alpha,beta_0,beta,support_vectors_index = model
    y_pred = np.where(beta_0+X_new@beta>=0,1,-1)
    return y_pred

if __name__ == "__main__":
    C_values = [0.1, 1, 10]
    beta_dual = []
    beta_primal = []
    Accuracy_dual = []
    Accuracy_primal = []
    Number_support_verctors_dual = []
    Number_support_verctors_primal = []

    for C in C_values:
        model_dual = svm_dual_fit(X,y,C)
        y_pred_dual = svm_dual_predict(X,model_dual)
        accuracy_dual = np.mean(y==y_pred_dual)
        number_support_verctors_dual = np.sum(model_dual[-1])
        model_primal = soft_margin_fit(X,y,C)
        y_pred_primal = soft_margin_predict(X,model_primal)
        accuracy_primal = np.mean(y==y_pred_primal)
        number_support_verctors_primal = len(model_primal[-2])
        beta_dual.append(model_dual[2])
        beta_primal.append(model_primal[1])
        Accuracy_dual.append(accuracy_dual)
        Accuracy_primal.append(accuracy_primal)
        Number_support_verctors_dual.append(number_support_verctors_dual)
        Number_support_verctors_primal.append(number_support_verctors_primal)
    df = pd.DataFrame({    
                        "C":C_values,
                        "beta dual":beta_dual,
                        "beta primal":beta_primal,
                        "Accuracy dual":Accuracy_dual,
                        "Accuracy primal":Accuracy_primal,
                        "Number of support verctors dual":Number_support_verctors_dual,
                        "Number of support verctors primal":Number_support_verctors_primal
                        })
    print(df)
    print(np.linalg.norm(np.array(beta_dual)-np.array(beta_primal),axis = 1))
    df.to_csv("svm_dual.csv")
