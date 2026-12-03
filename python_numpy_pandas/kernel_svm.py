import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

rng = np.random.default_rng(42)

# Dataset A：近似线性边界
n = 100
X_linear = rng.normal(size=(n, 2))
score = X_linear[:, 0] + X_linear[:, 1]
y_linear = np.where(score > 0, 1, -1)

# Dataset B：同心圆，非线性分类
n = 120
theta = rng.uniform(0, 2*np.pi, n)
radius = np.concatenate([
    rng.normal(1.0, 0.12, n//2),
    rng.normal(2.2, 0.12, n//2)
])

X_circle = np.column_stack([
    radius * np.cos(theta),
    radius * np.sin(theta)
])

y_circle = np.concatenate([
    np.ones(n//2),
    -np.ones(n//2)
]).astype(int)

def kernel_matrix(X1, X2, kernel="linear", degree=3, gamma=1.0):
    if X1.ndim != 2 or X2.ndim != 2:
        raise ValueError
    if X1.shape[1] != X2.shape[1]:
        raise ValueError
    
    if kernel == "linear":
        X = X1@X2.T

    if kernel == "poly":
        X = (1+X1@X2.T)**degree

    if kernel == "rbf":
        X = np.exp(-gamma*(np.sum(X1**2,axis = 1)[:,None]+np.sum(X2**2,axis = 1)[None,:]-2*X1@(X2.T)))

    return X

def kernel_svm_fit(
    X, y, C=1.0,
    kernel="rbf",
    degree=3,
    gamma=1.0
):
    if X.ndim != 2:
        raise ValueError

    X_new = kernel_matrix(X,X,kernel,degree,gamma)

    def objective(params):
        ay = params * y
        return 0.5 * (ay @ X_new @ ay) - np.sum(params)
    
    def objective_gradient(params):
        return y*np.sum((params*y)[None,:]*X_new,axis = 1)-1

    result = minimize(
        fun = objective,
        x0 = np.zeros(len(X)),
        jac = objective_gradient,
        method = "SLSQP",
        constraints = [{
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
            "fun":lambda params:np.dot(y,params),
            "jac":lambda params:y
        }],
        options = {
            "maxiter":1000,
            "ftol":1e-9
        }
    )

    if not result.success:
        raise RuntimeError("优化失败！")

    alpha = result.x
    eps = 1e-6
    index = (alpha > eps) & (alpha < C - eps)

    scores = X_new @ (alpha * y)
    if np.any(index):
        b = np.mean(y[index] - scores[index])
    else:
        # 没有自由支持向量时，利用 KKT 条件确定截距的可行区间。
        at_zero = alpha <= eps
        at_C = alpha >= C - eps
        lower = ((y == 1) & at_zero) | ((y == -1) & at_C)
        upper = ((y == -1) & at_zero) | ((y == 1) & at_C)
        candidates = y - scores
        b_lower = np.max(candidates[lower])
        b_upper = np.min(candidates[upper])
        b = (b_lower + b_upper) / 2
    num_support = np.sum(alpha > eps)
    return X,y,b,alpha,kernel,degree,gamma,num_support

def kernel_svm_predict(X_new, model):
    X,y,b,alpha,kernel,degree,gamma,num_support = model
    X_1 = kernel_matrix(X,X_new,kernel,degree,gamma)
    y_pred = np.where(b+np.sum((alpha*y)[:,None]*X_1,axis = 0)>=0,1,-1)
    return y_pred

if __name__ == "__main__":
    kernels = ["linear", "poly", "rbf"]
    C = 1.0
    degree = 3
    gamma = 1.0
    Dataset = []
    Kernel = []
    Train_Accuracy = []
    Support_Vectors = []
    Models = []
    for i in range(2):
        for kernel in kernels:
            if i == 0:
                X = X_linear
                y = y_linear
                Dataset.append("Linear")
            else:
                X = X_circle
                y = y_circle
                Dataset.append("Circle")
            Kernel.append(kernel)
            model = kernel_svm_fit(X,y,C,kernel,degree,gamma)
            y_pred = kernel_svm_predict(X,model)
            train_accuracy = np.mean(y==y_pred)
            num_support = model[-1]
            Train_Accuracy.append(train_accuracy)
            Support_Vectors.append(num_support)
            if i == 1:
                Models.append(model)
    df = pd.DataFrame({"Dataset":Dataset,"Kernel":Kernel,"Train Accuracy":Train_Accuracy,"Support Vectors":Support_Vectors})
    print(df)

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5), sharex=True, sharey=True
    )

    padding = 0.5
    xx, yy = np.meshgrid(
        np.linspace(X_circle[:, 0].min() - padding,
                    X_circle[:, 0].max() + padding, 200),
        np.linspace(X_circle[:, 1].min() - padding,
                    X_circle[:, 1].max() + padding, 200)
    )

    # 把网格展开为样本矩阵：(200*200, 2)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    for ax, model in zip(axes, Models):
        X_train, y_train, b, alpha, kernel, degree, gamma, _ = model

        # 每个训练样本与每个网格点之间的核值
        K = kernel_matrix(X_train, grid, kernel, degree, gamma)

        # 计算连续分数，再恢复为网格形状
        scores = (b + (alpha * y_train) @ K).reshape(xx.shape)

        ax.contour(
            xx, yy, scores,
            levels=[-1, 0, 1],
            colors="black",
            linestyles=["--", "-", "--"]
        )

        ax.scatter(
            X_train[:, 0], X_train[:, 1],
            c=y_train, cmap="coolwarm", s=25
        )

        # 圈出支持向量
        support = alpha > 1e-6
        ax.scatter(
            X_train[support, 0], X_train[support, 1],
            s=85, facecolors="none", edgecolors="black"
        )

        ax.set(title=kernel, xlabel="x1", ylabel="x2")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()
