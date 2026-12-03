import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from kernel_svm import kernel_matrix,kernel_svm_fit,kernel_svm_predict
from itertools import product
from pathlib import Path


rng = np.random.default_rng(2026)

n = 240

theta = rng.uniform(0, 2*np.pi, n)

radius = np.concatenate([
    rng.normal(1.0, 0.25, n//2),
    rng.normal(2.0, 0.25, n//2)
])

X = np.column_stack([
    radius * np.cos(theta),
    radius * np.sin(theta)
])

y = np.concatenate([
    np.ones(n//2),
    -np.ones(n//2)
]).astype(int)

# 随机翻转 8% 的标签，模拟标签噪声
flip_indices = rng.choice(n, size=int(n*0.08), replace=False)
y[flip_indices] *= -1

def kernel_svm_cv(X, y, param_grid, k=5, seed=42):
    rng = np.random.default_rng(seed)
    index = rng.permutation(len(X))

    X_1 = np.array_split(X[index],k)
    y_1 = np.array_split(y[index],k)

    kernels,C_values,gamma_values,degree_values = param_grid
    CV_Accuracy = []
    Kernels = []
    Config = []
    for kernel in kernels:
        if kernel == "linear":
            for C in C_values:
                Accuracy = []
                Kernels.append(kernel)
                Config.append(C)
                for i in range(k):
                    X_train_1 = np.concatenate(X_1[:i]+X_1[i+1:],axis = 0)
                    y_train_1 = np.concatenate(y_1[:i]+y_1[i+1:],axis = 0)
                    X_val = X_1[i]
                    y_val = y_1[i]

                    model = kernel_svm_fit(X_train_1,y_train_1,C,kernel)
                    y_pred = kernel_svm_predict(X_val,model)
                    accuracy = np.mean(y_pred == y_val)
                    Accuracy.append(accuracy)
                CV_Accuracy.append(np.mean(Accuracy))
        elif kernel == "poly":
            gamma = 1
            for configs in list(product(C_values,degree_values)):
                Config.append(configs)
                Kernels.append(kernel)
                C,degree = configs
                Accuracy = []
                for i in range(k):
                    X_train_1 = np.concatenate(X_1[:i]+X_1[i+1:],axis = 0)
                    y_train_1 = np.concatenate(y_1[:i]+y_1[i+1:],axis = 0)
                    X_val = X_1[i]
                    y_val = y_1[i]

                    model = kernel_svm_fit(X_train_1,y_train_1,C,kernel,degree,gamma)
                    y_pred = kernel_svm_predict(X_val,model)
                    accuracy = np.mean(y_pred == y_val)
                    Accuracy.append(accuracy)
                CV_Accuracy.append(np.mean(Accuracy))
        elif kernel == "rbf":
            for configs in list(product(C_values,gamma_values)):
                Config.append(configs)
                Kernels.append(kernel)
                C,gamma = configs
                Accuracy = []
                for i in range(k):
                    X_train_1 = np.concatenate(X_1[:i]+X_1[i+1:],axis = 0)
                    y_train_1 = np.concatenate(y_1[:i]+y_1[i+1:],axis = 0)
                    X_val = X_1[i]
                    y_val = y_1[i]

                    model = kernel_svm_fit(X_train_1,y_train_1,C,kernel,gamma = gamma)
                    y_pred = kernel_svm_predict(X_val,model)
                    accuracy = np.mean(y_pred == y_val)
                    Accuracy.append(accuracy)
                CV_Accuracy.append(np.mean(Accuracy))           
    df = pd.DataFrame({"Kernel":Kernels,"Config":Config,"CV Accuracy":CV_Accuracy})
    # 保留所有并列最优配置，并容忍求平均产生的微小浮点误差。
    best_index = np.isclose(
        df["CV Accuracy"], df["CV Accuracy"].max(), rtol=0, atol=1e-12
    )
    best_rows = df.loc[best_index]
    best_kernels = best_rows["Kernel"].tolist()
    best_configs = best_rows["Config"].tolist()
    return df,best_kernels,best_configs


def binary_confusion_matrix(y_true, y_pred):
    """行是真实类别，列是预测类别，顺序均为 [-1, +1]。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = [-1, 1]
    counts = [
        [np.sum((y_true == actual) & (y_pred == predicted))
         for predicted in labels]
        for actual in labels
    ]
    return pd.DataFrame(
        counts,
        index=pd.Index(labels, name="Actual"),
        columns=pd.Index(labels, name="Predicted")
    )


def evaluate_best_models(
    X_train, y_train, X_test, y_test, best_kernels, best_configs
):
    """完整训练集重训；测试指标仅用于报告，不参与配置选择。"""
    results = []
    models = []
    confusion_matrices = []
    for kernel,config in zip(best_kernels,best_configs):
        params = {"kernel":kernel}
        if kernel == "linear":
            params["C"] = config
        elif kernel == "poly":
            params["C"],params["degree"] = config
        elif kernel == "rbf":
            params["C"],params["gamma"] = config

        model = kernel_svm_fit(X_train,y_train,**params)
        train_pred = kernel_svm_predict(X_train,model)
        test_pred = kernel_svm_predict(X_test,model)
        results.append({
            "Kernel":kernel,
            "Config":config,
            "Train Accuracy":np.mean(train_pred == y_train),
            "Test Accuracy":np.mean(test_pred == y_test),
            "Support Vectors":model[-1]
        })
        models.append(model)
        confusion_matrices.append(binary_confusion_matrix(y_test,test_pred))

    return pd.DataFrame(results),models,confusion_matrices


def plot_rbf_cv_heatmap(cv_results, C_values, gamma_values):
    """只使用交叉验证结果，行对应 C，列对应 gamma。"""
    rbf_results = cv_results.loc[cv_results["Kernel"] == "rbf"].copy()
    rbf_results["C"] = rbf_results["Config"].map(lambda config: config[0])
    rbf_results["gamma"] = rbf_results["Config"].map(lambda config: config[1])
    heatmap = rbf_results.pivot(index="C", columns="gamma", values="CV Accuracy")
    heatmap = heatmap.reindex(index=C_values, columns=gamma_values)

    fig,ax = plt.subplots(figsize=(7,5.5))
    values = heatmap.to_numpy()
    image = ax.imshow(values, origin="lower", cmap="viridis", vmin=0, vmax=1,
                      aspect="auto")
    ax.set_xticks(np.arange(len(gamma_values)),
                  labels=[f"{value:g}" for value in gamma_values])
    ax.set_yticks(np.arange(len(C_values)),
                  labels=[f"{value:g}" for value in C_values])
    ax.set(xlabel=r"$\gamma$", ylabel="C", title="RBF kernel: mean CV accuracy")

    for row in range(len(C_values)):
        for column in range(len(gamma_values)):
            value = values[row,column]
            ax.text(column,row,f"{value:.2%}",ha="center",va="center",
                    color="black" if value > 0.6 else "white",fontsize=11)
    colorbar = fig.colorbar(image,ax=ax,format=PercentFormatter(xmax=1))
    colorbar.set_label("Mean CV accuracy")
    fig.tight_layout()
    return fig


def plot_best_model_regions(models, configs):
    """每个并列最优模型占一个子图，标记训练样本和支持向量。"""
    X_train = models[0][0]
    padding = 0.5
    xx,yy = np.meshgrid(
        np.linspace(X_train[:,0].min()-padding,X_train[:,0].max()+padding,200),
        np.linspace(X_train[:,1].min()-padding,X_train[:,1].max()+padding,200)
    )
    grid = np.column_stack([xx.ravel(),yy.ravel()])
    columns = min(3,len(models))
    rows = int(np.ceil(len(models)/columns))
    fig,axes = plt.subplots(rows,columns,figsize=(6*columns,6*rows),
                            sharex=True,sharey=True,squeeze=False)
    negative_color,positive_color = "#3b6fb6","#d24d3e"

    for ax,model,config in zip(axes.flat,models,configs):
        X_train,y_train,b,alpha,kernel,degree,gamma,_ = model
        K = kernel_matrix(X_train,grid,kernel,degree,gamma)
        scores = (b+(alpha*y_train)@K).reshape(xx.shape)
        regions = np.where(scores >= 0,1,-1)
        ax.contourf(xx,yy,regions,levels=[-2,0,2],
                    colors=["#e7eff9","#fbe8e4"])
        ax.contour(xx,yy,scores,levels=[-1,0,1],
                   colors=["#687888","#18212b","#687888"],
                   linestyles=["--","-","--"],linewidths=[1,1.8,1])

        for label,color in [(-1,negative_color),(1,positive_color)]:
            selected = y_train == label
            ax.scatter(X_train[selected,0],X_train[selected,1],s=28,
                       color=color,edgecolors="white",linewidths=0.4,zorder=3)
        support = alpha > 1e-6
        ax.scatter(X_train[support,0],X_train[support,1],s=85,
                   facecolors="none",edgecolors="black",linewidths=1,zorder=4)

        if kernel == "linear":
            parameters = f"C={config:g}"
        elif kernel == "poly":
            parameters = f"C={config[0]:g}, degree={config[1]}"
        else:
            parameters = f"C={config[0]:g}, gamma={config[1]:g}"
        ax.set(title=f"CV-selected {kernel} SVM\n{parameters}",
               xlabel="x1",ylabel="x2")
        ax.set_aspect("equal")

    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    legend_handles = [
        Line2D([],[],marker="o",linestyle="none",color=negative_color,label="Class -1"),
        Line2D([],[],marker="o",linestyle="none",color=positive_color,label="Class +1"),
        Line2D([],[],marker="o",linestyle="none",markerfacecolor="none",
               markeredgecolor="black",markersize=9,label="Support vectors"),
        Line2D([],[],color="#18212b",label="Decision boundary (f = 0)"),
        Line2D([],[],color="#687888",linestyle="--",label="Margins (f = +/-1)")
    ]
    fig.legend(handles=legend_handles,loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0.13,1,1))
    return fig


if __name__ == "__main__":
    kernels = ["linear", "poly", "rbf"]
    C_values = [0.1, 1, 10]
    gamma_values = [0.1, 1, 10]
    degree_values = [2, 3, 4]
    param_grid = [kernels,C_values,gamma_values,degree_values]

    index = np.random.default_rng(42).permutation(len(X))
    train_node = int(np.ceil(len(X)*0.8))
    X_train = X[index][:train_node]
    X_test = X[index][train_node:]
    y_train = y[index][:train_node]
    y_test = y[index][train_node:]

    df,best_kernels,best_configs = kernel_svm_cv(X_train,y_train,param_grid)
    print(df)

    results,best_models,confusion_matrices = evaluate_best_models(
        X_train,y_train,X_test,y_test,best_kernels,best_configs
    )
    print("\nEvaluation of all CV-selected configurations:")
    print(results.to_string(index=False))
    for kernel,config,matrix in zip(best_kernels,best_configs,confusion_matrices):
        print(f"\nTest Confusion Matrix: {kernel}, config={config}")
        print("Class order: [-1, +1]; rows=actual, columns=predicted")
        print(matrix)

    heatmap_figure = plot_rbf_cv_heatmap(df,C_values,gamma_values)
    regions_figure = plot_best_model_regions(best_models,best_configs)
    output_dir = Path(__file__).resolve().parent
    heatmap_path = output_dir / "rbf_cv_accuracy_heatmap.png"
    regions_path = output_dir / "best_kernel_svm_regions.png"
    heatmap_figure.savefig(heatmap_path,dpi=180,bbox_inches="tight")
    regions_figure.savefig(regions_path,dpi=180,bbox_inches="tight")
    print(f"\nSaved heatmap: {heatmap_path}")
    print(f"Saved classification regions: {regions_path}")
    plt.show()
