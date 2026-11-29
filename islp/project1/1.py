import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipe = Pipeline([
    ('scale', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000)),
])
search = GridSearchCV(
    pipe,
    param_grid={'model__C': [0.01, 0.1, 1., 10.]},
    scoring='f1_macro',
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    refit=True, n_jobs=1, error_score='raise',
)
search.fit(X_train, y_train)
print('最佳参数:', search.best_params_)
print('最佳交叉验证 F1:', search.best_score_)
summary = pd.DataFrame(search.cv_results_)
print(summary[['param_model__C', 'mean_test_score', 'std_test_score', 'rank_test_score']])
best = search.best_estimator_  # 已在全部训练集上重新拟合
pred = best.predict(X_test)   # 方案确定后再评估测试集
print(classification_report(y_test, pred, zero_division=0))