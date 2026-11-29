from sklearn.model_selection import StratifiedKFold
from L2_regularization import L2LogisticRegression
import numpy as np

def cross_validate_l2(
    X,
    y,
    l2_values,
    n_splits=5,
    random_state=42
):
    cv = StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=random_state)
    pass
cv = StratifiedKFold(5,shuffle=True,random_state=42)
print(cv)