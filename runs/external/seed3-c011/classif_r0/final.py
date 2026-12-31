import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingClassifier ensemble to predict labels for X_test.
    Combines Extra Trees, HistGradientBoosting, and SVM to handle
    small-scale tabular data effectively.
    """
    
    # Base estimators for the stack
    # 1. Extra Trees: Robust to noise and reduces variance
    et = ExtraTreesClassifier(
        n_estimators=300, 
        max_depth=12, 
        min_samples_leaf=2,
        random_state=42
    )
    
    # 2. HistGradientBoosting: Efficient gradient boosting for tabular data
    hgb = HistGradientBoostingClassifier(
        max_iter=150, 
        max_depth=4, 
        learning_rate=0.05,
        random_state=42
    )
    
    # 3. Support Vector Machine: High performance on small numeric datasets
    # Requires scaling
    svc = make_pipeline(
        StandardScaler(),
        SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    )

    # Define the stacking ensemble
    # Using LogisticRegression as the final aggregator
    estimators = [
        ('et', et),
        ('hgb', hgb),
        ('svc', svc)
    ]
    
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        n_jobs=1 # Ensure single-core usage as per requirements
    )

    # Fit the model on the training data
    stack.fit(X_train, y_train)

    # Return the predicted class labels for the test set
    return stack.predict(X_test)
