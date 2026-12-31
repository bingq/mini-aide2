import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains an ensemble model using StackingClassifier on the provided training data
    and returns predictions for the test set.
    """
    # ExtraTrees is often more robust than RandomForest on small datasets
    et = ExtraTreesClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42
    )
    
    # SVC with RBF kernel, sensitive to scaling
    svc = make_pipeline(
        StandardScaler(),
        SVC(probability=True, kernel='rbf', C=1.5, gamma='scale', random_state=42)
    )
    
    # Gradient Boosting with regularization
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=4,
        l2_regularization=2.0,
        random_state=42
    )
    
    # KNN to capture local geometric patterns
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=10, weights='distance')
    )
    
    # Linear model as a base learner to capture linear trends
    lr_base = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, random_state=42, max_iter=1000)
    )
    
    # Combine diverse models
    estimators = [
        ('et', et),
        ('svc', svc),
        ('hgb', hgb),
        ('knn', knn),
        ('lr', lr_base)
    ]
    
    # Use Stacking with a regularized Logistic Regression as the meta-learner
    # cv=5 is appropriate for 500 samples
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, random_state=42),
        cv=5,
        n_jobs=1  # Single CPU core constraint
    )
    
    # Fit the ensemble
    stack.fit(X_train, y_train)
    
    # Return class labels
    return stack.predict(X_test)
