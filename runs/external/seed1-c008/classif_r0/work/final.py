import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingClassifier on the provided training data and returns
    predictions for the test set.
    """
    # Define base learners with appropriate scaling and regularization
    # LogisticRegressionCV automatically tunes the regularization strength
    lr_pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(cv=5, max_iter=1000, random_state=42)
    )
    
    # SVC with RBF kernel, probability=True is required for stacking 'predict_proba'
    svc_pipeline = make_pipeline(
        StandardScaler(),
        SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
    )
    
    # RandomForest with some depth restriction to prevent overfitting on small data
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42
    )
    
    # Gradient Boosting for capturing non-linear interactions
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
    
    # Define the ensemble
    estimators = [
        ('lr', lr_pipeline),
        ('svc', svc_pipeline),
        ('rf', rf),
        ('hgb', hgb)
    ]
    
    # Use a simple LogisticRegression as the meta-learner
    # StratifiedKFold ensures class proportions are maintained in internal CV
    clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        stack_method='predict_proba',
        n_jobs=1
    )
    
    # Fit the model
    clf.fit(X_train, y_train)
    
    # Predict labels for the test set
    return clf.predict(X_test)
