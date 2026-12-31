import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a VotingClassifier on the provided training data and returns predictions for the test set.
    
    Args:
        X_train: Training features (n_samples, 20).
        y_train: Training labels (n_samples,).
        X_test: Test features (n_samples, 20).
        
    Returns:
        numpy.ndarray: Predicted class labels for X_test.
    """
    # Define base models for the ensemble
    # 1. Random Forest: Robust to noise and outliers
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=4,
        random_state=42
    )
    
    # 2. HistGradientBoosting: Efficient and often more accurate on small-to-medium datasets
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    )
    
    # 3. SVC: Good for non-linear boundaries; requires scaling
    svc_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', C=1.0, probability=True, random_state=42))
    ])
    
    # Combine models using a soft voting classifier
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('hgb', hgb),
            ('svc', svc_pipe)
        ],
        voting='soft'
    )
    
    # Fit the ensemble on the training data
    ensemble.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = ensemble.predict(X_test)
    
    return predictions
