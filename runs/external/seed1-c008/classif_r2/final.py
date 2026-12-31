import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingClassifier on the provided training data and returns predictions for X_test.
    The ensemble combines Random Forest, Gradient Boosting, and SVM to handle the small
    tabular dataset effectively.
    """
    # Define base learners with robust default parameters
    # Random Forest: Good for capturing non-linear interactions with low risk of extreme overfitting
    rf = RandomForestClassifier(
        n_estimators=200, 
        max_depth=8, 
        min_samples_leaf=4, 
        random_state=42
    )
    
    # HistGradientBoosting: Efficient and often superior for tabular data
    hgb = HistGradientBoostingClassifier(
        max_iter=100, 
        learning_rate=0.05, 
        max_depth=5, 
        random_state=42
    )
    
    # SVC: Effective in high-dimensional spaces and small datasets; requires scaling
    svc = make_pipeline(
        StandardScaler(),
        SVC(C=1.0, kernel='rbf', probability=True, random_state=42)
    )
    
    # Logistic Regression: Provides a strong linear baseline; requires scaling
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    )

    # Define the Stacking Classifier
    # Using LogisticRegression as the final estimator to blend probabilities
    estimators = [
        ('rf', rf),
        ('hgb', hgb),
        ('svc', svc),
        ('lr', lr)
    ]
    
    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, random_state=42),
        cv=5,
        n_jobs=1  # Ensure single-core usage as per constraints
    )

    # Fit the model
    stacking_clf.fit(X_train, y_train)

    # Generate predictions
    predictions = stacking_clf.predict(X_test)
    
    return predictions
