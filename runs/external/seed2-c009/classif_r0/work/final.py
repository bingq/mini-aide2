import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a Random Forest model with hyperparameter tuning using GridSearchCV.
    
    Args:
        X_train: numpy.ndarray of shape (500, 20)
        y_train: numpy.ndarray of shape (500,)
        X_test: numpy.ndarray of shape (300, 20)
        
    Returns:
        numpy.ndarray: Predicted class labels for X_test.
    """
    # Define a pipeline with scaling and a Random Forest classifier.
    # Random Forest is robust to feature scales, but scaling is kept for consistency.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(random_state=42))
    ])
    
    # Define a parameter grid for hyperparameter tuning.
    # Given the small dataset and 60s time limit, we focus on tree depth and count.
    param_grid = {
        'rf__n_estimators': [100, 200, 300],
        'rf__max_depth': [None, 10, 20],
        'rf__min_samples_split': [2, 5],
        'rf__max_features': ['sqrt', 'log2']
    }
    
    # Use GridSearchCV to find the best parameters based on accuracy.
    # cv=5 is standard for a dataset of this size.
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=1  # Respecting the single CPU core constraint
    )
    
    # Fit the model on the training data
    grid_search.fit(X_train, y_train)
    
    # Predict on the test data using the best estimator found
    return grid_search.predict(X_test)
