import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    StackingRegressor
)
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust StackingRegressor with diverse base learners and target transformation.
    Optimized for small tabular datasets with 10 features.
    """
    
    # Define base estimators for the stack
    estimators = [
        ('hgb', HistGradientBoostingRegressor(
            max_iter=250, max_depth=4, learning_rate=0.05, random_state=42, l2_regularization=1.0
        )),
        ('et', ExtraTreesRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=1
        )),
        ('rf', RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1
        )),
        ('svr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(C=10.0, epsilon=0.1, kernel='rbf'))
        ])),
        ('knn', Pipeline([
            ('scaler', StandardScaler()),
            ('model', KNeighborsRegressor(n_neighbors=7, weights='distance'))
        ])),
        ('mlp', Pipeline([
            ('scaler', StandardScaler()),
            ('model', MLPRegressor(
                hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True, 
                validation_fraction=0.1, random_state=42
            ))
        ])),
        ('poly_ridge', Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=2, interaction_only=True)),
            ('model', Ridge(alpha=10.0))
        ]))
    ]
    
    # Meta-learner to combine base learner predictions
    final_estimator = RidgeCV(alphas=np.logspace(-2, 2, 10))
    
    # Stacking Regressor
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Predict on test data
    predictions = model.predict(X_test)
    
    return predictions
