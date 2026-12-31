import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Define a diverse set of base learners for the stacking ensemble
    base_learners = [
        ('gbr', GradientBoostingRegressor(loss='huber', n_estimators=250, max_depth=4, random_state=42)),
        ('rf', RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)),
        ('hgbr', HistGradientBoostingRegressor(max_iter=300, max_depth=5, random_state=42)),
        ('etr', ExtraTreesRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)),
        ('mlp', make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(100, 50), alpha=0.05, max_iter=1000, random_state=42))),
        ('knn', make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights='distance'))),
        ('svr', make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1, kernel='rbf'))),
        ('poly_ridge', make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0)))
    ]

    # Use RidgeCV as the final estimator to combine predictions
    # RidgeCV performs internal cross-validation to find the best alpha
    stacking_regressor = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=-1
    )

    # Fit the ensemble on the training data
    stacking_regressor.fit(X_train, y_train)

    # Generate predictions for the test set
    predictions = stacking_regressor.predict(X_test)

    return predictions
