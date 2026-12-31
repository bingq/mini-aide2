import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Base learners for the stacking ensemble
    base_learners = [
        ('gbr', GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=4, subsample=0.8, random_state=42)),
        ('hgbr', HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_depth=5, l2_regularization=1.0, random_state=42)),
        ('rf', RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('et', ExtraTreesRegressor(n_estimators=400, max_depth=10, min_samples_leaf=1, random_state=42, n_jobs=-1)),
        ('svr', SVR(C=15, epsilon=0.05, kernel='rbf')),
        ('knn', KNeighborsRegressor(n_neighbors=7, weights='distance'))
    ]

    # Final meta-estimator
    final_estimator = RidgeCV(alphas=np.logspace(-3, 3, 10))

    # Stacking Regressor
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=-1
    )

    # Preprocessing pipeline: 
    # 1. QuantileTransformer to normalize feature distributions
    # 2. PolynomialFeatures to capture interactions
    # 3. StandardScaler to ensure features are on the same scale for SVR/KNN/Ridge
    pipeline = Pipeline([
        ('quantile', QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(len(X_train), 500))),
        ('poly', PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', stacking_model)
    ])

    # Fit the model
    pipeline.fit(X_train, y_train)

    # Predict on the test set
    predictions = pipeline.predict(X_test)

    return predictions
