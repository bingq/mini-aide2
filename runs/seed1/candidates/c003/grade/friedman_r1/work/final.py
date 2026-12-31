import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    StackingRegressor
)
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, QuantileTransformer, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust ensemble using StackingRegressor with Gaussian Process and 
    Tree-based models, optimized for small datasets.
    """
    
    # Define a Gaussian Process Regressor with a Matern kernel
    gp_model = Pipeline([
        ('scaler', StandardScaler()),
        ('gp', GaussianProcessRegressor(
            kernel=1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=42
        ))
    ])

    # ExtraTrees is often more robust than RandomForest on small datasets
    et_model = ExtraTreesRegressor(
        n_estimators=500, 
        max_depth=12, 
        min_samples_split=5, 
        random_state=42, 
        n_jobs=1
    )

    # HistGradientBoosting for efficient non-linear modeling
    hgb_model = HistGradientBoostingRegressor(
        max_iter=400, 
        learning_rate=0.04, 
        max_depth=6, 
        l2_regularization=1.5,
        random_state=42
    )

    # Linear model with interactions and quantile transformation
    poly_linear = Pipeline([
        ('quantile', QuantileTransformer(output_distribution='normal', random_state=42)),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True)),
        ('ridge', RidgeCV())
    ])

    # Combine models in a stack
    base_learners = [
        ('gp', gp_model),
        ('et', et_model),
        ('hgb', hgb_model),
        ('poly_linear', poly_linear)
    ]

    # Use LassoCV as final estimator to select the most important base learners
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=LassoCV(cv=5),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor to handle target distribution
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=QuantileTransformer(output_distribution='normal', random_state=42)
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Predict for the test set
    predictions = model.predict(X_test)
    
    return predictions
