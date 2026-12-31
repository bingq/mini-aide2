import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble of ExtraTrees, Spline-Ridge, and Gaussian Process Regression
    optimized for small datasets and execution speed.
    """
    n_features = X_train.shape[1]
    
    # Base model 1: Gaussian Process Regression
    # Reduced n_restarts_optimizer to prevent timeout while maintaining ARD benefits.
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=Matern(length_scale=np.ones(n_features), nu=1.5) + 
                   WhiteKernel(noise_level=0.1),
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=42
        ))
    ])
    
    # Base model 2: Spline Ridge Regression
    # Captures non-linear relationships using additive splines.
    spline_ridge = Pipeline([
        ('spline', SplineTransformer(n_knots=5, degree=3, knots='quantile', include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # Base model 3: Extra Trees Regressor
    # Highly robust to noise and faster than Gradient Boosting for small N.
    et = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # Define the stacking ensemble
    # RidgeCV as a meta-learner provides a stable weighted average.
    stack = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('spline_ridge', spline_ridge),
            ('et', et)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the stacking model
    stack.fit(X_train, y_train)
    
    # Return the predictions
    return stack.predict(X_test)
