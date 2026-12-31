import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RationalQuadratic
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a stacked ensemble of GPR, Bayesian Ridge, Spline Ridge, and HistGradientBoosting
    to maximize R^2 on a 10-feature dataset.
    """
    
    # Model 1: Gaussian Process Regression
    # Matern + RationalQuadratic kernels capture both local smoothness and multi-scale variations.
    gpr_kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * 
                  (Matern(length_scale=1.0, nu=1.5) + RationalQuadratic(length_scale=1.0, alpha=0.1)) + 
                  WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1)))
    
    model_gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, random_state=42)
    )

    # Model 2: Bayesian Ridge Regression
    # Robust linear model that automatically tunes regularization.
    model_br = make_pipeline(
        StandardScaler(),
        BayesianRidge(max_iter=1000, tol=1e-3)
    )

    # Model 3: Spline Ridge Regression
    # Captures non-linear trends using B-splines basis expansion.
    model_spline = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )

    # Model 4: Histogram-based Gradient Boosting
    # Tree-based model to capture complex interactions.
    model_hgb = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=3,
        min_samples_leaf=20,
        learning_rate=0.05,
        random_state=42
    )

    # Combine models using a Stacking Regressor.
    # RidgeCV as a final estimator learns the optimal combination weights.
    estimators = [
        ('gpr', model_gpr),
        ('br', model_br),
        ('spline', model_spline),
        ('hgb', model_hgb)
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5
    )

    # Use TransformedTargetRegressor to scale the target variable.
    regressor = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )

    # Fit the ensemble on the training data
    regressor.fit(X_train, y_train)

    # Generate and return predictions
    return regressor.predict(X_test)
