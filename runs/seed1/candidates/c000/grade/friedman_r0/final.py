import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble of Gaussian Process (Matern nu=2.5), Spline-based Ridge, 
    Polynomial Ridge, and HistGradientBoosting using a StackingRegressor.
    """
    # 1. Gaussian Process: Matern kernel with nu=2.5 for smoother non-linearities.
    # n_restarts_optimizer=5 provides a good balance for the 60s time limit.
    gp_kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) +
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
    )
    
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gp', GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42))
    ])

    # 2. Spline Ridge: Captures local additive non-linearities.
    spline_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('spline', SplineTransformer(n_knots=5, degree=3, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])

    # 3. Polynomial Ridge: Explicitly captures global linear and quadratic interactions.
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])

    # 4. HistGradientBoosting: Captures complex non-linear feature interactions.
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=4,
        learning_rate=0.03,
        l2_regularization=2.0,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42
    )

    # Define the stacking ensemble
    estimators = [
        ('gpr', gpr),
        ('spline_ridge', spline_ridge),
        ('poly_ridge', poly_ridge),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final aggregator (meta-learner) for stability.
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )

    # Wrap the entire stack in a TransformedTargetRegressor to scale the target y.
    # This ensures the base models operate on a standardized target distribution.
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
