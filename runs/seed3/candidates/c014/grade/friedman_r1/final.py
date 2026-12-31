import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble featuring Gaussian Process Regression 
    and Polynomial Ridge regression to achieve high R^2 on small tabular datasets.
    """
    # Gaussian Process Regressor: Highly effective for small N, small D datasets.
    # Using Matern kernel (nu=2.5) for a smoother fit than nu=1.5.
    # Adjusted noise_level_bounds to handle cleaner data and reduce convergence warnings.
    gpr_kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * 
                  Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) + 
                  WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-6, 1e1)))
    
    gpr = make_pipeline(
        StandardScaler(), 
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, random_state=42)
    )
    
    # HistGradientBoosting: Efficient and robust gradient boosting implementation.
    hgb = HistGradientBoostingRegressor(
        max_iter=250, 
        max_depth=5, 
        learning_rate=0.05, 
        l2_regularization=1.0,
        random_state=42
    )
    
    # ExtraTrees: Reduces variance by using random splits, excellent for small data.
    et = ExtraTreesRegressor(
        n_estimators=500, 
        max_depth=12, 
        min_samples_leaf=2, 
        random_state=42, 
        n_jobs=1
    )
    
    # Polynomial Ridge: Captures linear and quadratic interactions.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )

    # Stacking ensemble to combine the strengths of GPR, Trees, and Polynomial Linear models.
    stack = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('hgb', hgb),
            ('et', et),
            ('poly_ridge', poly_ridge)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 15)),
        cv=5,
        n_jobs=1
    )

    # Fit the ensemble on the training data.
    stack.fit(X_train, y_train)

    # Generate predictions for the test set.
    return stack.predict(X_test)
