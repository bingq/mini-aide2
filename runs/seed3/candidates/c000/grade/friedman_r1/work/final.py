import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, RationalQuadratic, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust StackingRegressor using an optimized Gaussian Process (Matern * RationalQuadratic), 
    Polynomial Ridge, Gradient Boosting, and SVR to achieve high R^2 on small tabular data.
    """
    
    # 1. Gaussian Process: Excellent for small datasets (n=500)
    # Combining Matern and RationalQuadratic kernels to capture multi-scale patterns.
    # RationalQuadratic alpha_bounds are widened to avoid convergence issues.
    gpr_kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * 
                  Matern(length_scale=1.0, nu=2.5) * 
                  RationalQuadratic(length_scale=1.0, alpha=1.0, alpha_bounds=(1e-5, 1e8)) + 
                  WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e-1)))
    
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel,
            random_state=42,
            normalize_y=True,
            n_restarts_optimizer=5
        )
    )
    
    # 2. Ridge with Polynomial Features: Captures quadratic interactions linearly.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 20))
    )
    
    # 3. GradientBoostingRegressor: Captures complex non-linearities iteratively.
    gbr = GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
    
    # 4. Support Vector Regression: Robust to noise and effective in low dimensions.
    # Parameters tuned for a balance between precision and generalization on small N.
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=14.0, epsilon=0.06, gamma='scale')
    )
    
    # Define the stacking ensemble.
    # RidgeCV as the final_estimator blends predictions by learning their relative importance.
    stack = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('poly_ridge', poly_ridge),
            ('gbr', gbr),
            ('svr', svr)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 4, 15)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble on the training data.
    stack.fit(X_train, y_train)
    
    # Return predictions for the test set.
    return stack.predict(X_test)
