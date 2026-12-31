import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    An ensemble approach using StackingRegressor with Gaussian Process, 
    Gradient Boosting, and Polynomial Ridge regression.
    """
    # 1. Gaussian Process Regressor: Excellent for small N, low D datasets.
    # We use a kernel that combines a constant, RBF (radial basis function), and WhiteKernel (noise).
    gpr_kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, random_state=42))
    ])

    # 2. HistGradientBoostingRegressor: Robust non-linear model.
    # Tuned for small datasets with lower learning rate and shallow trees.
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        l2_regularization=5.0,
        min_samples_leaf=10,
        random_state=42
    )

    # 3. Polynomial Ridge: Captures linear relationships and second-order interactions.
    poly_ridge = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-2, 4, 15)))
    ])

    # Define the stack of estimators
    estimators = [
        ('gpr', gpr),
        ('hgb', hgb),
        ('poly_ridge', poly_ridge)
    ]

    # Use RidgeCV as the final aggregator (meta-learner)
    # It will learn the optimal weights for the base learners' predictions.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )

    # Fit the model on the training data
    stack.fit(X_train, y_train)

    # Return the predictions for the test set
    return stack.predict(X_test)
