import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor with a diverse set of learners including Gaussian Process 
    and Polynomial Ridge regression, optimized for small datasets.
    """
    
    # Define kernels for Gaussian Process Regression
    # Matern kernel is often more robust than RBF for tabular data
    gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1)

    # Define base learners
    base_learners = [
        ('et', ExtraTreesRegressor(n_estimators=250, random_state=42, n_jobs=1)),
        ('hgb', HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42)),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(kernel=gpr_kernel, alpha=0.1, n_restarts_optimizer=5, random_state=42)
        )),
        ('poly_ridge', make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, interaction_only=False),
            RidgeCV(alphas=np.logspace(-3, 3, 10))
        )),
        ('svr', make_pipeline(
            StandardScaler(),
            SVR(C=20.0, epsilon=0.05, kernel='rbf')
        ))
    ]
    
    # Use RidgeCV as the final estimator for robust meta-learning.
    # cv=10 is used to get better out-of-fold estimates on this small dataset.
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=10,
        n_jobs=1
    )
    
    # Fit the ensemble model
    stacking_model.fit(X_train, y_train)
    
    # Generate predictions
    predictions = stacking_model.predict(X_test)
    
    return predictions
