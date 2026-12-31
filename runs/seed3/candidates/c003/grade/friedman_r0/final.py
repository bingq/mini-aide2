import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble combining Gaussian Process, RidgeCV, 
    SVR, and HistGradientBoosting to predict continuous targets.
    """
    # Gaussian Process Regressor: Highly effective for small datasets (N=500).
    # Using nu=2.5 for a smooth Matern kernel and WhiteKernel to handle noise.
    gpr_kernel = 1.0 * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(
        noise_level=1e-2, noise_level_bounds=(1e-8, 1e1)
    )
    gpr = make_pipeline(
        StandardScaler(), 
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=10, random_state=42)
    )
    
    # RidgeCV for a strong linear baseline with automatic alpha selection.
    # Scaling is essential for Ridge regularization.
    ridge = make_pipeline(
        StandardScaler(), 
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )
    
    # SVR: Excellent for small-to-medium datasets with low dimensionality.
    # It provides a different non-linear perspective using the RBF kernel.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=10.0, epsilon=0.1, kernel='rbf')
    )
    
    # HistGradientBoostingRegressor: Captures non-linear tree-based patterns.
    # We use a slightly shallower depth (max_depth=4) to prevent overfitting on N=500.
    hgb = HistGradientBoostingRegressor(
        max_iter=100, 
        max_depth=4, 
        learning_rate=0.1, 
        random_state=42,
        l2_regularization=1.0
    )
    
    # Define the stacking ensemble.
    # Base learners provide diverse perspectives: kernel-based, linear, and tree-based.
    estimators = [
        ('gpr', gpr),
        ('ridge', ridge),
        ('svr', svr),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final estimator to blend predictions robustly.
    # Stacking uses cross-validation (cv=5) to prevent the meta-learner from overfitting.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble on the training data.
    stacking_model.fit(X_train, y_train)
    
    # Return predictions for the test set.
    return stacking_model.predict(X_test)
