import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor on the provided training data and returns predictions for the test data.
    
    The ensemble combines:
    1. Gaussian Process Regressor with a Matern and WhiteKernel for noise modeling.
    2. HistGradientBoostingRegressor with conservative depth to prevent overfitting.
    3. RidgeCV for robust linear modeling.
    
    A RidgeCV meta-learner is used to combine the predictions.
    """
    
    # Define the GPR kernel: Constant * Matern + WhiteKernel
    # This allows the model to learn the signal scale, length scale, and noise level.
    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))

    # Base estimators for the stacking ensemble
    estimators = [
        (
            'gpr', 
            make_pipeline(
                StandardScaler(), 
                GaussianProcessRegressor(
                    kernel=gpr_kernel, 
                    n_restarts_optimizer=10, 
                    normalize_y=True, 
                    random_state=42
                )
            )
        ),
        (
            'hgbr', 
            HistGradientBoostingRegressor(
                max_iter=150, 
                learning_rate=0.05, 
                max_depth=4, 
                min_samples_leaf=10,
                random_state=42
            )
        ),
        (
            'ridge', 
            make_pipeline(StandardScaler(), RidgeCV())
        )
    ]
    
    # Meta-learner to combine base learner predictions
    meta_learner = RidgeCV()
    
    # Initialize and fit the stacking regressor
    model = StackingRegressor(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1  # Ensure single-core execution as per constraints
    )
    
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
