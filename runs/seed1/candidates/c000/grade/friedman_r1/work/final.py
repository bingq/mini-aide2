import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble of Gaussian Process Regression (with ARD and Matern kernel) 
    and HistGradientBoosting. The Matern kernel (nu=2.5) provides a more flexible 
    prior than RBF for tabular data, while ARD helps in feature selection.
    """
    n_features = X_train.shape[1]
    
    # 1. Gaussian Process Regressor with ARD (Automatic Relevance Determination)
    # We use the Matern kernel (nu=2.5) which is often more robust than RBF for 
    # real-world tabular datasets.
    # Wide bounds for length_scale allow the model to effectively nullify 
    # irrelevant features by assigning them very large length scales.
    kernel = C(1.0, (1e-3, 1e5)) * Matern(
        length_scale=[1.0] * n_features, 
        length_scale_bounds=(1e-2, 1e6),
        nu=2.5
    ) + WhiteKernel(
        noise_level=1e-1, 
        noise_level_bounds=(1e-5, 1e1)
    )
    
    # n_restarts_optimizer=7 provides a balance between finding the global optimum
    # and staying within the 60-second execution limit.
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=kernel, 
            n_restarts_optimizer=7, 
            random_state=42
        )
    )
    
    # 2. HistGradientBoostingRegressor: Captures complementary step-like patterns.
    # We use a low learning rate and L2 regularization to prevent overfitting 
    # on the small 500-row dataset.
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        l2_regularization=1.0,
        random_state=42
    )
    
    # Combine the models using a VotingRegressor.
    # GPR is weighted slightly higher (1.2 vs 0.8) as it typically generalizes 
    # better on small-sample tabular data by providing a smooth prior.
    ensemble = VotingRegressor(
        estimators=[
            ('gpr', gpr),
            ('hgb', hgb)
        ],
        weights=[1.2, 0.8]
    )
    
    # Fit the ensemble on the training data
    ensemble.fit(X_train, y_train)
    
    # Return the predictions for the test set
    return ensemble.predict(X_test)
