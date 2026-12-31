import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble optimized for small tabular datasets.
    Combines Gaussian Process, Kernel Ridge, and Gradient Boosting.
    """
    
    # 1. Gaussian Process Regressor Pipeline
    # Using a Matern kernel (nu=1.5) which is less smooth than RBF, often better for real data.
    gpr_kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=np.ones(X_train.shape[1]), nu=1.5) + 
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    )
    gpr_model = make_pipeline(
        QuantileTransformer(n_quantiles=min(len(X_train), 500), output_distribution='normal', random_state=42),
        GaussianProcessRegressor(
            kernel=gpr_kernel, 
            alpha=1e-10, 
            n_restarts_optimizer=5, 
            random_state=42
        )
    )

    # 2. Kernel Ridge Pipeline
    # Provides a different regularization approach to non-linear mapping.
    krr_model = make_pipeline(
        StandardScaler(),
        KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05)
    )

    # 3. HistGradientBoosting Pipeline
    # Good at capturing localized patterns that global kernels might miss.
    hgb_model = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(
            max_depth=4, 
            learning_rate=0.05, 
            max_iter=100, 
            l2_regularization=1.0,
            random_state=42
        )
    )

    # 4. Stacking Ensemble
    # Use RidgeCV as the final estimator to learn how to best combine predictions.
    estimators = [
        ('gpr', gpr_model),
        ('krr', krr_model),
        ('hgb', hgb_model)
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1 # Ensure single-core usage as per constraints
    )

    # Wrap the ensemble in a TransformedTargetRegressor to normalize the target variable.
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
