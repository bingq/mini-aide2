import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor with target scaling, combining Gaussian Process, 
    Extra Trees, HistGradientBoosting, SVR, and Nystroem-based Ridge regression.
    """
    
    # Model 1: Gaussian Process Regression
    # Matern kernel (nu=2.5) provides a smooth fit. 
    # Increased noise level in WhiteKernel for better regularization on small N.
    gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.2)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel, 
            n_restarts_optimizer=3, 
            normalize_y=True, 
            random_state=42
        )
    )
    
    # Model 2: Extra Trees Regressor
    # Effective at reducing variance on small datasets.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_features=0.7,
        min_samples_leaf=1,
        min_samples_split=4,
        random_state=42,
        n_jobs=1
    )
    
    # Model 3: HistGradientBoostingRegressor
    # Captures additive non-linear structures.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=1.0,
        random_state=42
    )
    
    # Model 4: Nystroem + RidgeCV
    # Approximates an RBF kernel mapping for linear Ridge regression.
    nystroem_ridge = make_pipeline(
        StandardScaler(),
        Nystroem(kernel='rbf', n_components=250, random_state=42),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )

    # Model 5: Support Vector Regression (SVR)
    # Robust kernel-based approach.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=20.0, epsilon=0.01, kernel='rbf', gamma='scale')
    )
    
    # Stacking: Combine base learners using RidgeCV as the meta-regressor.
    base_estimators = [
        ('gpr', gpr),
        ('et', et),
        ('hgb', hgb),
        ('nystroem', nystroem_ridge),
        ('svr', svr)
    ]
    
    stack = StackingRegressor(
        estimators=base_estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the ensemble in a TransformedTargetRegressor to standardize the target y.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
