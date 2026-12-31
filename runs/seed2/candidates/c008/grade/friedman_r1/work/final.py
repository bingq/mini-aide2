import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.ensemble import StackingRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
try:
    from sklearn.preprocessing import SplineTransformer
except ImportError:
    from sklearn.preprocessing import KBinsDiscretizer as SplineTransformer

from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined Stacking Ensemble with Gaussian Process and Non-linear features.
    
    Strategy:
    1. SVR (RBF Kernel): Captures smooth non-linear relationships.
    2. Polynomial Ridge: Captures quadratic interactions.
    3. Spline Ridge: Models local non-linearities using B-splines.
    4. Gaussian Process Regressor: Effective for small datasets, captures complex kernels.
    5. StackingRegressor: Combines models using RidgeCV with passthrough=True.
    6. TransformedTargetRegressor: Normalizes the target using Yeo-Johnson.
    """
    
    # Base Model 1: SVR with RBF Kernel
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=20.0, epsilon=0.05, gamma='scale'))
    ])
    
    # Base Model 2: Polynomial Ridge
    poly_ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # Base Model 3: Spline Ridge
    spline_ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('spline', SplineTransformer(n_knots=5, degree=3)), 
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # Base Model 4: Gaussian Process Regressor
    # Kernel: Constant * RBF + WhiteKernel (to handle noise)
    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    gpr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, random_state=42))
    ])
    
    # Define the Stacking Ensemble
    estimators = [
        ('svr', svr_pipe),
        ('poly_ridge', poly_ridge_pipe),
        ('spline_ridge', spline_ridge_pipe),
        ('gpr', gpr_pipe)
    ]
    
    # Meta-learner: RidgeCV
    # passthrough=True allows the meta-learner to see original features, 
    # which helps in small-data regimes to regularize the ensemble weights.
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        passthrough=True,
        n_jobs=1
    )
    
    # Wrap the ensemble in a target transformer using Yeo-Johnson
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
