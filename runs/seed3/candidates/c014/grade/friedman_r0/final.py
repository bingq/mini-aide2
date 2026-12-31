import numpy as np
from sklearn.ensemble import VotingRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Advanced ensemble for small tabular datasets (N=500, 10 features).
    Combines GPR, SVR, and a stacked sub-ensemble of HGB and Polynomial Ridge.
    """
    
    # 1. Gaussian Process Regressor
    # Matern nu=1.5 for flexibility. ARD enabled. 
    # Increased bounds to handle irrelevant features (large length scales).
    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(X_train.shape[1]), 
        length_scale_bounds=(1e-2, 1e6), 
        nu=1.5
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', GaussianProcessRegressor(
            kernel=gpr_kernel, 
            n_restarts_optimizer=3, 
            random_state=42
        ))
    ])
    
    # 2. Support Vector Regression (SVR)
    # RBF kernel with tuned parameters for small-sample robustness.
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=20.0, epsilon=0.05, gamma='scale'))
    ])
    
    # 3. Stacked Sub-Ensemble (HGB + Poly Ridge)
    # Combines tree-based interactions with explicit quadratic terms.
    hgb = HistGradientBoostingRegressor(
        max_iter=100, max_depth=4, learning_rate=0.08, random_state=42
    )
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, interaction_only=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 15)))
    ])
    
    stacked_sub = StackingRegressor(
        estimators=[
            ('hgb', hgb),
            ('poly_ridge', poly_ridge)
        ],
        final_estimator=RidgeCV(),
        cv=5
    )
    
    # Combine all components using a VotingRegressor.
    # Weights favor the high-performing GPR and SVR.
    ensemble = VotingRegressor(
        estimators=[
            ('gpr', gpr),
            ('svr', svr),
            ('stacked', stacked_sub)
        ],
        weights=[1.3, 1.0, 0.7]
    )
    
    # Use TransformedTargetRegressor to standardize the target variable.
    model = TransformedTargetRegressor(
        regressor=ensemble,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data.
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return model.predict(X_test)
