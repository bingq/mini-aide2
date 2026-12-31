import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor, 
    ExtraTreesRegressor, 
    StackingRegressor
)
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble with target transformation for improved R^2.
    Base models: HistGradientBoosting, ExtraTrees, SVR, Polynomial Ridge, and GPR.
    """
    
    # Model 1: HistGradientBoosting - robust to outliers and non-linearities
    hgb = HistGradientBoostingRegressor(
        max_iter=400,
        max_depth=4,
        learning_rate=0.04,
        l2_regularization=10.0,
        random_state=42
    )
    
    # Model 2: ExtraTreesRegressor - reduces variance through extreme randomization
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # Model 3: SVR - effective for high-dimensional mapping in small datasets
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.05, kernel='rbf')
    )
    
    # Model 4: RidgeCV with Polynomial Features - captures quadratic interactions
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 15))
    )

    # Model 5: Gaussian Process Regressor - optimized kernel for small N
    # ConstantKernel * Matern(nu=2.5) provides a smooth, scalable prior
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1),
            normalize_y=True,
            random_state=42,
            n_restarts_optimizer=3
        )
    )
    
    # Define base learners
    estimators = [
        ('hgb', hgb),
        ('et', et),
        ('svr', svr),
        ('poly_ridge', poly_ridge),
        ('gpr', gpr)
    ]
    
    # Meta-learner: RidgeCV to blend predictions linearly
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire pipeline with a target transformer
    # PowerTransformer (Yeo-Johnson) helps normalize the target distribution
    model = make_pipeline(
        StandardScaler(),
        TransformedTargetRegressor(
            regressor=stack,
            transformer=PowerTransformer(method='yeo-johnson')
        )
    )
    
    # Fit the ensemble
    model.fit(X_train, y_train)
    
    # Predict
    return model.predict(X_test)
