import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    # 1. Gaussian Process: Refined kernel and optimization for small data
    # Matern nu=2.5 is twice differentiable, providing a smoother surface than nu=1.5.
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                   WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1)),
            n_restarts_optimizer=10,
            random_state=42
        )
    )
    
    # 2. HistGradientBoosting: Adjusted for small sample size to prevent overfitting
    hgb = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42
        )
    )
    
    # 3. Polynomial Ridge: Captures quadratic interactions with refined alpha search
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-4, 4, 20))
    )
    
    # Combine models using a StackingRegressor
    # Using RidgeCV as final_estimator to find the optimal blending weights
    estimators = [
        ('gp', gp),
        ('hgb', hgb),
        ('poly_ridge', poly_ridge)
    ]
    
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Use TransformedTargetRegressor to normalize the target variable
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
