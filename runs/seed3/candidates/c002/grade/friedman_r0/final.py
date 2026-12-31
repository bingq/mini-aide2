import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor ensemble using Gaussian Process, 
    Polynomial Ridge, and Gradient Boosting models.
    """
    # 1. Gaussian Process: Excellent for small N, D datasets.
    # Matern kernel (nu=1.5) is a good balance between RBF and absolute exponential.
    gp_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-1)
    model_gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42)
    )
    
    # 2. Polynomial Ridge: Captures quadratic interactions explicitly.
    model_poly = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 20))
    )
    
    # 3. HistGradientBoosting: Captures non-linearities and interactions.
    # We use a small learning rate and shallow trees for the small dataset.
    model_hgb = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=3,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42
    )
    
    # Define the stacking ensemble
    estimators = [
        ('gp', model_gp),
        ('poly', model_poly),
        ('hgb', model_hgb)
    ]
    
    # Use TransformedTargetRegressor to ensure target scaling doesn't bias the Ridge meta-learner
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Return the predictions for the test set
    return model.predict(X_test)
