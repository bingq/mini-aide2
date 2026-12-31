import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor with target transformation, combining Gaussian Process, 
    HistGradientBoosting, SVR, and Polynomial Ridge to maximize R^2.
    """
    # 1. Gaussian Process: Hybrid kernel combining Matern (local) and DotProduct (linear trend).
    # This helps the GP capture both smooth non-linearities and global slopes.
    gp_kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * 
                 (Matern(length_scale=1.0, nu=1.5) + DotProduct(sigma_0=1.0)) + 
                 WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e-1)))
    
    gp = make_pipeline(
        StandardScaler(), 
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42)
    )
    
    # 2. HistGradientBoosting: Efficient and robust gradient boosting for small-to-medium datasets.
    hgb = HistGradientBoostingRegressor(
        max_iter=200, 
        max_depth=5, 
        learning_rate=0.05, 
        l2_regularization=1.0,
        random_state=42
    )
    
    # 3. SVR: Support Vector Regression with tuned C and epsilon for better generalization.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.02, kernel='rbf', gamma='scale')
    )
    
    # 4. Polynomial Ridge: Captures quadratic interactions with automated regularization.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True),
        RidgeCV(alphas=np.logspace(-2, 4, 15))
    )

    # Stacking ensemble
    estimators = [
        ('gp', gp),
        ('hgb', hgb),
        ('svr', svr),
        ('poly_ridge', poly_ridge)
    ]
    
    # Use BayesianRidge as the final meta-learner for its robust probabilistic regularization.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=BayesianRidge(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution.
    # This helps the linear meta-learner (BayesianRidge) perform more effectively.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
