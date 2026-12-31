import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, ConstantKernel
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor combining Gaussian Process, Support Vector Regression, 
    HistGradientBoosting, and RandomForest. This ensemble is designed to be robust 
    for small datasets with low dimensionality by leveraging diverse model biases.
    """
    
    # Kernel for Gaussian Process: RationalQuadratic kernel handles different 
    # length scales better than Matern in some scenarios.
    gp_kernel = ConstantKernel(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + WhiteKernel(noise_level=1e-2)
    
    # Base estimators for the stack
    estimators = [
        ('gpr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42))
        ])),
        ('svr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(C=10.0, epsilon=0.1, kernel='rbf', gamma='scale'))
        ])),
        ('hgb', HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=42
        )),
        ('rf', RandomForestRegressor(
            n_estimators=200,
            max_depth=7,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1
        ))
    ]
    
    # StackingRegressor uses cross-validation to train the meta-learner.
    # RidgeCV is used as the final estimator to weight the base models robustly.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the stacked model on the training data
    stack.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return stack.predict(X_test)
