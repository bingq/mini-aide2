import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, StackingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a stacking ensemble on (X_train, y_train) and returns predictions for X_test.
    Optimized for a small dataset (500 rows, 10 features).
    """
    
    # Define base estimators for the stack
    # 1. Gradient Boosting with conservative parameters
    gb = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
    )
    
    # 2. Histogram-based Gradient Boosting (fast and robust)
    hgb = HistGradientBoostingRegressor(
        max_iter=200, max_depth=4, l2_regularization=1.0, random_state=42
    )
    
    # 3. Support Vector Regression with RBF kernel
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=10.0, epsilon=0.1, kernel='rbf'))
    ])
    
    # 4. Gaussian Process Regressor (Excellent for small N, small D)
    # Using Matern kernel which is a generalization of RBF
    gpr_kernel = 1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, alpha=0.0, random_state=42))
    ])

    # Define the stacking ensemble
    estimators = [
        ('gb', gb),
        ('hgb', hgb),
        ('svr', svr),
        ('gpr', gpr)
    ]
    
    # Final meta-learner
    final_estimator = RidgeCV(alphas=np.logspace(-3, 3, 10))
    
    # Create the pipeline with interaction features
    # Interaction_only=True prevents the feature space from exploding (10 -> 55 features)
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('scaler', StandardScaler()),
        ('stack', StackingRegressor(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=5,
            n_jobs=1
        ))
    ])
    
    # Fit and predict
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    return predictions
