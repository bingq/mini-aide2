import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor combining GPR, SVR, Polynomial Ridge, and 
    HistGradientBoosting with a PowerTransformer target wrapper.
    """
    
    # Model 1: Gaussian Process Regression
    # Optimized for small datasets. Using a combination of Constant and Matern kernels.
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1)),
            n_restarts_optimizer=10,
            random_state=42
        ))
    ])

    # Model 2: Polynomial Ridge Regression
    # Captures quadratic interactions between the 10 features.
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])

    # Model 3: Support Vector Regression
    # Effective for non-linear mapping in small-to-medium datasets.
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', C=20.0, epsilon=0.01, gamma='scale'))
    ])

    # Model 4: HistGradientBoosting
    # Robust tree-based model to capture complex non-linearities.
    hgb = Pipeline([
        ('hgb', HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=5.0,
            min_samples_leaf=15,
            random_state=42
        ))
    ])

    # Define the Stacking Regressor
    # LassoCV as meta-learner helps in selecting the most reliable base models.
    stacking_model = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('poly_ridge', poly_ridge),
            ('svr', svr),
            ('hgb', hgb)
        ],
        final_estimator=LassoCV(cv=5),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor with PowerTransformer (Yeo-Johnson).
    # This is generally more stable than QuantileTransformer for N=500.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return the predictions for the test set
    return model.predict(X_test)
