import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    # Define kernels for Gaussian Process
    # Matern kernel is a generalization of RBF and often works better for real-world data
    gp_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)

    # Base estimators for the stack
    estimators = [
        ('ridge', Pipeline([
            ('scaler', StandardScaler()),
            ('power', PowerTransformer(method='yeo-johnson')),
            ('model', RidgeCV(alphas=np.logspace(-3, 3, 10)))
        ])),
        ('gpr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=5, random_state=42))
        ])),
        ('hgb', HistGradientBoostingRegressor(
            max_iter=200, 
            learning_rate=0.05, 
            max_depth=5, 
            l2_regularization=1.0,
            random_state=42
        )),
        ('mlp', Pipeline([
            ('scaler', StandardScaler()),
            ('power', PowerTransformer(method='yeo-johnson')),
            ('model', MLPRegressor(
                hidden_layer_sizes=(32, 16), 
                activation='relu', 
                alpha=0.1, 
                max_iter=1000, 
                random_state=42
            ))
        ]))
    ]

    # Meta-learner to combine the predictions
    final_estimator = RidgeCV(alphas=np.logspace(-2, 2, 10))

    # Stacking Regressor
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=1
    )

    # Wrap in TransformedTargetRegressor to normalize the target distribution
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit and predict
    model.fit(X_train, y_train)
    return model.predict(X_test)
