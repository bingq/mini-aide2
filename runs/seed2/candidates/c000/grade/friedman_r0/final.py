import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor ensemble using HistGradientBoosting, 
    Polynomial Ridge (degree 3), SVR, KernelRidge, and Gaussian Process Regression.
    The ensemble leverages diverse models to maximize R^2 on small tabular datasets.
    """
    
    # 1. Gradient Boosting: Captures non-linearities and handles tabular data well.
    hgb = Pipeline([
        ('scaler', StandardScaler()),
        ('model', HistGradientBoostingRegressor(
            max_iter=300, 
            max_depth=4, 
            learning_rate=0.035, 
            random_state=42,
            l2_regularization=1.2
        ))
    ])

    # 2. Polynomial Ridge: Captures higher-order interactions (degree 3).
    # RidgeCV handles the regularization for the increased feature space (286 features).
    poly_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=3, interaction_only=False)),
        ('model', RidgeCV(alphas=np.logspace(-2, 4, 20)))
    ])

    # 3. Support Vector Regression: Effective for small datasets with RBF kernel.
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=25.0, epsilon=0.02, gamma='scale'))
    ])

    # 4. Kernel Ridge: Provides a different regularization approach to kernel methods.
    krr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KernelRidge(kernel='rbf', alpha=0.2, gamma=0.03))
    ])

    # 5. Gaussian Process Regressor: Adds a probabilistic smoothing perspective.
    # Using a Matern kernel (nu=1.5) for moderate smoothness and explicit noise handling.
    gpr_kernel = C(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.2)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=0, random_state=42))
    ])

    # Define the Stacking Ensemble
    estimators = [
        ('hgb', hgb),
        ('poly_ridge', poly_ridge),
        ('svr', svr),
        ('krr', krr),
        ('gpr', gpr)
    ]
    
    # RidgeCV as meta-learner to combine base predictions robustly.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor to scale the target y.
    # Scaling y is critical for the convergence and performance of SVR, KRR, and GPR.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Generate predictions for the test set
    return model.predict(X_test)
