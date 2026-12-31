import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, SplineTransformer, QuantileTransformer, PowerTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor wrapped in a TransformedTargetRegressor.
    Combines GPR, SVR, ExtraTrees, Spline Ridge, Kernel Ridge, and Poly-BayesianRidge.
    Uses passthrough=True to allow the meta-learner to access original features.
    """
    
    # 1. Gaussian Process Regressor: Excellent for small N.
    gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=2, random_state=42)
    )
    
    # 2. Support Vector Regressor: Robust to outliers and effective in high-dimensional spaces.
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale')
    )
    
    # 3. Extra Trees Regressor: Often more robust than Gradient Boosting on small, noisy datasets.
    et = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    )
    
    # 4. Spline Ridge: Captures smooth non-linear feature effects.
    spline_ridge = make_pipeline(
        QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=300),
        SplineTransformer(n_knots=4, degree=3, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 25))
    )

    # 5. Kernel Ridge: Laplacian kernel for robust non-linear mapping.
    krr_pipe = make_pipeline(
        StandardScaler(),
        GridSearchCV(
            KernelRidge(kernel='laplacian'),
            param_grid={'alpha': [1e-3, 1e-2, 0.1], 'gamma': np.logspace(-3, 0, 4)},
            cv=3,
            scoring='r2'
        )
    )

    # 6. Bayesian Ridge with Polynomial Features: Captures interactions with robust regularization.
    poly_bayesian = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        BayesianRidge()
    )
    
    # Define base learners for the stack
    estimators = [
        ('gpr', gpr),
        ('svr', svr),
        ('et', et),
        ('spline_ridge', spline_ridge),
        ('krr', krr_pipe),
        ('poly_bayesian', poly_bayesian)
    ]
    
    # Use StackingRegressor with passthrough=True and a RidgeCV meta-learner.
    # passthrough=True allows the meta-learner to see original features.
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 20), cv=5),
        cv=5,
        n_jobs=1,
        passthrough=True
    )
    
    # Wrap the stack in a TransformedTargetRegressor to normalize the target distribution.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
