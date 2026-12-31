import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RationalQuadratic
from sklearn.preprocessing import StandardScaler, SplineTransformer, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an enhanced StackingRegressor ensemble with Spline-based Ridge, SVR, 
    ExtraTrees, HistGradientBoosting, and Gaussian Process Regression.
    Uses RidgeCV as a stable meta-learner and PowerTransformer for target normalization.
    """
    
    # 1. Spline-based Ridge: Captures smooth non-linear relationships.
    spline_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=10, degree=3, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # 2. Support Vector Regression: Robust non-linear modeling.
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=25.0, epsilon=0.04, gamma='scale')
    )

    # 3. Extra Trees: Randomized trees to minimize variance.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=1,
        max_features=0.8,
        random_state=42,
        n_jobs=1
    )

    # 4. HistGradientBoosting: Captures complex gradient-based interactions.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        l2_regularization=1.5,
        random_state=42
    )

    # 5. Gaussian Process Regressor: Non-parametric modeling with a multi-scale kernel.
    gpr_kernel = (ConstantKernel(1.0) * 
                  (Matern(length_scale=1.0, nu=2.5) + RationalQuadratic(length_scale=1.0, alpha=0.1)) + 
                  WhiteKernel(noise_level=0.1))
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel,
            normalize_y=True,
            alpha=1e-9,
            random_state=42
        )
    )

    # Define the Stacking Regressor
    # RidgeCV as final_estimator provides a stable weighted average of diverse base learners.
    stack = StackingRegressor(
        estimators=[
            ('spline_ridge', spline_ridge),
            ('svr', svr),
            ('et', et),
            ('hgb', hgb),
            ('gpr', gpr)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 20)),
        cv=5,
        n_jobs=1
    )

    # Wrap the stack in a TransformedTargetRegressor to stabilize target variance.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return predictions for the test set
    return model.predict(X_test)
