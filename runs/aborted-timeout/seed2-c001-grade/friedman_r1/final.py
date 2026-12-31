import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor, 
    RandomForestRegressor,
    StackingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_test):
    """
    Trains a stacked ensemble of HistGradientBoosting, Extra Trees, Random Forest, 
    SVR, Polynomial Ridge, and Gaussian Process Regression with a scaled RidgeCV meta-learner.
    """
    # 1. HistGradientBoosting: Robust gradient boosting
    hgbr = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        l2_regularization=2.0,
        random_state=42
    )

    # 2. Extra Trees: High randomization to reduce variance
    et = ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        bootstrap=True,
        random_state=42,
        n_jobs=1
    )

    # 3. Random Forest: Standard bagging
    rf = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=42,
        n_jobs=1
    )

    # 4. SVR: Effective for low-dimensional non-linear spaces
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=20, epsilon=0.01, gamma='scale')
    )

    # 5. Gaussian Process Regressor: Optimized kernel for small N
    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel,
            n_restarts_optimizer=10,
            random_state=42
        )
    )

    # 6. Linear component with Interaction Terms
    ridge_poly = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=False),
        RidgeCV(alphas=np.logspace(-2, 4, 30))
    )

    # 7. Combine models using a StackingRegressor
    estimators = [
        ('hgbr', hgbr),
        ('et', et),
        ('rf', rf),
        ('svr', svr),
        ('gpr', gpr),
        ('ridge_poly', ridge_poly)
    ]
    
    # Using a Pipeline of StandardScaler and RidgeCV as meta-learner.
    # Scaling is crucial because passthrough=True mixes raw features and predictions.
    final_meta = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 20))
    )

    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=final_meta,
        cv=5,
        n_jobs=1,
        passthrough=True
    )

    # 8. Fit and predict
    stack.fit(X_train, y_train)
    return stack.predict(X_test)
