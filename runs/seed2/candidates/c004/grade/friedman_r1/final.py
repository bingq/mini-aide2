import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor ensemble optimized for small datasets.
    Combines HistGradientBoosting, ExtraTrees, RandomForest, SVR, Spline Ridge, 
    Bayesian Ridge, KNN, Kernel Ridge, and Gaussian Process Regression.
    """
    
    # 1. HistGradientBoosting: Robust gradient boosting for tabular data.
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=1.0,
        random_state=42
    )
    
    # 2. ExtraTreesRegressor: High randomization to reduce variance on small samples.
    et = ExtraTreesRegressor(
        n_estimators=450,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )

    # 3. RandomForestRegressor: Standard bagging approach.
    rf = RandomForestRegressor(
        n_estimators=450,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1
    )
    
    # 4. SVR: Non-linear kernel-based regression.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.01, kernel='rbf', gamma='scale')
    )
    
    # 5. Spline Ridge: Captures non-linearities using B-splines.
    spline_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3),
        RidgeCV(alphas=np.logspace(-2, 4, 20))
    )

    # 6. Bayesian Ridge: Linear regression with adaptive regularization.
    br = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        BayesianRidge()
    )

    # 7. KNN: Local pattern recognition.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # 8. Kernel Ridge: Efficient non-linear regression.
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(alpha=0.5, kernel='rbf', gamma=0.02)
    )

    # 9. Gaussian Process Regressor: Matern kernel (nu=2.5) for smooth function approximation.
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + 
                   WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0)),
            n_restarts_optimizer=10,
            random_state=42
        )
    )

    # Base estimators for the stack.
    estimators = [
        ('hgb', hgb),
        ('et', et),
        ('rf', rf),
        ('svr', svr),
        ('spline_ridge', spline_ridge),
        ('br', br),
        ('knn', knn),
        ('krr', krr),
        ('gpr', gpr)
    ]
    
    # Meta-learner: RidgeCV wrapped in a pipeline with StandardScaler.
    # This is critical because passthrough=True mixes raw features and predictions.
    final_est = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 25))
    )

    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=final_est,
        cv=5,
        passthrough=True,
        n_jobs=1
    )

    # TransformedTargetRegressor with Yeo-Johnson to handle target skewness.
    regressor = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )

    # Fit the ensemble on the training data.
    regressor.fit(X_train, y_train)
    
    # Generate predictions for the test set.
    return regressor.predict(X_test)
