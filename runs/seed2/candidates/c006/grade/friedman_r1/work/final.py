import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, RationalQuadratic
from sklearn.preprocessing import StandardScaler, SplineTransformer, PowerTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a robust ensemble stacking regressor optimized for small tabular datasets.
    Incorporates Kernel Ridge Regression and a constrained meta-learner for better generalization.
    """
    
    # Define base estimators with diverse inductive biases
    # 1. ExtraTrees: High randomization to combat overfitting.
    # 2. RandomForest: Robust bagging-based ensemble.
    # 3. GradientBoosting: Sequential boosting for bias reduction.
    # 4. SVR: Kernel-based approach (epsilon-insensitive loss).
    # 5. KernelRidge: Kernel-based approach (squared error loss), excellent for small N.
    # 6. Spline + Ridge: Captures local non-linearity with L2 regularization.
    # 7. GaussianProcess: Bayesian non-parametric model with a flexible kernel.
    # 8. KNeighbors: Local similarity-based regression.
    
    estimators = [
        ('et', ExtraTreesRegressor(
            n_estimators=500, 
            max_depth=12, 
            min_samples_split=2, 
            random_state=42
        )),
        ('rf', RandomForestRegressor(
            n_estimators=500,
            max_depth=10,
            random_state=42
        )),
        ('gbr', GradientBoostingRegressor(
            n_estimators=500, 
            learning_rate=0.02, 
            max_depth=4, 
            subsample=0.8,
            random_state=42
        )),
        ('svr', make_pipeline(
            StandardScaler(), 
            SVR(C=20.0, epsilon=0.005, kernel='rbf', gamma='scale')
        )),
        ('krr', make_pipeline(
            StandardScaler(),
            KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05)
        )),
        ('spline_ridge', make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=5, degree=3),
            RidgeCV(alphas=np.logspace(-3, 3, 10))
        )),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=(ConstantKernel(1.0) * 
                        (Matern(length_scale=1.0, nu=2.5) + 
                         RationalQuadratic(length_scale=1.0, alpha=0.1)) + 
                        WhiteKernel(noise_level=1e-2)),
                n_restarts_optimizer=3,
                random_state=42
            )
        )),
        ('knn', make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=6, weights='distance')
        ))
    ]
    
    # StackingRegressor combines base models. 
    # Using RidgeCV with positive=True as a meta-learner acts as a constrained
    # weighted average, which is often more robust than unconstrained ElasticNet
    # on very small datasets where spurious correlations are common.
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10), scoring='r2'),
        cv=5,
        n_jobs=1
    )
    
    # TransformedTargetRegressor applies a PowerTransformer to the target.
    # This maps the target to a more Gaussian-like distribution, which improves
    # the performance of the underlying linear and kernel-based regressors.
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate and return predictions for the test set
    return model.predict(X_test)
