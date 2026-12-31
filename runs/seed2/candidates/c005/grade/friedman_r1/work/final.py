import numpy as np
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor for small-sample tabular regression.
    Target: N=500, D=10. Time limit: 60s.
    """
    
    n_features = X_train.shape[1]
    
    # 1. Polynomial Ridge: Captures quadratic interactions efficiently
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 20))
    )
    
    # 2. SVR: Robust non-linear mapping with RBF kernel
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=20.0, epsilon=0.05, kernel='rbf', gamma='scale')
    )
    
    # 3. Kernel Ridge: Alternative non-linear mapping
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(kernel='rbf', alpha=0.1, gamma=0.1)
    )
    
    # 4. Gaussian Process Regressor: High performance on small N.
    # Using nu=2.5 for smoother functions and ARD (length_scale per feature).
    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(n_features), 
        length_scale_bounds=(1e-2, 1e3), 
        nu=2.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=gpr_kernel, 
            n_restarts_optimizer=2, 
            random_state=42
        )
    )
    
    # Wrap base models to standardize the target (y)
    def wrap_model(model):
        return TransformedTargetRegressor(
            regressor=model, 
            transformer=StandardScaler()
        )

    estimators = [
        ('poly_ridge', wrap_model(poly_ridge)),
        ('svr', wrap_model(svr)),
        ('krr', wrap_model(krr)),
        ('gpr', wrap_model(gpr))
    ]
    
    # Stacking with RidgeCV as meta-learner
    # Using a slightly higher CV count for better meta-feature estimation
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble
    stacking_regressor.fit(X_train, y_train)
    
    # Generate predictions
    return stacking_regressor.predict(X_test)
