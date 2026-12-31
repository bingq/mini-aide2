import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor ensemble with Spline features,
    GPR, KRR, and Power Transformation for the target.
    """
    
    # 1. Linear model with Spline features
    # SplineTransformer captures local non-linearities better than PolynomialFeatures.
    spline_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # 2. Refined Gaussian Process Regressor
    # Combining Matern for local smoothness and DotProduct for linear trends.
    gpr_kernel = (ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                  DotProduct(sigma_0=1.0) + 
                  WhiteKernel(noise_level=0.1))
    
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=3, random_state=42)
    )
    
    # 3. Kernel Ridge Regression
    # Excellent for small datasets to capture non-linearities via the kernel trick.
    krr = make_pipeline(
        StandardScaler(),
        KernelRidge(kernel='rbf', alpha=0.1, gamma=0.05)
    )
    
    # 4. Support Vector Regression
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=25.0, epsilon=0.005)
    )
    
    # 5. Extra Trees Regressor
    # Reduces variance through extreme randomization, ideal for small N=500.
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=1
    )
    
    # 6. Bayesian Ridge
    br = make_pipeline(
        StandardScaler(),
        BayesianRidge()
    )
    
    # 7. Histogram-based Gradient Boosting
    # More robust and often faster than standard GBR.
    hgbr = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=1.0,
        random_state=42
    )
    
    base_learners = [
        ('spline_ridge', spline_ridge),
        ('gpr', gpr),
        ('krr', krr),
        ('svr', svr),
        ('et', et),
        ('br', br),
        ('hgbr', hgbr)
    ]
    
    # Use RidgeCV as the final estimator for stable blending of predictions.
    stack = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor with PowerTransformer (Yeo-Johnson).
    # This maps the target to a more Gaussian distribution, helping all base learners.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit the ensemble on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
