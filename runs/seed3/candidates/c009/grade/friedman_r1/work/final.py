import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, ConstantKernel as C
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.preprocessing import PowerTransformer, PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Implements a refined StackingRegressor combining GPR (RationalQuadratic), 
    SVR, Polynomial Ridge, and HistGradientBoosting. 
    Uses Yeo-Johnson PowerTransformer for both features and target.
    """
    
    # 1. Gaussian Process: RationalQuadratic kernel captures multi-scale variations
    gpr = GaussianProcessRegressor(
        kernel=C(1.0, (1e-3, 1e3)) * RationalQuadratic(length_scale=1.0, alpha=0.1) + 
               WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-6, 1.0)),
        n_restarts_optimizer=5,
        random_state=42
    )
    
    # 2. SVR: RBF kernel with robust scaling
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(C=20.0, epsilon=0.05, kernel='rbf'))
    ])
    
    # 3. Polynomial Ridge: Captures quadratic interactions
    poly_ridge = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=False)),
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=np.logspace(-4, 4, 20)))
    ])
    
    # 4. HistGradientBoosting: Tuned for small-data non-linearity
    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.03,
        max_depth=5,
        l2_regularization=1.5,
        random_state=42
    )
    
    # Define the Stacking Ensemble
    estimators = [
        ('gpr', gpr),
        ('svr', svr),
        ('poly_ridge', poly_ridge),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as meta-learner for stable weight distribution
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Apply PowerTransformer to both features and target to handle skewness and stabilize variance
    model = Pipeline([
        ('pt', PowerTransformer(method='yeo-johnson')),
        ('regressor', TransformedTargetRegressor(
            regressor=stack,
            transformer=PowerTransformer(method='yeo-johnson')
        ))
    ])
    
    # Fit and predict
    model.fit(X_train, y_train)
    return model.predict(X_test)
