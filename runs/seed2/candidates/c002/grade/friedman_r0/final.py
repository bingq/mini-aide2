import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.preprocessing import PowerTransformer, SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a robust stacking ensemble on the provided data and returns predictions.
    The ensemble combines linear models with splines, tree ensembles (RF, ET, GBR), 
    kernel-based methods (SVR, GPR), and regularized linear models.
    """
    
    # 1. Linear model with SplineTransformer for flexible non-linear mapping
    spline_ridge = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        SplineTransformer(n_knots=5, degree=3, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # 2. Extra Trees: Robust non-linear model with high variance reduction
    et = ExtraTreesRegressor(
        n_estimators=500,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # 3. Random Forest: Complementary tree ensemble
    rf = RandomForestRegressor(
        n_estimators=500,
        max_features='sqrt',
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # 4. SVR: Strong non-linear regressor for small N
    svr = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        SVR(C=20.0, epsilon=0.05, kernel='rbf')
    )
    
    # 5. Gradient Boosting: Tuned for small dataset with shallower trees
    gbr = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        loss='huber',
        random_state=42
    )

    # 6. ElasticNet: Regularized linear model for feature selection/shrinkage
    en = make_pipeline(
        PowerTransformer(method='yeo-johnson'),
        ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=5, random_state=42)
    )

    # 7. Gaussian Process Regressor: Excellent for small datasets
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.1),
            n_restarts_optimizer=5,
            random_state=42
        )
    )

    # Define the stack
    estimators = [
        ('spline_ridge', spline_ridge),
        ('et', et),
        ('rf', rf),
        ('svr', svr),
        ('gbr', gbr),
        ('en', en),
        ('gpr', gpr)
    ]
    
    # Use RidgeCV as the final aggregator for robustness
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire stack in a TransformedTargetRegressor
    # This transforms the target y during fit and inverse-transforms predictions
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=PowerTransformer(method='yeo-johnson')
    )
    
    # Fit and predict
    model.fit(X_train, y_train)
    return model.predict(X_test)
