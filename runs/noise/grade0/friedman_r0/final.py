import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel, DotProduct, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Implements an optimized StackingRegressor combining Polynomial Ridge, SVR, 
    HistGradientBoosting, and an enhanced Gaussian Process Regression using a 
    RationalQuadratic kernel to maximize R^2.
    """
    # Base learners:
    # 1. Polynomial Ridge: Captures quadratic interactions with robust regularization.
    # 2. SVR: Effective non-linear model for small datasets using the RBF kernel.
    # 3. HistGradientBoostingRegressor: Modern tree-based model with L2 regularization.
    # 4. Gaussian Process: Bayesian modeling with a hybrid RationalQuadratic + DotProduct kernel.
    
    base_learners = [
        ('poly_ridge', Pipeline([
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('scaler', StandardScaler()),
            ('model', RidgeCV(alphas=np.logspace(-3, 3, 20)))
        ])),
        ('svr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(kernel='rbf', C=20.0, epsilon=0.05, gamma='scale'))
        ])),
        ('hgb', HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=2.0,
            random_state=42
        )),
        ('gpr', Pipeline([
            ('scaler', StandardScaler()),
            ('model', GaussianProcessRegressor(
                kernel=(ConstantKernel(1.0) * RationalQuadratic(length_scale=1.0, alpha=0.1) + 
                        DotProduct(sigma_0=1.0) + 
                        WhiteKernel(noise_level=1e-2)),
                n_restarts_optimizer=3,
                random_state=42
            ))
        ]))
    ]
    
    # Meta-learner: RidgeCV to combine base predictions robustly.
    stacking_ensemble = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire stack in a TransformedTargetRegressor.
    # QuantileTransformer maps the target to a normal distribution, 
    # which helps the linear meta-learner generalize better.
    # n_quantiles=300 is used to balance precision and smoothness.
    model = TransformedTargetRegressor(
        regressor=stacking_ensemble,
        transformer=QuantileTransformer(
            output_distribution='normal', 
            n_quantiles=min(len(y_train), 300), 
            random_state=42
        )
    )
    
    # Fit the stacking ensemble on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
