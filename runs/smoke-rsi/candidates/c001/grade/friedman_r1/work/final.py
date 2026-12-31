import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor with a diverse set of base learners including 
    Gaussian Process Regression, optimized for a small dataset (500 rows).
    """
    
    # Base estimators for the stack:
    # 1. RidgeCV: Linear model with L2 regularization.
    # 2. SVR: Captures non-linearities using the RBF kernel.
    # 3. ExtraTreesRegressor: Robust ensemble of trees to reduce variance.
    # 4. GradientBoostingRegressor: Captures residuals with additive boosting.
    # 5. BayesianRidge: Robust linear regression with automated regularization.
    # 6. GaussianProcessRegressor: Non-parametric model excellent for small datasets.
    
    gpr_kernel = 1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1)
    
    base_estimators = [
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20))),
        ('svr', SVR(kernel='rbf', C=20.0, epsilon=0.01, gamma='scale')),
        ('et', ExtraTreesRegressor(n_estimators=500, max_depth=8, min_samples_leaf=2, random_state=42)),
        ('gbr', GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42)),
        ('bayesian', BayesianRidge()),
        ('gpr', GaussianProcessRegressor(kernel=gpr_kernel, alpha=1e-2, n_restarts_optimizer=0, random_state=42))
    ]
    
    # Meta-learner: RidgeCV is used to combine predictions. 
    # It provides stable weights for highly correlated base learner outputs.
    meta_learner = RidgeCV(alphas=np.logspace(-2, 2, 20))
    
    # StackingRegressor with 5-fold cross-validation for generating meta-features.
    stack = StackingRegressor(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1
    )
    
    # Pipeline:
    # 1. PolynomialFeatures: Degree 2 interactions to expand the feature space.
    # 2. StandardScaler: Essential for SVR, Ridge, GPR, and BayesianRidge performance.
    # 3. StackingRegressor: The ensemble model.
    inner_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
        ('scaler', StandardScaler()),
        ('stack', stack)
    ])
    
    # TransformedTargetRegressor: Scales the target y to N(0, 1) during training.
    # This improves convergence and stability for many regression algorithms.
    model = TransformedTargetRegressor(
        regressor=inner_pipeline,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
