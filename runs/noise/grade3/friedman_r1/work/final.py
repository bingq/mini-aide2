import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, RationalQuadratic, DotProduct
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized StackingRegressor with a refined composite GPR kernel, 
    Lasso feature selection, and diverse base learners (SVR, Ridge, HGBR, GPR).
    Targeting high R^2 on small tabular datasets (N=500, 10 features).
    """
    # 1. Gaussian Process: Enhanced with a composite kernel.
    # Matern and RationalQuadratic capture multi-scale non-linearities.
    # (Matern * DotProduct) allows non-linear patterns to scale with feature magnitude.
    # WhiteKernel handles the noise inherent in the observations.
    gp_kernel = (Matern(length_scale=1.0, nu=1.5) * DotProduct(sigma_0=1.0) + 
                 RationalQuadratic(length_scale=1.0, alpha=0.1) + 
                 WhiteKernel(noise_level=0.1))
    
    gpr = GaussianProcessRegressor(
        kernel=gp_kernel, 
        n_restarts_optimizer=7, 
        random_state=42
    )

    # Base estimators for the stack
    # - SVR: Effective for small samples; tuned for non-linear flexibility.
    # - RidgeCV: Robust linear baseline with automatic alpha tuning.
    # - HistGradientBoosting: Captures complex non-linearities with strong regularization.
    # - GPR: Provides probabilistic modeling across multiple scales and trends.
    base_estimators = [
        ('svr', SVR(kernel='rbf', C=25.0, epsilon=0.02, gamma='scale')),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20))),
        ('hgb', HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.04,
            max_depth=4,
            l2_regularization=30.0,
            random_state=42
        )),
        ('gpr', gpr)
    ]

    # Meta-learner: RidgeCV to blend predictions robustly using L2 regularization
    meta_learner = RidgeCV(alphas=np.logspace(-2, 2, 20))

    # Stacking regressor with 5-fold cross-validation
    stack = StackingRegressor(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=1
    )

    # Pipeline: 
    # - PolynomialFeatures (degree 2) to capture quadratic interactions.
    # - StandardScaler to normalize features for SVR, Ridge, and GPR.
    # - SelectFromModel (LassoCV) with a permissive threshold to prune redundant features.
    # - StackingRegressor to combine models.
    model_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler()),
        ('feature_selection', SelectFromModel(
            LassoCV(cv=5, max_iter=2000, random_state=42), 
            threshold='0.05*mean'
        )),
        ('stack', stack)
    ])

    # TransformedTargetRegressor scales the target variable to unit variance, 
    # which is essential for the convergence and performance of SVR, Ridge, and GPR.
    regressor = TransformedTargetRegressor(
        regressor=model_pipeline,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    regressor.fit(X_train, y_train)

    # Generate predictions for the test set
    return regressor.predict(X_test)
