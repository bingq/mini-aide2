import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a StackingRegressor ensemble with target scaling to predict real values for X_test.
    The ensemble combines Polynomial Ridge, Extra Trees, Random Forest, SVR, GPR, 
    Bayesian Ridge, and HistGradient Boosting.
    """
    # 1. Polynomial Ridge: Captures linear and quadratic interactions.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # 2. ExtraTreesRegressor: Reduces variance through extreme randomization.
    # Increased min_samples_leaf for better regularization on small data.
    et = ExtraTreesRegressor(
        n_estimators=350, 
        max_depth=8, 
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42, 
        n_jobs=1
    )
    
    # 3. RandomForestRegressor: Standard bagging approach for non-linear patterns.
    rf = RandomForestRegressor(
        n_estimators=350,
        max_depth=7,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1
    )
    
    # 4. SVR: Effective for non-linear relationships in small datasets.
    svr = make_pipeline(StandardScaler(), SVR(C=15.0, epsilon=0.05, kernel='rbf'))
    
    # 5. Gaussian Process Regressor: Excellent for small datasets.
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e-1)),
            normalize_y=False,
            random_state=42
        )
    )
    
    # 6. BayesianRidge: Robust linear model that adapts regularization to data noise.
    br = make_pipeline(StandardScaler(), BayesianRidge())
    
    # 7. HistGradientBoostingRegressor: Gradient boosting with L2 regularization.
    hgb = HistGradientBoostingRegressor(
        max_iter=120, 
        max_depth=4, 
        learning_rate=0.06, 
        l2_regularization=5.0, 
        random_state=42
    )
    
    estimators = [
        ('poly_ridge', poly_ridge),
        ('et', et),
        ('rf', rf),
        ('svr', svr),
        ('gpr', gpr),
        ('br', br),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final aggregator to prevent overfitting the meta-learner.
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stack in a TransformedTargetRegressor to scale the target variable (y).
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
