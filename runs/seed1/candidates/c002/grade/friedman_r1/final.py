import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, SplineTransformer, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Stacking ensemble of HistGradientBoosting, SVR, KernelRidge, and Spline-Ridge
    to predict real-valued targets for tabular data.
    """
    
    # 1. HistGradientBoostingRegressor: Robust gradient boosting
    hgb = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=2.0,
        min_samples_leaf=15,
        random_state=42
    )
    
    # 2. SVR: Non-linear learner with RBF kernel
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=15.0, epsilon=0.02, gamma='scale'))
    ])
    
    # 3. KernelRidge: Laplacian kernel often handles tabular transitions better than RBF
    krr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KernelRidge(kernel='laplacian', alpha=0.1, gamma=0.1))
    ])
    
    # 4. Spline & Polynomial Ridge: Captures smooth local trends and interactions
    poly_spline_ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('spline', SplineTransformer(n_knots=3, degree=3, include_bias=False)),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('model', RidgeCV(alphas=np.logspace(-2, 4, 20)))
    ])
    
    # Define base estimators for stacking
    estimators = [
        ('hgb', hgb),
        ('svr', svr),
        ('krr', krr),
        ('psr', poly_spline_ridge)
    ]
    
    # Use StackingRegressor with a RidgeCV meta-learner.
    # We use a slightly more constrained alpha range for the meta-learner to prevent overfitting.
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-1, 2, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the stacking ensemble in a TransformedTargetRegressor.
    # QuantileTransformer maps the target to a normal distribution to stabilize variance.
    model = TransformedTargetRegressor(
        regressor=stacking_regressor,
        transformer=QuantileTransformer(
            n_quantiles=min(len(y_train), 300), 
            output_distribution='normal', 
            random_state=42
        )
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
