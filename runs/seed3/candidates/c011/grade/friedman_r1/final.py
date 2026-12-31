import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV, BayesianRidge
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a high-performance stacking ensemble using a combination of spline and 
    interaction features, with base learners including Gaussian Processes, 
    SVR, and Gradient Boosting.
    """
    
    # Base learners chosen for diversity and performance on small datasets
    # 1. Gaussian Process: Excellent for small datasets to capture complex smooth functions
    gpr = GaussianProcessRegressor(
        kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.05),
        normalize_y=True,
        random_state=42
    )
    
    # 2. SVR: Effective for non-linear relationships
    svr = SVR(kernel='rbf', C=20.0, epsilon=0.02, gamma='scale')
    
    # 3. BayesianRidge: Robust linear estimation with automated regularization
    br = BayesianRidge(max_iter=1000)
    
    # 4. HistGradientBoosting: Captures complex non-monotonic interactions
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.04,
        max_depth=4,
        l2_regularization=5.0,
        random_state=42
    )
    
    # 5. ExtraTrees: Adds variance reduction through extreme randomization
    et = ExtraTreesRegressor(n_estimators=250, max_depth=10, min_samples_split=4, random_state=42)

    # Stacking ensemble definition
    estimators = [
        ('gpr', gpr),
        ('svr', svr),
        ('br', br),
        ('hgb', hgb),
        ('et', et)
    ]
    
    # Use RidgeCV as the final aggregator to find optimal weights for base learners
    stacker = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )

    # Feature Engineering: Combine Splines and Interactions
    # SplineTransformer captures univariate non-linearities
    # PolynomialFeatures (interaction_only) captures feature dependencies
    features = FeatureUnion([
        ('spline', SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
    ])

    # Pipeline: 
    # 1. Feature Expansion
    # 2. StandardScaler: Normalizes features for kernel-based and linear models
    # 3. Stacker: The ensemble model
    model_pipeline = Pipeline([
        ('features', features),
        ('scaler', StandardScaler()),
        ('stacker', stacker)
    ])

    # TransformedTargetRegressor: Scales the target variable to improve model convergence
    regressor = TransformedTargetRegressor(
        regressor=model_pipeline,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    regressor.fit(X_train, y_train)

    # Generate predictions for the test set
    return regressor.predict(X_test)
