import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains a stacked ensemble of Gaussian Process, SVR, Bayesian Ridge (with splines/poly),
    and HistGradientBoosting using target scaling to maximize R^2.
    """
    
    # 1. Gaussian Process: Highly effective for small datasets (N=500).
    # Matern kernel (nu=1.5) provides a good balance between smoothness and complexity.
    # We set alpha slightly higher for stability and adjust noise bounds.
    gp_kernel = Matern(nu=1.5) + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-6, 1.0))
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, alpha=0.02, n_restarts_optimizer=5, random_state=42)
    )
    
    # 2. Support Vector Regression: Robust to outliers and effective in low dimensions.
    # Using SplineTransformer helps the RBF kernel capture local variations more effectively.
    svr = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3),
        SVR(C=25.0, epsilon=0.005, kernel='rbf', gamma='scale')
    )
    
    # 3. Bayesian Ridge with Splines and Polynomial Interactions:
    # This captures both local smooth trends and global feature interactions.
    # BayesianRidge is excellent for small datasets as it regularizes automatically.
    br = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=2),
        PolynomialFeatures(degree=2, interaction_only=True),
        BayesianRidge()
    )
    
    # 4. HistGradientBoosting: Captures complex non-linear interactions.
    # Conservative parameters are used to prevent overfitting on the small training set.
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.03,
        max_depth=4,
        l2_regularization=10.0,
        random_state=42
    )
    
    # Define the ensemble using StackingRegressor.
    # RidgeCV as the final_estimator finds the optimal linear combination of base models.
    stack = StackingRegressor(
        estimators=[
            ('gp', gp),
            ('svr', svr),
            ('br', br),
            ('hgb', hgb)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 15)),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the entire stack in a TransformedTargetRegressor.
    # This standardizes the target (y) during training and back-transforms it for predictions.
    model = TransformedTargetRegressor(
        regressor=stack,
        transformer=StandardScaler()
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
