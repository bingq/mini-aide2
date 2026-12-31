import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, QuantileTransformer, SplineTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor combining GPR, Spline-Polynomial Ridge, SVR, and HistGBR
    with Quantile target transformation to predict real values for tabular regression.
    """
    
    # 1. Gaussian Process Regressor: Excellent for small N, low-dimensional data.
    # Matern kernel (nu=1.5) provides a good balance of smoothness.
    # Increased n_restarts_optimizer to 10 for better convergence.
    gp_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=gp_kernel, n_restarts_optimizer=10, random_state=42)
    )
    
    # 2. Ridge with Spline and Polynomial Features: Captures local and interaction effects.
    # Reverting to 4 knots to prevent overfitting on the small training set.
    poly_spline_ridge = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, include_bias=False),
        PolynomialFeatures(degree=2, include_bias=False),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )
    
    # 3. SVR: Effective for non-linear patterns and robust to outliers.
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.02, kernel='rbf', gamma='scale')
    )
    
    # 4. HistGradientBoostingRegressor: Modern GBDT that is robust and efficient.
    # Slightly lower learning rate and increased iterations for better refinement.
    hgb = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=4,
        learning_rate=0.04,
        l2_regularization=1.5,
        random_state=42
    )
    
    # Define the stacking ensemble with RidgeCV as the meta-learner.
    # Using 5-fold cross-validation for the stacking process.
    stacking_model = StackingRegressor(
        estimators=[
            ('gpr', gpr),
            ('poly_spline_ridge', poly_spline_ridge),
            ('svr', svr),
            ('hgb', hgb)
        ],
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Wrap the ensemble in a TransformedTargetRegressor.
    # QuantileTransformer (normal) helps normalize the target distribution,
    # which is often the key to high R^2 scores on these datasets.
    n_q = min(len(X_train), 500)
    model = TransformedTargetRegressor(
        regressor=stacking_model,
        transformer=QuantileTransformer(output_distribution='normal', n_quantiles=n_q, random_state=42)
    )
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    return model.predict(X_test)
