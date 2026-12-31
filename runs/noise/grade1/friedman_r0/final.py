import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, QuantileTransformer, SplineTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble using Gaussian Process, Spline-based Ridge, 
    Gradient Boosting, and K-Nearest Neighbors to predict continuous targets.
    """
    
    # 1. Gaussian Process: Optimized for small datasets (N=500)
    # Using Matern kernel (nu=2.5) for a smooth process.
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1)),
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=42
    )
    
    # 2. Spline Ridge: Captures non-linearities using B-splines with quantile-based knots
    spline_ridge = Pipeline([
        ('spline', SplineTransformer(n_knots=5, degree=3, knots='quantile', include_bias=False)),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    
    # 3. HistGradientBoosting: Tree-based model with regularization for small data
    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=2.0,
        min_samples_leaf=15,
        random_state=42
    )

    # 4. K-Nearest Neighbors: Captures local similarity patterns
    # Using Manhattan distance and slightly more neighbors for increased robustness.
    knn = KNeighborsRegressor(n_neighbors=9, weights='distance', metric='manhattan')
    
    # Define the Stacking Regressor
    # RidgeCV as the final estimator learns the optimal combination of base models.
    stack = StackingRegressor(
        estimators=[
            ('gp', gp),
            ('spline_ridge', spline_ridge),
            ('hgb', hgb),
            ('knn', knn)
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Create the full pipeline
    # QuantileTransformer maps features to a normal distribution, ideal for GP, Ridge, and KNN.
    # StandardScaler ensures zero mean and unit variance for the inputs.
    model = Pipeline([
        ('quantile', QuantileTransformer(
            output_distribution='normal', 
            random_state=42, 
            n_quantiles=min(len(X_train), 500)
        )),
        ('scaler', StandardScaler()),
        ('stack', stack)
    ])
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = model.predict(X_test)
    
    return predictions
