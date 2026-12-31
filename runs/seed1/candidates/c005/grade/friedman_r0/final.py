import numpy as np
from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a diverse StackingRegressor ensemble optimized for small datasets.
    """
    
    # 1. Gaussian Process Regressor: Excellent for small datasets (n=500)
    # Uses a Matern kernel which is a generalization of the RBF kernel.
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=1.0 * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1),
            random_state=42,
            alpha=1e-2
        )
    )
    
    # 2. Histogram-based Gradient Boosting: Captures non-linearities efficiently.
    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.07,
        max_depth=4,
        l2_regularization=2.0,
        random_state=42
    )
    
    # 3. Polynomial Ridge: Captures feature interactions.
    poly_ridge = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        RidgeCV(alphas=np.logspace(-2, 4, 15))
    )
    
    # 4. Support Vector Regression: Robust to outliers and effective in high dimensions.
    svr = make_pipeline(
        StandardScaler(),
        SVR(kernel='rbf', C=15.0, epsilon=0.02, gamma='scale')
    )
    
    # 5. K-Neighbors Regressor: Captures local data structure.
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )

    # Define the stacking ensemble
    estimators = [
        ('gpr', gpr),
        ('hgb', hgb),
        ('poly_ridge', poly_ridge),
        ('svr', svr),
        ('knn', knn)
    ]
    
    # Use TransformedTargetRegressor to scale the target variable during training
    stack = TransformedTargetRegressor(
        regressor=StackingRegressor(
            estimators=estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
            cv=5,
            n_jobs=1
        ),
        transformer=StandardScaler()
    )
    
    # Fit the ensemble
    stack.fit(X_train, y_train)
    
    # Return predictions
    return stack.predict(X_test)
