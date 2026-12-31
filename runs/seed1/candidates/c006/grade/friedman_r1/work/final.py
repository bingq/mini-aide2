import numpy as np
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a refined StackingRegressor on (X_train, y_train) and returns predictions for X_test.
    Optimized for a small dataset (500 rows, 10 features).
    """
    
    # Define base models with diverse inductive biases
    # 1. Gradient Boosting with moderate depth and subsampling
    gb = GradientBoostingRegressor(
        n_estimators=250, 
        learning_rate=0.04, 
        max_depth=4, 
        min_samples_leaf=5, 
        subsample=0.8, 
        random_state=42
    )
    
    # 2. Random Forest with controlled depth to prevent overfitting
    rf = RandomForestRegressor(
        n_estimators=250, 
        max_depth=7, 
        min_samples_leaf=4, 
        random_state=42,
        n_jobs=1
    )
    
    # 3. Support Vector Regression with a pipeline including scaling
    svr = make_pipeline(
        StandardScaler(),
        SVR(C=15.0, epsilon=0.02, gamma='scale')
    )
    
    # 4. K-Neighbors Regressor to capture local similarities
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=7, weights='distance')
    )
    
    # 5. Gaussian Process Regressor for small-data uncertainty modeling
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(noise_level=0.1),
            random_state=42,
            normalize_y=True
        )
    )

    # 6. HistGradientBoosting for faster, histogram-based boosting
    hgb = HistGradientBoostingRegressor(
        max_iter=200, 
        learning_rate=0.05, 
        max_depth=5, 
        min_samples_leaf=10, 
        random_state=42
    )

    # Define the stack of models
    estimators = [
        ('gb', gb),
        ('rf', rf),
        ('svr', svr),
        ('knn', knn),
        ('gp', gp),
        ('hgb', hgb)
    ]
    
    # Use RidgeCV as the final meta-learner with a broad range of alphas
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble
    stack.fit(X_train, y_train)
    
    # Generate predictions
    predictions = stack.predict(X_test)
    
    return predictions
