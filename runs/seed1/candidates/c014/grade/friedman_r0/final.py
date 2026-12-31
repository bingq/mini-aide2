import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor ensemble on the provided training data and returns
    predictions for the test set.
    """
    
    # Define base learners
    # 1. HistGradientBoosting: Good for capturing complex non-linear interactions
    hgb = HistGradientBoostingRegressor(
        max_iter=200, 
        learning_rate=0.05, 
        max_depth=5, 
        l2_regularization=1.0,
        random_state=42
    )
    
    # 2. ExtraTrees: Often superior to RandomForest on small datasets due to increased randomness
    et = ExtraTreesRegressor(
        n_estimators=300, 
        max_depth=None, 
        min_samples_split=5, 
        random_state=42, 
        n_jobs=1
    )
    
    # 3. SVR: Effective for small datasets, requires scaling
    svr = make_pipeline(
        StandardScaler(), 
        SVR(C=10.0, epsilon=0.1, kernel='rbf')
    )
    
    # 4. Gaussian Process: Excellent for small datasets (N < 1000)
    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=Matern(nu=1.5), 
            alpha=1e-2, 
            normalize_y=True, 
            random_state=42
        )
    )
    
    # 5. RidgeCV: Linear baseline to capture global trends
    ridge = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 10))
    )

    # Define the ensemble
    estimators = [
        ('hgb', hgb),
        ('et', et),
        ('svr', svr),
        ('gpr', gpr),
        ('ridge', ridge)
    ]
    
    # Use RidgeCV as the final estimator to combine predictions robustly
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the ensemble
    stacking_regressor.fit(X_train, y_train)
    
    # Predict on the test set
    predictions = stacking_regressor.predict(X_test)
    
    return predictions
