import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a StackingRegressor on the provided training data and returns predictions for the test set.
    The model combines Gradient Boosting, Extra Trees, SVR, and Gaussian Process Regression.
    """
    
    # Define kernels for Gaussian Process Regressor
    # Matern kernel is a generalization of RBF and often works better for real-world data
    gp_kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-2)
    
    # Define the base learners for the stacking ensemble
    base_learners = [
        ('hgb', make_pipeline(
            StandardScaler(),
            HistGradientBoostingRegressor(
                max_iter=250, 
                learning_rate=0.05, 
                max_depth=5, 
                l2_regularization=1.0,
                random_state=42
            )
        )),
        ('et', make_pipeline(
            StandardScaler(),
            ExtraTreesRegressor(
                n_estimators=300, 
                max_depth=12, 
                min_samples_split=5,
                random_state=42,
                n_jobs=1
            )
        )),
        ('svr', make_pipeline(
            StandardScaler(),
            SVR(kernel='rbf', C=20.0, epsilon=0.05, gamma='scale')
        )),
        ('gpr', make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=gp_kernel, 
                n_restarts_optimizer=5, 
                random_state=42
            )
        ))
    ]
    
    # Use RidgeCV as the meta-learner to combine base learner predictions
    # RidgeCV automatically performs leave-one-out cross-validation to find the best alpha
    stacking_model = StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 10)),
        cv=5,
        n_jobs=1
    )
    
    # Fit the model on the training data
    stacking_model.fit(X_train, y_train)
    
    # Generate predictions for the test set
    predictions = stacking_model.predict(X_test)
    
    return predictions
