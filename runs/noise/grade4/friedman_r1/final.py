import numpy as np
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains an ensemble of Gaussian Process (with ARD), Extra Trees, and Ridge regression
    to achieve high R^2 on a small tabular dataset.
    """
    
    # Number of features is 10
    n_features = X_train.shape[1]
    
    # Gaussian Process Regressor with Matern kernel (nu=2.5 for smoothness).
    # length_scale is an array of ones to enable Automatic Relevance Determination (ARD),
    # allowing the model to learn the importance of each feature independently.
    gpr = GaussianProcessRegressor(
        kernel=Matern(length_scale=np.ones(n_features), nu=2.5) + WhiteKernel(noise_level=0.1),
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=42
    )
    
    # ExtraTreesRegressor is often more robust than Gradient Boosting on very small datasets.
    # It reduces variance by using random splits for features.
    etr = ExtraTreesRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    
    # RidgeCV provides a stable linear baseline with built-in leave-one-out cross-validation.
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    
    # Define the stacking ensemble
    estimators = [
        ('gpr', gpr),
        ('etr', etr),
        ('ridge', ridge)
    ]
    
    # Use RidgeCV as the final aggregator for robustness on small samples
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=1
    )
    
    # Create a pipeline with scaling and target transformation.
    # Standardizing features is crucial for GPR and Ridge.
    # TransformedTargetRegressor ensures the target distribution is centered/scaled.
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', TransformedTargetRegressor(
            regressor=stack,
            transformer=StandardScaler()
        ))
    ])
    
    # Fit the model on the training data
    model.fit(X_train, y_train)
    
    # Return predictions for the test set
    return model.predict(X_test)
