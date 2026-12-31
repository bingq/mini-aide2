import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, DotProduct, ConstantKernel

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with an ARD Matern kernel and a linear component.
    
    Args:
        X_train: Training features (500, 10)
        y_train: Training targets (500,)
        X_test: Test features (300, 10)
        
    Returns:
        Predictions for X_test (300,)
    """
    # Standardize features for optimal GPR performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Number of features
    n_features = X_train.shape[1]

    # Define a composite kernel:
    # 1. Matern kernel with nu=2.5 for smooth non-linearities + ARD (length_scale per feature)
    # 2. DotProduct kernel to capture linear trends
    # 3. WhiteKernel to estimate and handle noise in the observations
    # 4. ConstantKernel to scale the variance
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2), nu=2.5) +
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e2)) +
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    )

    # Initialize Gaussian Process Regressor
    # normalize_y=True centers the target, which is crucial for the zero-mean GP assumption
    # n_restarts_optimizer=5 provides a balance between finding the global optimum and time constraints
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=0.0,  # Noise is handled by WhiteKernel
        normalize_y=True,
        n_restarts_optimizer=8,
        random_state=42
    )

    # Fit the model
    gpr.fit(X_train_scaled, y_train)

    # Predict the mean of the predictive distribution
    y_pred = gpr.predict(X_test_scaled)

    return y_pred
