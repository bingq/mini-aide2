import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel, DotProduct
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train, y_train, X_test):
    """
    Trains an optimized Gaussian Process Regressor.
    GPR is ideal for small datasets (N=500). This version improves on Attempt n004 and n006 by:
    1. Using a hybrid kernel: Constant * Matern(nu=2.5) for smooth non-linearities 
       plus a DotProduct kernel for linear trends.
    2. Expanding length_scale bounds to (1e-3, 1e4) to avoid hitting constraints.
    3. Setting n_restarts_optimizer=10 to ensure a good local optimum within the 60s limit.
    4. Using TransformedTargetRegressor for automatic target standardization.
    """
    
    n_features = X_train.shape[1]
    
    # Define a sophisticated kernel:
    # (Constant * Matern) captures the smooth non-linearities.
    # DotProduct captures linear trends in the data.
    # WhiteKernel accounts for the noise floor in the target variable.
    # ARD (Automatic Relevance Determination) is enabled by passing a vector to length_scale.
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e4)) * 
        Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-3, 1e4), nu=2.5) +
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3)) +
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
    )

    # Initialize GPR. 10 restarts is a safe middle ground for 500 samples to fit in < 60s.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        random_state=42,
        normalize_y=False
    )

    # Scale the target variable to mean 0 and variance 1 to help GPR convergence.
    model = TransformedTargetRegressor(
        regressor=gpr,
        transformer=StandardScaler()
    )

    # Scale input features to ensure ARD length-scales are initialized correctly.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit the model on the training data.
    model.fit(X_train_scaled, y_train)

    # Generate predictions for the test set.
    return model.predict(X_test_scaled)
