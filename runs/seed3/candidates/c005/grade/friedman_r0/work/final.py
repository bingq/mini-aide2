import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with a composite Matern and White kernel.
    GPR is highly effective for small tabular datasets (N=500, D=10) as it 
    provides a flexible non-parametric approach with built-in regularization.
    """
    # Define a flexible kernel:
    # ConstantKernel * Matern captures the underlying function's variance and smoothness.
    # nu=2.5 provides a twice-differentiable (smooth) process, ideal for most regression tasks.
    # We use very wide length_scale_bounds (up to 1e6) to allow ARD to effectively 
    # ignore irrelevant features without hitting the optimizer boundary.
    kernel = ConstantKernel(1.0, (1e-3, 1e4)) * Matern(
        length_scale=np.ones(X_train.shape[1]), 
        length_scale_bounds=(1e-2, 1e6), 
        nu=2.5
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-6, 1.0))

    # Gaussian Processes assume the data is centered and scaled.
    # We use StandardScaler for the input features.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize GPR
    # n_restarts_optimizer=9 balances the search for a global maximum with the 60s time limit.
    # alpha=1e-10 is added for numerical stability during Cholesky decomposition.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-10,
        n_restarts_optimizer=9,
        random_state=42
    )

    # Wrap the GPR to automatically handle target scaling (StandardScaler).
    # This is crucial for GPR performance as it expects a zero-mean, unit-variance target.
    model = TransformedTargetRegressor(
        regressor=gpr,
        transformer=StandardScaler()
    )

    # Fit the model on the training data.
    # The optimizer will find the best length scales for each feature (ARD).
    model.fit(X_train_scaled, y_train)

    # Predict on the test set.
    return model.predict(X_test_scaled)
