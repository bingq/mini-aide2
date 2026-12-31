import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with an anisotropic Matern kernel and 
    StandardScaler preprocessing for both features and target.
    """
    # Number of features is 10
    n_features = X_train.shape[1]

    # Define an anisotropic Matern kernel (nu=2.5 for smoother functions)
    # multiplied by a ConstantKernel to scale the signal variance.
    # WhiteKernel is included to estimate the noise level in the data.
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        Matern(length_scale=[1.0] * n_features, length_scale_bounds=(1e-2, 1e3), nu=2.5) + 
        WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    )

    # Initialize GaussianProcessRegressor with the defined kernel.
    # n_restarts_optimizer=10 provides a good balance between performance and time limit.
    gpr = GaussianProcessRegressor(
        kernel=kernel, 
        n_restarts_optimizer=10, 
        random_state=42,
        normalize_y=False  # Handled by TransformedTargetRegressor
    )

    # Create a pipeline that scales features and then applies GPR.
    # TransformedTargetRegressor is used to scale the target variable (y).
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', TransformedTargetRegressor(
            regressor=gpr, 
            transformer=StandardScaler()
        ))
    ])

    # Fit the model on the training data.
    model.fit(X_train, y_train)

    # Predict on the test data.
    y_pred = model.predict(X_test)

    return y_pred
