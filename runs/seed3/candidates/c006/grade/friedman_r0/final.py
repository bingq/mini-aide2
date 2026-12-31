import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with a Matern kernel and ARD, using
    PowerTransformer for feature normalization to improve R^2 on small datasets.
    """
    # Number of features is 10
    n_features = X_train.shape[1]

    # Define the kernel for GPR:
    # 1. ConstantKernel: Scales the magnitude of the functions.
    # 2. Matern: nu=1.5 provides a balance between smoothness and flexibility.
    #    length_scale=np.ones(n_features) enables ARD (one scale per feature).
    #    Expanded length_scale_bounds to (1e-2, 1e4) to allow irrelevant features 
    #    to be effectively ignored without hitting bounds too early.
    # 3. WhiteKernel: Explicitly models noise in the target variable.
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e4)) * 
        Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e4), nu=1.5) + 
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    )

    # Define the GPR model.
    # n_restarts_optimizer=10 is a good balance between performance and the 60s time limit.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        random_state=42
    )

    # Create a pipeline that applies PowerTransformer (Yeo-Johnson) to features.
    # This often makes the feature distribution more Gaussian, which is ideal for GPR.
    pipeline = Pipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('gpr', gpr)
    ])

    # Wrap the pipeline in a TransformedTargetRegressor to standardize the target.
    # GPR assumes a zero-mean prior, so centering the target is essential.
    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler()
    )

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Return predictions for the test set
    return model.predict(X_test)
