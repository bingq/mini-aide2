import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with an optimized Matern kernel (nu=2.5)
    and expanded length-scale bounds to capture non-linear relationships and 
    perform automatic feature relevance determination.
    """
    # Standardize features to have zero mean and unit variance.
    # GPR kernels are sensitive to the scale of input features.
    scaler = StandardScaler()
    
    # Define a flexible kernel with Automatic Relevance Determination (ARD):
    # - ConstantKernel: Scales the overall variance of the function.
    # - Matern (nu=2.5): Twice-differentiable kernel, offering a good balance 
    #   between smoothness and flexibility.
    # - WhiteKernel: Estimates and accounts for the noise level in the targets.
    # Increased length_scale_bounds to 1e5 to allow the model to suppress 
    # irrelevant features (ARD).
    kernel = C(1.0, (1e-3, 1e5)) * Matern(
        length_scale=np.ones(X_train.shape[1]), 
        length_scale_bounds=(1e-2, 1e5), 
        nu=2.5
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    
    # Gaussian Process Regressor
    # n_restarts_optimizer=10 is used to find the best hyperparameters by 
    # restarting the L-BFGS-B optimizer from different random points.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=0.0,  # Noise is explicitly modeled by WhiteKernel
        n_restarts_optimizer=10,
        random_state=42
    )
    
    # Create a pipeline to ensure scaling is applied consistently to train and test data
    model = Pipeline([
        ('scaler', scaler),
        ('gpr', gpr)
    ])
    
    # Fit the model to the training data. The optimizer maximizes the 
    # log-marginal-likelihood to find optimal kernel hyperparameters.
    model.fit(X_train, y_train)
    
    # Predict the target values for the test set
    y_pred = model.predict(X_test)
    
    return y_pred
