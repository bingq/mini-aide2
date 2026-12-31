import numpy as np
from sklearn.preprocessing import PowerTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel, DotProduct
from sklearn.compose import TransformedTargetRegressor

def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Trains a Gaussian Process Regressor with a composite kernel (RBF + DotProduct) 
    and PowerTransformer preprocessing.
    
    The composite kernel combines:
    1. RBF with ARD: Captures local non-linear interactions per feature.
    2. DotProduct: Captures global linear trends.
    3. WhiteKernel: Accounts for noise in the observations.
    
    PowerTransformer (Yeo-Johnson) is used to stabilize variance and minimize 
    skewness in the input features, which helps the GPR kernel operate more effectively.
    """
    # Preprocess features using PowerTransformer to make them more Gaussian
    # This is often more robust than StandardScaler for GPR.
    scaler_x = PowerTransformer(method='yeo-johnson')
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    num_features = X_train.shape[1]

    # Define a composite kernel:
    # (Constant * RBF(ARD)) + (Constant * DotProduct) + WhiteKernel
    # RBF(ARD) uses a separate length scale for each of the 10 features.
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        RBF(length_scale=np.ones(num_features), length_scale_bounds=(1e-2, 1e2)) + 
        ConstantKernel(1.0, (1e-3, 1e3)) * 
        DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e2)) +
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )

    # Initialize Gaussian Process Regressor
    # normalize_y=True is essential to center the target for the kernels.
    # n_restarts_optimizer=15 ensures we find a good local optimum for the marginal likelihood.
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=15,
        normalize_y=True,
        random_state=42
    )

    # Fit the model on the scaled training data
    gpr.fit(X_train_scaled, y_train)

    # Predict for the test set
    y_pred = gpr.predict(X_test_scaled)

    return y_pred
